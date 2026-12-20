// src/core/wddm_guard.cpp - live Windows WDDM VRAM budget guard state machine.
// Inspired by KVMem/PolyStrata's adaptive WDDM headroom & budget guard (Apache-2.0).
#include "basalt/core/wddm_guard.hpp"

#include <algorithm>

namespace basalt::core {
namespace {

constexpr uint64_t kMiB = uint64_t(1) << 20;
constexpr int64_t kMaxHeadroomMiB = 512;
constexpr int64_t kAutoCushionBytes = int64_t(64) << 20;
constexpr int64_t kAutoGranularityMiB = 64;
constexpr uint64_t kSpillNearBudgetBytes = uint64_t(128) << 20;
constexpr uint64_t kRegrowSpillSlackBytes = uint64_t(32) << 20;

int64_t round_up_step(int64_t value, int64_t step) {
    if (step <= 0) return value;
    if (value <= 0) return step;
    const int64_t rem = value % step;
    return rem == 0 ? value : value + (step - rem);
}

}  // namespace

int64_t compute_adaptive_wddm_headroom_mib(uint64_t physical_total, uint64_t physical_free,
                                           uint64_t dxgi_budget, uint64_t dxgi_local,
                                           uint64_t dxgi_budget_peak, int64_t physical_reserve_mib,
                                           int requested_headroom_mib) {
    if (requested_headroom_mib >= 0) {
        return std::clamp<int64_t>(requested_headroom_mib, 0, kMaxHeadroomMiB);
    }
    if (physical_total == 0 || dxgi_budget == 0) return 0;

    const int64_t total_i = (int64_t) physical_total;
    const int64_t free_i = (int64_t) std::min(physical_free, physical_total);
    const int64_t used_total = total_i - free_i;
    const int64_t local_i = (int64_t) dxgi_local;
    const int64_t other_used = used_total > local_i ? used_total - local_i : 0;

    const uint64_t ref_budget_u = std::max(dxgi_budget, dxgi_budget_peak);
    const int64_t budget_drop = ref_budget_u > dxgi_budget ? (int64_t) (ref_budget_u - dxgi_budget) : 0;
    const int64_t base_slack = physical_total > ref_budget_u ? (int64_t) (physical_total - ref_budget_u) : 0;
    const int64_t reserve_bytes = std::max<int64_t>(0, physical_reserve_mib) << 20;

    const int64_t deductions = reserve_bytes + other_used + kAutoCushionBytes + budget_drop;
    if (base_slack <= deductions) return 0;

    const int64_t avail_mib = (base_slack - deductions) >> 20;
    const int64_t clamped = std::clamp<int64_t>(avail_mib, 0, kMaxHeadroomMiB);
    return (clamped / kAutoGranularityMiB) * kAutoGranularityMiB;
}

void WddmGuard::configure(const WddmGuardConfig& cfg) {
    cfg_ = cfg;
    if (cfg_.poll_interval_ms < 0) cfg_.poll_interval_ms = 0;
    if (cfg_.cooldown_ms < 0) cfg_.cooldown_ms = 0;
    if (cfg_.step_mib <= 0) cfg_.step_mib = 64;
    if (cfg_.spill_threshold_mib < 0) cfg_.spill_threshold_mib = 0;
    if (cfg_.regrow_margin_mib < 0) cfg_.regrow_margin_mib = 0;
    has_poll_ = false;
    last_poll_ms_ = 0;
    cooldown_until_ms_ = 0;
    has_dxgi_baseline_ = false;
    peak_local_budget_ = 0;
    baseline_non_local_ = 0;
    session_headroom_cap_mib_ = cfg_.requested_headroom_mib >= 0
                                    ? std::clamp<int64_t>(cfg_.requested_headroom_mib, 0, kMaxHeadroomMiB)
                                    : kMaxHeadroomMiB;
    shrink_count_ = 0;
    grow_count_ = 0;
}

bool WddmGuard::should_poll(int64_t now_ms) const {
    if (!cfg_.enabled) return false;
    if (!has_poll_) return true;
    return now_ms - last_poll_ms_ >= cfg_.poll_interval_ms;
}

WddmDecision WddmGuard::evaluate(const WddmSnapshot& snap, int64_t now_ms) {
    WddmDecision dec;
    if (!cfg_.enabled) return dec;

    has_poll_ = true;
    last_poll_ms_ = now_ms;

    if (snap.dxgi_valid) {
        if (!has_dxgi_baseline_) {
            peak_local_budget_ = snap.local_budget;
            baseline_non_local_ = snap.non_local_usage;
            has_dxgi_baseline_ = true;
        } else {
            if (snap.local_budget > peak_local_budget_) peak_local_budget_ = snap.local_budget;
            // Track downward drift of non-local usage when healthy so the baseline stays tight.
            if (snap.non_local_usage < baseline_non_local_) {
                baseline_non_local_ = snap.non_local_usage;
            }
        }
    }

    const int64_t physical_reserve_mib = std::max<int64_t>(cfg_.base_reserve_mib, cfg_.floor_reserve_mib);
    const int64_t raw_headroom_mib = (snap.dxgi_valid && snap.nvml_valid)
                                         ? compute_adaptive_wddm_headroom_mib(
                                               snap.nvml_total, snap.nvml_free, snap.local_budget, snap.local_usage,
                                               peak_local_budget_, physical_reserve_mib, cfg_.requested_headroom_mib)
                                         : (cfg_.requested_headroom_mib >= 0
                                                ? std::clamp<int64_t>(cfg_.requested_headroom_mib, 0, kMaxHeadroomMiB)
                                                : 0);
    const int64_t allowed_headroom_mib = std::min(raw_headroom_mib, session_headroom_cap_mib_);
    const uint64_t allowed_headroom_bytes = (uint64_t) std::max<int64_t>(0, allowed_headroom_mib) * kMiB;
    dec.headroom_mib = allowed_headroom_mib;

    const uint64_t step_bytes = (uint64_t) cfg_.step_mib * kMiB;
    const uint64_t spill_thresh_bytes = (uint64_t) cfg_.spill_threshold_mib * kMiB;
    const int64_t floor_mib = std::min(cfg_.base_reserve_mib, cfg_.floor_reserve_mib);
    const uint64_t floor_bytes = (uint64_t) std::max<int64_t>(0, floor_mib) * kMiB;

    bool need_shrink = false;
    uint64_t deficit_bytes = 0;
    const char* reason = "";

    // 1. DXGI local VRAM budget overrun (beyond allowed headroom).
    if (snap.dxgi_valid && snap.local_usage > snap.local_budget + allowed_headroom_bytes) {
        need_shrink = true;
        deficit_bytes = snap.local_usage - snap.local_budget;
        reason = "dxgi-local-overrun";
    }
    // 2. WDDM shared-memory (non-local) spill spike while close to local budget.
    else if (snap.dxgi_valid && has_dxgi_baseline_ &&
             snap.non_local_usage > baseline_non_local_ + spill_thresh_bytes &&
             snap.local_usage + kSpillNearBudgetBytes >= snap.local_budget) {
        need_shrink = true;
        deficit_bytes = std::max(step_bytes, snap.non_local_usage - baseline_non_local_);
        reason = "wddm-shared-spill";
    }
    // 3. Card-wide NVML physical floor breach.
    else if (snap.nvml_valid && snap.nvml_free < floor_bytes) {
        need_shrink = true;
        deficit_bytes = floor_bytes - snap.nvml_free;
        reason = "nvml-physical-floor";
    }

    if (need_shrink) {
        session_headroom_cap_mib_ = std::max<int64_t>(0, session_headroom_cap_mib_ - kAutoGranularityMiB);
        cooldown_until_ms_ = now_ms + cfg_.cooldown_ms;
        const int64_t deficit_mib = round_up_step((int64_t) ((deficit_bytes + kMiB - 1) / kMiB), cfg_.step_mib);
        const int64_t gpu_free_mib = (int64_t) (snap.gpu_free / kMiB);
        int64_t target = std::max(snap.current_reserve_mib + cfg_.step_mib, gpu_free_mib + deficit_mib);
        if (snap.nvml_valid && snap.nvml_total > 0) {
            const int64_t total_mib = (int64_t) (snap.nvml_total / kMiB);
            target = std::min(target, total_mib);
        }
        ++shrink_count_;
        dec.action = WddmAction::Shrink;
        dec.target_reserve_mib = target;
        dec.headroom_mib = std::min(allowed_headroom_mib, session_headroom_cap_mib_);
        dec.reason = reason;
        return dec;
    }

    // Grow back toward base_reserve_mib only after cooldown and with comfortable headroom on all valid signals.
    if (snap.has_evicted && now_ms >= cooldown_until_ms_ && snap.current_reserve_mib > cfg_.base_reserve_mib) {
        const uint64_t margin_bytes = (uint64_t) cfg_.regrow_margin_mib * kMiB;
        const bool dxgi_ok = !snap.dxgi_valid ||
                             (snap.local_budget > snap.local_usage + margin_bytes &&
                              snap.non_local_usage <= baseline_non_local_ + kRegrowSpillSlackBytes);
        const bool nvml_ok = !snap.nvml_valid ||
                             snap.nvml_free > (uint64_t) std::max<int64_t>(0, cfg_.base_reserve_mib + cfg_.regrow_margin_mib) * kMiB;
        if (dxgi_ok && nvml_ok) {
            const int64_t grow_step = std::max<int64_t>(cfg_.step_mib * 2, 128);
            const int64_t target = std::max(cfg_.base_reserve_mib, snap.current_reserve_mib - grow_step);
            cooldown_until_ms_ = now_ms + cfg_.cooldown_ms / 2;
            ++grow_count_;
            dec.action = WddmAction::Grow;
            dec.target_reserve_mib = target;
            dec.reason = "wddm-headroom-regrow";
            return dec;
        }
    }

    return dec;
}

}  // namespace basalt::core
