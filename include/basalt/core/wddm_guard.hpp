// include/basalt/core/wddm_guard.hpp - live Windows WDDM VRAM budget guard with adaptive headroom and hysteresis.
//
// Inspired by KVMem/PolyStrata's adaptive WDDM headroom & budget guard (Apache-2.0): polls per-process DXGI
// Local/Non-Local budgets and card-wide NVML free VRAM at a rate-limited interval, detects DXGI local overruns,
// WDDM shared-memory spills, and physical-floor breaches, and emits Shrink/Grow reserve targets with cooldown
// hysteresis to prevent implicit paging jitter and thrashing.
#pragma once

#include <cstdint>

namespace basalt::core {

struct WddmGuardConfig {
    bool enabled = true;
    int64_t poll_interval_ms = 120;      ///< minimum time between OS/DXGI/NVML polls
    int64_t cooldown_ms = 5000;          ///< hysteresis cooldown after shrink before regrow
    int64_t base_reserve_mib = 400;      ///< startup reserve the engine targets when healthy
    int64_t floor_reserve_mib = 256;     ///< hard physical NVML floor triggering shrink
    int64_t spill_threshold_mib = 64;    ///< non-local growth above baseline triggering shrink
    int64_t regrow_margin_mib = 128;     ///< extra headroom required before stepping reserve back down
    int64_t step_mib = 64;               ///< shrink rounding step (and half of grow step floor)
    int requested_headroom_mib = 0;      ///< 0 = strict DXGI budget, -1 = auto slack, >0 capped at 512 MiB
};

struct WddmSnapshot {
    uint64_t local_budget = 0;
    uint64_t local_usage = 0;
    uint64_t non_local_usage = 0;
    uint64_t nvml_free = 0;
    uint64_t nvml_total = 0;
    uint64_t gpu_free = 0;
    bool dxgi_valid = false;
    bool nvml_valid = false;
    bool has_evicted = false;
    int64_t current_reserve_mib = 400;
};

enum class WddmAction {
    None,
    Shrink,
    Grow,
};

struct WddmDecision {
    WddmAction action = WddmAction::None;
    int64_t target_reserve_mib = 0;
    int64_t headroom_mib = 0;
    const char* reason = "";
};

/// Computes the effective steady-decode WDDM headroom ceiling (MiB above DXGI local budget).
/// Explicit non-negative values are clamped to [0, 512]. Negative values enable auto mode, sizing headroom
/// from unclaimed WDDM slack minus competing processes' VRAM, physical_reserve_mib, a 64 MiB cliff cushion,
/// and any live DXGI budget drop, floored to 64 MiB granularity.
int64_t compute_adaptive_wddm_headroom_mib(uint64_t physical_total, uint64_t physical_free,
                                           uint64_t dxgi_budget, uint64_t dxgi_local,
                                           uint64_t dxgi_budget_peak, int64_t physical_reserve_mib,
                                           int requested_headroom_mib);

class WddmGuard {
public:
    void configure(const WddmGuardConfig& cfg);
    const WddmGuardConfig& config() const { return cfg_; }

    /// Fast-path gate evaluated before any DXGI/NVML/CUDA calls.
    bool should_poll(int64_t now_ms) const;

    /// Evaluates a freshly collected telemetry snapshot and returns a Shrink/Grow/None decision.
    WddmDecision evaluate(const WddmSnapshot& snap, int64_t now_ms);

    uint64_t shrink_count() const { return shrink_count_; }
    uint64_t grow_count() const { return grow_count_; }
    int64_t session_headroom_cap_mib() const { return session_headroom_cap_mib_; }
    uint64_t baseline_non_local_bytes() const { return baseline_non_local_; }
    uint64_t peak_local_budget_bytes() const { return peak_local_budget_; }

private:
    WddmGuardConfig cfg_{};
    bool has_poll_ = false;
    int64_t last_poll_ms_ = 0;
    int64_t cooldown_until_ms_ = 0;
    bool has_dxgi_baseline_ = false;
    uint64_t peak_local_budget_ = 0;
    uint64_t baseline_non_local_ = 0;
    int64_t session_headroom_cap_mib_ = 512;
    uint64_t shrink_count_ = 0;
    uint64_t grow_count_ = 0;
};

}  // namespace basalt::core
