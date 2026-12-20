// tests/core/wddm_guard_test.cpp - unit tests for WddmGuard and live Windows DXGI VRAM budget smoke test.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/wddm_guard.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr uint64_t kMiB = uint64_t(1) << 20;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

void test_rate_limiting() {
    basalt::core::WddmGuardConfig cfg;
    cfg.poll_interval_ms = 120;
    cfg.base_reserve_mib = 400;
    basalt::core::WddmGuard guard;
    guard.configure(cfg);

    check(guard.should_poll(1000), "first poll must be allowed");
    basalt::core::WddmSnapshot snap;
    snap.dxgi_valid = true;
    snap.local_budget = 7000 * kMiB;
    snap.local_usage = 6000 * kMiB;
    snap.non_local_usage = 100 * kMiB;
    snap.nvml_valid = true;
    snap.nvml_total = 8192 * kMiB;
    snap.nvml_free = 1500 * kMiB;
    snap.gpu_free = 800 * kMiB;
    snap.current_reserve_mib = 400;

    auto dec = guard.evaluate(snap, 1000);
    check(dec.action == basalt::core::WddmAction::None, "healthy snapshot must return None");
    check(!guard.should_poll(1050), "poll within interval must be rate-limited");
    check(!guard.should_poll(1119), "poll at interval-1 must be rate-limited");
    check(guard.should_poll(1120), "poll at interval must be allowed");
    std::printf("[PASS] rate limiting\n");
}

void test_dxgi_local_overrun_shrink() {
    basalt::core::WddmGuardConfig cfg;
    cfg.base_reserve_mib = 400;
    cfg.floor_reserve_mib = 256;
    cfg.step_mib = 64;
    cfg.cooldown_ms = 5000;
    cfg.requested_headroom_mib = 128;
    basalt::core::WddmGuard guard;
    guard.configure(cfg);

    basalt::core::WddmSnapshot snap;
    snap.dxgi_valid = true;
    snap.local_budget = 7000 * kMiB;
    snap.local_usage = 7200 * kMiB;  // 200 MiB overrun (> 128 MiB headroom)
    snap.non_local_usage = 50 * kMiB;
    snap.nvml_valid = true;
    snap.nvml_total = 8192 * kMiB;
    snap.nvml_free = 800 * kMiB;
    snap.gpu_free = 400 * kMiB;
    snap.current_reserve_mib = 400;

    auto dec = guard.evaluate(snap, 2000);
    check(dec.action == basalt::core::WddmAction::Shrink, "local overrun must trigger Shrink");
    check(std::strcmp(dec.reason, "dxgi-local-overrun") == 0, "reason must be dxgi-local-overrun");
    // deficit = 200 MiB -> rounded up to 64 MiB step = 256 MiB -> gpu_free (400) + 256 = 656 MiB
    check(dec.target_reserve_mib == 656, "target_reserve_mib must match rounded deficit");
    check(guard.session_headroom_cap_mib() == 64, "session_headroom_cap_mib must drop by 64 MiB");
    check(guard.shrink_count() == 1, "shrink_count must increment");
    std::printf("[PASS] dxgi local overrun shrink\n");
}

void test_wddm_shared_spill_shrink() {
    basalt::core::WddmGuardConfig cfg;
    cfg.base_reserve_mib = 400;
    cfg.spill_threshold_mib = 64;
    cfg.step_mib = 64;
    cfg.cooldown_ms = 5000;
    basalt::core::WddmGuard guard;
    guard.configure(cfg);

    basalt::core::WddmSnapshot base;
    base.dxgi_valid = true;
    base.local_budget = 7000 * kMiB;
    base.local_usage = 6500 * kMiB;
    base.non_local_usage = 200 * kMiB;
    base.gpu_free = 500 * kMiB;
    base.current_reserve_mib = 400;
    check(guard.evaluate(base, 1000).action == basalt::core::WddmAction::None, "baseline must be None");

    // Near local budget (within 128 MiB) + 96 MiB non-local spill above baseline -> Shrink.
    basalt::core::WddmSnapshot spill = base;
    spill.local_usage = 6950 * kMiB;
    spill.non_local_usage = 296 * kMiB;
    auto dec = guard.evaluate(spill, 1200);
    check(dec.action == basalt::core::WddmAction::Shrink, "shared spill must trigger Shrink");
    check(std::strcmp(dec.reason, "wddm-shared-spill") == 0, "reason must be wddm-shared-spill");
    check(dec.target_reserve_mib >= 464, "target_reserve_mib must exceed current reserve by at least step");
    std::printf("[PASS] wddm shared spill shrink\n");
}

void test_nvml_floor_and_hysteresis_regrow() {
    basalt::core::WddmGuardConfig cfg;
    cfg.base_reserve_mib = 400;
    cfg.floor_reserve_mib = 256;
    cfg.regrow_margin_mib = 128;
    cfg.step_mib = 64;
    cfg.cooldown_ms = 5000;
    basalt::core::WddmGuard guard;
    guard.configure(cfg);

    basalt::core::WddmSnapshot low;
    low.dxgi_valid = true;
    low.local_budget = 7000 * kMiB;
    low.local_usage = 6800 * kMiB;
    low.non_local_usage = 100 * kMiB;
    low.nvml_valid = true;
    low.nvml_total = 8192 * kMiB;
    low.nvml_free = 150 * kMiB;  // below 256 MiB floor
    low.gpu_free = 400 * kMiB;
    low.current_reserve_mib = 400;

    auto sdec = guard.evaluate(low, 1000);
    check(sdec.action == basalt::core::WddmAction::Shrink, "nvml floor breach must trigger Shrink");
    check(std::strcmp(sdec.reason, "nvml-physical-floor") == 0, "reason must be nvml-physical-floor");
    const int64_t shrunk_reserve = sdec.target_reserve_mib;

    // Healthy snapshot during cooldown must NOT regrow.
    basalt::core::WddmSnapshot healthy;
    healthy.dxgi_valid = true;
    healthy.local_budget = 7000 * kMiB;
    healthy.local_usage = 6200 * kMiB;
    healthy.non_local_usage = 100 * kMiB;
    healthy.nvml_valid = true;
    healthy.nvml_total = 8192 * kMiB;
    healthy.nvml_free = 1200 * kMiB;
    healthy.gpu_free = 800 * kMiB;
    healthy.has_evicted = true;
    healthy.current_reserve_mib = shrunk_reserve;

    check(guard.evaluate(healthy, 3000).action == basalt::core::WddmAction::None,
          "must not regrow during cooldown");
    auto gdec = guard.evaluate(healthy, 6100);
    check(gdec.action == basalt::core::WddmAction::Grow, "must regrow after cooldown with ample headroom");
    check(gdec.target_reserve_mib < shrunk_reserve, "regrow must lower reserve");
    check(gdec.target_reserve_mib >= cfg.base_reserve_mib, "regrow must not drop below base_reserve_mib");
    check(guard.grow_count() == 1, "grow_count must increment");
    std::printf("[PASS] nvml floor and hysteresis regrow\n");
}

void test_adaptive_headroom_math() {
    using basalt::core::compute_adaptive_wddm_headroom_mib;
    check(compute_adaptive_wddm_headroom_mib(8192 * kMiB, 1024 * kMiB, 7000 * kMiB, 6500 * kMiB,
                                             7000 * kMiB, 400, 128) == 128,
          "explicit headroom passthrough");
    check(compute_adaptive_wddm_headroom_mib(8192 * kMiB, 1024 * kMiB, 7000 * kMiB, 6500 * kMiB,
                                             7000 * kMiB, 400, 999) == 512,
          "explicit headroom clamped to 512");
    // Auto mode: total 8192, peak/cur budget 7000 -> base_slack 1192 MiB.
    // local 6500, free 1024 -> used_total 7168 -> other_used 668 MiB.
    // deductions = 400 + 668 + 64 + 0 = 1132 -> avail 60 MiB -> floor to 64 MiB = 0.
    check(compute_adaptive_wddm_headroom_mib(8192 * kMiB, 1024 * kMiB, 7000 * kMiB, 6500 * kMiB,
                                             7000 * kMiB, 400, -1) == 0,
          "auto headroom floors to 64 MiB granularity");
    // Auto mode with ample slack: total 8192, budget 7000 -> slack 1192; local 6500, free 1692 -> other_used 0.
    // deductions = 400 + 0 + 64 + 0 = 464 -> avail 728 -> clamped 512.
    check(compute_adaptive_wddm_headroom_mib(8192 * kMiB, 1692 * kMiB, 7000 * kMiB, 6500 * kMiB,
                                             7000 * kMiB, 400, -1) == 512,
          "auto headroom clamps ample slack to 512");
    // Auto mode with budget drop of 256 MiB: slack 1192, other 0, reserve 400, cushion 64, drop 256 -> 472 -> 448.
    check(compute_adaptive_wddm_headroom_mib(8192 * kMiB, 1692 * kMiB, 6744 * kMiB, 6500 * kMiB,
                                             7000 * kMiB, 400, -1) == 448,
          "auto headroom deducts live budget drop");
    check(compute_adaptive_wddm_headroom_mib(0, 0, 0, 0, 0, 400, -1) == 0,
          "auto headroom returns 0 on invalid input");
    std::printf("[PASS] adaptive headroom math\n");
}

void test_live_dxgi_smoke() {
#if defined(_WIN32)
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("[SKIP] no CUDA device for live DXGI smoke test\n");
        return;
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        std::printf("[SKIP] cannot select CUDA device 0\n");
        return;
    }
    basalt::platform::VramBudget b;
    const bool ok = basalt::core::query_current_device_vram_budget(b);
    check(ok && b.valid && b.local_budget > 0, "live DXGI query must succeed on Windows CUDA GPU");
    constexpr double GiB = 1073741824.0;
    std::printf("[PASS] live DXGI VRAM budget: local %.2f/%.2f GiB, non-local %.2f/%.2f GiB\n",
                (double) b.local_usage / GiB, (double) b.local_budget / GiB,
                (double) b.non_local_usage / GiB, (double) b.non_local_budget / GiB);
#else
    std::printf("[SKIP] live DXGI smoke test is Windows-only\n");
#endif
}

}  // namespace

int main() {
    test_rate_limiting();
    test_dxgi_local_overrun_shrink();
    test_wddm_shared_spill_shrink();
    test_nvml_floor_and_hysteresis_regrow();
    test_adaptive_headroom_math();
    test_live_dxgi_smoke();
    std::printf("ALL WDDM GUARD TESTS PASSED!\n");
    return 0;
}
