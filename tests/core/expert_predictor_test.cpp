// tests/core/expert_predictor_test.cpp - unit tests for cross-layer ExpertPredictor.
#include "basalt/core/expert_predictor.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

using basalt::core::ExpertPredictor;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

void test_markov_convergence() {
    constexpr int L = 8;
    constexpr int E = 64;
    ExpertPredictor pred;
    ExpertPredictor::Config cfg;
    cfg.max_l1 = 4;
    cfg.max_l2 = 2;
    cfg.warmup_issued = 16;
    pred.init(L, E, cfg);

    auto all_cold = [](int, int32_t) { return true; };

    // Deterministic chain: layer l picks expert (seed + l * 3) % E (plus a second correlated expert).
    for (int w = 0; w < 25; ++w) {
        if (w == 15) pred.reset_stats();  // measure steady-state hit rate after learning
        pred.begin_window();
        const int seed = w % 4;
        for (int l = 0; l < L; ++l) {
            int32_t ids[2] = {(seed + l * 3) % E, (seed + l * 3 + 17) % E};
            int32_t p1[ExpertPredictor::kMaxPred];
            int32_t p2[ExpertPredictor::kMaxPred];
            int n1 = 0, n2 = 0;
            pred.observe_and_predict(l, ids, 2, ids, 2, all_cold, p1, n1, p2, n2);
        }
    }
    const auto st = pred.stats();
    std::printf("[PASS] markov convergence: %.1f%% hit (%llu/%llu)\n",
                st.hit_rate() * 100.0, (unsigned long long) st.total_hits, (unsigned long long) st.total_issued);
    check(st.total_issued > 0 && st.hit_rate() > 0.90, "markov hit rate must exceed 90%");
}

void test_resident_filtering() {
    constexpr int L = 4;
    constexpr int E = 32;
    ExpertPredictor pred;
    pred.init(L, E);

    // Experts 0..15 are VRAM-resident (hot), 16..31 are cold.
    auto is_cold = [](int, int32_t e) { return e >= 16; };
    for (int w = 0; w < 10; ++w) {
        pred.begin_window();
        for (int l = 0; l < L; ++l) {
            int32_t all_ids[2] = {2, 20};
            int32_t cold_ids[1] = {20};
            int32_t p1[ExpertPredictor::kMaxPred];
            int32_t p2[ExpertPredictor::kMaxPred];
            int n1 = 0, n2 = 0;
            pred.observe_and_predict(l, all_ids, 2, cold_ids, 1, is_cold, p1, n1, p2, n2);
            for (int i = 0; i < n1; ++i) check(p1[i] >= 16, "l+1 prediction must never include hot expert");
            for (int i = 0; i < n2; ++i) check(p2[i] >= 16, "l+2 prediction must never include hot expert");
        }
    }
    std::printf("[PASS] resident filtering\n");
}

void test_noise_throttling_and_recovery() {
    constexpr int L = 6;
    constexpr int E = 128;
    ExpertPredictor pred;
    ExpertPredictor::Config cfg;
    cfg.max_l1 = 4;
    cfg.max_l2 = 2;
    cfg.min_precision = 0.15f;
    cfg.high_precision = 0.30f;
    cfg.warmup_issued = 12;
    cfg.probe_period = 8;
    cfg.min_emit_score = 2;
    cfg.min_edge_score = 2;
    pred.init(L, E, cfg);

    std::mt19937 rng(42);
    std::uniform_int_distribution<int32_t> dist(0, E - 1);
    auto all_cold = [](int, int32_t) { return true; };

    // Phase 1: uniform random noise -> precision gate must throttle issuance.
    for (int w = 0; w < 80; ++w) {
        pred.begin_window();
        for (int l = 0; l < L; ++l) {
            int32_t ids[2] = {dist(rng), dist(rng)};
            int32_t p1[ExpertPredictor::kMaxPred];
            int32_t p2[ExpertPredictor::kMaxPred];
            int n1 = 0, n2 = 0;
            pred.observe_and_predict(l, ids, 2, ids, 2, all_cold, p1, n1, p2, n2);
        }
    }
    const auto noise_st = pred.stats();
    check(noise_st.total_throttled > 100, "noise phase must trigger heavy throttling");

    // Phase 2: switch to deterministic pattern -> periodic probes must recover prediction!
    uint64_t issued_after_recover = 0;
    uint64_t hits_after_recover = 0;
    for (int w = 0; w < 120; ++w) {
        const auto before = pred.stats();
        pred.begin_window();
        for (int l = 0; l < L; ++l) {
            int32_t ids[2] = {(l * 5 + 3) % E, (l * 5 + 4) % E};
            int32_t p1[ExpertPredictor::kMaxPred];
            int32_t p2[ExpertPredictor::kMaxPred];
            int n1 = 0, n2 = 0;
            pred.observe_and_predict(l, ids, 2, ids, 2, all_cold, p1, n1, p2, n2);
        }
        if (w >= 90) {
            const auto after = pred.stats();
            issued_after_recover += after.total_issued - before.total_issued;
            hits_after_recover += after.total_hits - before.total_hits;
        }
    }
    const double rec_rate = issued_after_recover > 0 ? (double) hits_after_recover / (double) issued_after_recover : 0.0;
    std::printf("[PASS] noise throttling (throttled=%llu) & recovery (%.1f%% hit, %llu/%llu)\n",
                (unsigned long long) noise_st.total_throttled, rec_rate * 100.0,
                (unsigned long long) hits_after_recover, (unsigned long long) issued_after_recover);
    check(issued_after_recover > 0 && rec_rate > 0.70, "predictor must recover after switching from noise to pattern");
}

void test_min_support_suppresses_noise() {
    constexpr int L = 6;
    constexpr int E = 128;
    ExpertPredictor pred;
    pred.init(L, E);

    std::mt19937 rng(123);
    std::uniform_int_distribution<int32_t> dist(0, E - 1);
    auto all_cold = [](int, int32_t) { return true; };

    for (int w = 0; w < 60; ++w) {
        pred.begin_window();
        for (int l = 0; l < L; ++l) {
            int32_t ids[2] = {dist(rng), dist(rng)};
            int32_t p1[ExpertPredictor::kMaxPred];
            int32_t p2[ExpertPredictor::kMaxPred];
            int n1 = 0, n2 = 0;
            pred.observe_and_predict(l, ids, 2, ids, 2, all_cold, p1, n1, p2, n2);
        }
    }
    const auto st = pred.stats();
    std::printf("[PASS] min-support noise suppression: issued=%llu (hits=%llu, throttled=%llu)\n",
                (unsigned long long) st.total_issued, (unsigned long long) st.total_hits,
                (unsigned long long) st.total_throttled);
    check(st.total_issued < 20, "default min-support must suppress blind noise prefetches");
}

void test_boundaries() {
    constexpr int L = 4;
    constexpr int E = 16;
    ExpertPredictor pred;
    pred.init(L, E);
    auto all_cold = [](int, int32_t) { return true; };

    int32_t bad_ids[3] = {-1, 999, 5};
    int32_t p1[ExpertPredictor::kMaxPred];
    int32_t p2[ExpertPredictor::kMaxPred];
    int n1 = 0, n2 = 0;

    pred.begin_window();
    pred.observe_and_predict(L - 2, bad_ids, 3, nullptr, 0, all_cold, p1, n1, p2, n2);
    check(n2 == 0, "layer L-2 must not emit l+2 predictions");
    pred.observe_and_predict(L - 1, bad_ids, 3, nullptr, 0, all_cold, p1, n1, p2, n2);
    check(n1 == 0 && n2 == 0, "layer L-1 must not emit predictions");
    pred.observe_and_predict(L, bad_ids, 3, nullptr, 0, all_cold, p1, n1, p2, n2);
    check(n1 == 0 && n2 == 0, "out-of-range layer must be ignored");
    std::printf("[PASS] boundary safety\n");
}

}  // namespace

int main() {
    test_markov_convergence();
    test_resident_filtering();
    test_noise_throttling_and_recovery();
    test_min_support_suppresses_noise();
    test_boundaries();
    std::printf("ALL EXPERT PREDICTOR TESTS PASSED!\n");
    return 0;
}
