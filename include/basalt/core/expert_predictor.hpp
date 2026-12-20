// include/basalt/core/expert_predictor.hpp - lightweight cross-layer expert predictor with online precision gating.
//
// Inspired by Magnitude's lookahead expert prefetch & calibrated interest ledger (Apache-2.0): tracks compact
// Space-Saving co-activation tables for (layer -> layer+1) and (layer -> layer+2) cold misses, verifies predictions
// when execution reaches the target layer, and gates/throttles issuance per layer with an EWMA precision floor
// and periodic probe recovery so unpredictable layers stop wasting OS/SSD read-ahead bandwidth.
#pragma once

#include <cstdint>
#include <type_traits>
#include <vector>

namespace basalt::core {

class ExpertPredictor {
public:
    static constexpr int kSlots = 4;
    static constexpr int kMaxPred = 12;
    static constexpr int kMaxActive = 64;

    struct Config {
        int max_l1 = 1;
        int max_l2 = 0;
        float min_precision = 0.40f;
        float high_precision = 0.55f;
        uint32_t warmup_issued = 16;
        uint32_t probe_period = 24;
        uint16_t min_emit_score = 10;
        uint16_t min_edge_score = 4;
    };

    struct Stats {
        uint64_t total_issued = 0;
        uint64_t total_hits = 0;
        uint64_t total_throttled = 0;
        double hit_rate() const {
            return total_issued > 0 ? (double) total_hits / (double) total_issued : 0.0;
        }
    };

    using IsColdFn = bool (*)(void* ctx, int layer, int32_t expert);

    void init(int n_layers, int n_expert, Config cfg = {});
    bool ready() const { return n_layers_ > 0 && n_expert_ > 0 && !trans1_.empty(); }
    const Config& config() const { return cfg_; }
    Stats stats() const { return stats_; }
    void reset_stats();

    /// Resets per-window previous-layer active expert history (call at layer 0 / start of each decode window).
    void begin_window();

    /// Scores pending predictions for `layer`, updates l-1 -> l and l-2 -> l transition tables with `cold_ids`,
    /// predicts cold experts for `layer + 1` (into `out_l1`) and `layer + 2` (into `out_l2`) filtered by `is_cold`,
    /// and shifts previous-layer active expert history. Zero heap allocation during decode.
    void observe_and_predict(int layer, const int32_t* all_ids, int n_all,
                             const int32_t* cold_ids, int n_cold,
                             IsColdFn is_cold, void* is_cold_ctx,
                             int32_t* out_l1, int& n_l1,
                             int32_t* out_l2, int& n_l2);

    template <class Fn>
    void observe_and_predict(int layer, const int32_t* all_ids, int n_all,
                             const int32_t* cold_ids, int n_cold,
                             Fn&& is_cold,
                             int32_t* out_l1, int& n_l1,
                             int32_t* out_l2, int& n_l2) {
        auto thunk = [](void* ctx, int l, int32_t e) -> bool {
            return (*static_cast<std::remove_reference_t<Fn>*>(ctx))(l, e);
        };
        observe_and_predict(layer, all_ids, n_all, cold_ids, n_cold, thunk, &is_cold, out_l1, n_l1, out_l2, n_l2);
    }

private:
    struct Slot {
        int16_t expert = -1;
        uint16_t score = 0;
    };

    struct LayerGate {
        float hits_ewma = 0.0f;
        float issued_ewma = 0.0f;
        uint32_t issued_total = 0;
        uint32_t probe_tick = 0;
    };

    void update_slot(Slot* slots, int32_t dst);
    void predict_target(const Slot* table, int src_layer, int target_layer,
                        const int32_t* all_ids, int n_all, int want,
                        IsColdFn is_cold, void* is_cold_ctx,
                        int32_t* out, int& n_out);

    int n_layers_ = 0;
    int n_expert_ = 0;
    Config cfg_{};
    Stats stats_{};

    std::vector<Slot> trans1_;      ///< [n_layers * n_expert * kSlots] for l -> l+1
    std::vector<Slot> trans2_;      ///< [n_layers * n_expert * kSlots] for l -> l+2
    std::vector<LayerGate> gates_;  ///< [n_layers]

    std::vector<int32_t> pending_;  ///< [n_layers * kMaxPred]
    std::vector<uint8_t> pend_n_;   ///< [n_layers]

    int32_t prev1_[kMaxActive] = {};
    int prev1_n_ = 0;
    int prev1_layer_ = -1;
    int32_t prev2_[kMaxActive] = {};
    int prev2_n_ = 0;
    int prev2_layer_ = -1;
};

}  // namespace basalt::core
