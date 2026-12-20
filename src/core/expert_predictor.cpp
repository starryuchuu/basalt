// src/core/expert_predictor.cpp - compact cross-layer expert predictor with online precision gating.
// Inspired by Magnitude's lookahead expert prefetch & calibrated interest ledger (Apache-2.0).
#include "basalt/core/expert_predictor.hpp"

#include <algorithm>

namespace basalt::core {
namespace {

constexpr uint16_t kScoreInc = 2;
constexpr uint16_t kScoreMax = 4096;
constexpr float kEwmaDecay = 0.95f;
constexpr int kMaxCand = 96;

struct Cand {
    int32_t expert = -1;
    uint32_t score = 0;
    uint16_t max_edge = 0;
};

}  // namespace

void ExpertPredictor::init(int n_layers, int n_expert, Config cfg) {
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    cfg_ = cfg;
    if (cfg_.max_l1 < 0) cfg_.max_l1 = 0;
    if (cfg_.max_l1 > kMaxPred) cfg_.max_l1 = kMaxPred;
    if (cfg_.max_l2 < 0) cfg_.max_l2 = 0;
    if (cfg_.max_l2 > kMaxPred) cfg_.max_l2 = kMaxPred;
    if (cfg_.probe_period == 0) cfg_.probe_period = 16;

    stats_ = Stats{};
    if (n_layers_ <= 0 || n_expert_ <= 0 || n_expert_ > 32767) {
        trans1_.clear();
        trans2_.clear();
        gates_.clear();
        pending_.clear();
        pend_n_.clear();
        n_layers_ = 0;
        n_expert_ = 0;
        return;
    }

    const size_t total_slots = (size_t) n_layers_ * (size_t) n_expert_ * (size_t) kSlots;
    trans1_.assign(total_slots, Slot{});
    trans2_.assign(total_slots, Slot{});
    gates_.assign((size_t) n_layers_, LayerGate{});
    pending_.assign((size_t) n_layers_ * (size_t) kMaxPred, -1);
    pend_n_.assign((size_t) n_layers_, 0);
    begin_window();
}

void ExpertPredictor::reset_stats() {
    stats_ = Stats{};
    for (LayerGate& g : gates_) g = LayerGate{};
    std::fill(pend_n_.begin(), pend_n_.end(), (uint8_t) 0);
}

void ExpertPredictor::begin_window() {
    prev1_n_ = 0;
    prev1_layer_ = -1;
    prev2_n_ = 0;
    prev2_layer_ = -1;
}

void ExpertPredictor::update_slot(Slot* slots, int32_t dst) {
    int empty = -1;
    int lowest = 0;
    uint16_t lowest_score = slots[0].score;

    for (int s = 0; s < kSlots; ++s) {
        if (slots[s].expert == (int16_t) dst) {
            if (slots[s].score >= kScoreMax - kScoreInc) {
                for (int j = 0; j < kSlots; ++j) slots[j].score >>= 1;
            }
            slots[s].score = (uint16_t) (slots[s].score + kScoreInc);
            return;
        }
        if (slots[s].expert < 0 && empty < 0) empty = s;
        if (slots[s].score < lowest_score) {
            lowest_score = slots[s].score;
            lowest = s;
        }
    }

    if (empty >= 0) {
        slots[empty].expert = (int16_t) dst;
        slots[empty].score = kScoreInc;
        return;
    }

    // Space-Saving eviction: replace lowest when its decayed score drops to <= 1, else decrement.
    if (lowest_score <= 1) {
        slots[lowest].expert = (int16_t) dst;
        slots[lowest].score = kScoreInc;
    } else {
        slots[lowest].score = (uint16_t) (lowest_score - 1);
    }
}

void ExpertPredictor::predict_target(const Slot* table, int src_layer, int target_layer,
                                     const int32_t* all_ids, int n_all, int want,
                                     IsColdFn is_cold, void* is_cold_ctx,
                                     int32_t* out, int& n_out) {
    n_out = 0;
    if (want <= 0 || target_layer < 0 || target_layer >= n_layers_) return;
    if (want > kMaxPred) want = kMaxPred;

    Cand cands[kMaxCand];
    int n_cands = 0;

    const size_t layer_base = (size_t) src_layer * (size_t) n_expert_ * (size_t) kSlots;
    for (int i = 0; i < n_all; ++i) {
        const int32_t src_e = all_ids[i];
        if (src_e < 0 || src_e >= n_expert_) continue;
        const Slot* slots = table + layer_base + (size_t) src_e * (size_t) kSlots;
        for (int s = 0; s < kSlots; ++s) {
            const int32_t cand = slots[s].expert;
            if (cand < 0 || cand >= n_expert_ || slots[s].score == 0) continue;

            int found = -1;
            for (int c = 0; c < n_cands; ++c) {
                if (cands[c].expert == cand) {
                    found = c;
                    break;
                }
            }
            if (found >= 0) {
                cands[found].score += slots[s].score;
                cands[found].max_edge = std::max(cands[found].max_edge, slots[s].score);
            } else if (n_cands < kMaxCand) {
                cands[n_cands++] = Cand{cand, slots[s].score, slots[s].score};
            } else {
                // Replace the smallest candidate if this single slot outranks it.
                int min_idx = 0;
                for (int c = 1; c < kMaxCand; ++c)
                    if (cands[c].score < cands[min_idx].score) min_idx = c;
                if (slots[s].score > cands[min_idx].score)
                    cands[min_idx] = Cand{cand, slots[s].score, slots[s].score};
            }
        }
    }

    if (n_cands == 0) return;

    std::sort(cands, cands + n_cands, [](const Cand& a, const Cand& b) {
        return a.score != b.score ? a.score > b.score : a.expert < b.expert;
    });

    int32_t* pend = pending_.data() + (size_t) target_layer * (size_t) kMaxPred;
    int pn = (int) pend_n_[(size_t) target_layer];
    uint32_t top_score = 0;
    for (int i = 0; i < n_cands && n_out < want; ++i) {
        if (cands[i].score < cfg_.min_emit_score) break;
        if (cands[i].max_edge < cfg_.min_edge_score) continue;
        if (n_out > 0 && cands[i].score < top_score / 2) break;
        const int32_t e = cands[i].expert;
        if (is_cold != nullptr && !is_cold(is_cold_ctx, target_layer, e)) continue;
        bool dup = false;
        for (int p = 0; p < pn; ++p) {
            if (pend[p] == e) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        if (n_out == 0) top_score = cands[i].score;
        out[n_out++] = e;
        if (pn < kMaxPred) pend[pn++] = e;
    }
    pend_n_[(size_t) target_layer] = (uint8_t) pn;
}

void ExpertPredictor::observe_and_predict(int layer, const int32_t* all_ids, int n_all,
                                          const int32_t* cold_ids, int n_cold,
                                          IsColdFn is_cold, void* is_cold_ctx,
                                          int32_t* out_l1, int& n_l1,
                                          int32_t* out_l2, int& n_l2) {
    n_l1 = 0;
    n_l2 = 0;
    if (!ready() || layer < 0 || layer >= n_layers_) return;

    // 1. Score pending predictions for `layer` against actual cold misses.
    const uint8_t pn = pend_n_[(size_t) layer];
    if (pn > 0) {
        const int32_t* pend = pending_.data() + (size_t) layer * (size_t) kMaxPred;
        uint32_t hits = 0;
        for (int p = 0; p < (int) pn; ++p) {
            const int32_t pe = pend[p];
            for (int c = 0; c < n_cold; ++c) {
                if (cold_ids[c] == pe) {
                    ++hits;
                    break;
                }
            }
        }
        LayerGate& g = gates_[(size_t) layer];
        g.hits_ewma = g.hits_ewma * kEwmaDecay + (float) hits;
        g.issued_ewma = g.issued_ewma * kEwmaDecay + (float) pn;
        g.issued_total += pn;
        stats_.total_issued += pn;
        stats_.total_hits += hits;
        pend_n_[(size_t) layer] = 0;
    }

    // 2. Update transition tables from prev1 (l-1 -> l) and prev2 (l-2 -> l) using cold misses.
    if (n_cold > 0) {
        if (prev1_layer_ == layer - 1 && prev1_n_ > 0) {
            const size_t base = (size_t) prev1_layer_ * (size_t) n_expert_ * (size_t) kSlots;
            for (int i = 0; i < prev1_n_; ++i) {
                const int32_t se = prev1_[i];
                if (se < 0 || se >= n_expert_) continue;
                Slot* slots = trans1_.data() + base + (size_t) se * (size_t) kSlots;
                for (int c = 0; c < n_cold; ++c) {
                    const int32_t de = cold_ids[c];
                    if (de >= 0 && de < n_expert_) update_slot(slots, de);
                }
            }
        }
        if (prev2_layer_ == layer - 2 && prev2_n_ > 0) {
            const size_t base = (size_t) prev2_layer_ * (size_t) n_expert_ * (size_t) kSlots;
            for (int i = 0; i < prev2_n_; ++i) {
                const int32_t se = prev2_[i];
                if (se < 0 || se >= n_expert_) continue;
                Slot* slots = trans2_.data() + base + (size_t) se * (size_t) kSlots;
                for (int c = 0; c < n_cold; ++c) {
                    const int32_t de = cold_ids[c];
                    if (de >= 0 && de < n_expert_) update_slot(slots, de);
                }
            }
        }
    }

    // 3. Determine target budgets for layer+1 and layer+2 from each target layer's online precision gate.
    auto budget_for = [&](int target_layer, int max_k, int warmup_k, int probe_k) -> int {
        if (target_layer >= n_layers_ || max_k <= 0) return 0;
        LayerGate& g = gates_[(size_t) target_layer];
        if (g.issued_total < cfg_.warmup_issued) return std::min(warmup_k, max_k);
        const float prec = g.issued_ewma > 1e-6f ? g.hits_ewma / g.issued_ewma : 0.0f;
        if (prec >= cfg_.high_precision) return max_k;
        if (prec >= cfg_.min_precision) return probe_k > 0 ? std::max(1, max_k / 2) : 0;
        if (probe_k > 0) {
            ++g.probe_tick;
            if (g.probe_tick % cfg_.probe_period == 0) return std::min(probe_k, max_k);
        }
        ++stats_.total_throttled;
        return 0;
    };

    const int want_l1 = budget_for(layer + 1, cfg_.max_l1, 1, 1);
    const int want_l2 = budget_for(layer + 2, cfg_.max_l2, 0, 0);

    // 4. Emit filtered predictions for layer+1 and layer+2.
    if (all_ids != nullptr && n_all > 0) {
        if (want_l1 > 0) {
            predict_target(trans1_.data(), layer, layer + 1, all_ids, n_all, want_l1,
                           is_cold, is_cold_ctx, out_l1, n_l1);
        }
        if (want_l2 > 0) {
            predict_target(trans2_.data(), layer, layer + 2, all_ids, n_all, want_l2,
                           is_cold, is_cold_ctx, out_l2, n_l2);
        }
    }

    // 5. Shift previous-layer active expert history.
    prev2_n_ = prev1_n_;
    prev2_layer_ = prev1_layer_;
    for (int i = 0; i < prev1_n_; ++i) prev2_[i] = prev1_[i];

    const int copy_n = all_ids != nullptr && n_all > 0 ? std::min(n_all, kMaxActive) : 0;
    prev1_n_ = copy_n;
    prev1_layer_ = layer;
    for (int i = 0; i < copy_n; ++i) prev1_[i] = all_ids[i];
}

}  // namespace basalt::core
