#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "scrabble/game.hpp"
#include "scrabble/movegen.hpp"
#include "scrabble/types.hpp"

namespace scrabble {

struct BayesianConfig {
    float temperature{10.0f};      // Opponent rationality Boltzmann temperature (pts); lower = sharper inference
    float min_weight{0.02f};       // Likelihood floor to prevent particle collapse on bluffs / unusual plays
    int pool_multiplier{4};        // SIR particle pool size = clamp(K * pool_multiplier, 32, max_pool)
    int max_pool{320};             // Hard cap on SIR particle count for < 2 ms latency on 8T
    int min_kept_tiles{2};         // Skip inference if opponent kept < 2 tiles from previous move
    int threads{1};                // Worker threads for parallel particle scoring
};

struct SampledWorld {
    Rack opp_rack{};
    std::array<uint8_t, 86> bag{};
    int bag_len{0};
};

struct BayesianBeliefSummary {
    bool active{false};            // True if Bayesian SIR ran; false if uniform fallback or exact bag==0
    int pool_size{0};
    int kept_tiles{0};
    float effective_sample_size{0.0f};
    float prior_opp_prob{0.0f};    // Uniform prior P(a given unseen copy is on opponent's rack)
    // Posterior P(a given unseen copy of tile `i` is on opponent's rack), in [0, 1] (0 if unseen[i]==0)
    std::array<float, kAlphabetSize + 1> tile_on_opp_prob{};
    std::vector<SampledWorld> worlds;
};

// Strictly information-set-compliant Bayesian Opponent Rack Inference via
// Sampling-Importance-Resampling (SIR):
//
//   Given ONLY `state.unseen_counts(mover)` and the opponent's publicly observed previous
//   move (`state.last_move_by[opp]`), we sample candidate splits of `unseen_now` into
//   `(L_kept, drawn_d, sim_bag)`, reconstruct the opponent's hypothetical prior rack
//   `R_prev = L_kept U played_tiles(m_prev)`, score `R_prev` against ONE precomputed
//   `PreparedBoard(board_before)` to compute regret Delta = V*(R_prev) - V(m_prev),
//   weight each particle by `max(min_weight, exp(-Delta / temperature))`, and draw K
//   low-variance posterior worlds via systematic resampling!
class BayesianRackSampler {
public:
    explicit BayesianRackSampler(const MoveGenerator& movegen, BayesianConfig config = {}) noexcept
        : movegen_(movegen), config_(config) {}

    [[nodiscard]] const BayesianConfig& config() const noexcept { return config_; }

    // Sample `num_worlds` opponent rack + ordered bag worlds from the Bayesian posterior
    // (automatically falls back to exact K=1 when bag==0, or uniform CRN when opponent
    // kept < min_kept_tiles or exchanged). Also computes per-tile posterior marginals!
    [[nodiscard]] BayesianBeliefSummary sample_worlds(
        const GameState& state,
        int num_worlds,
        uint64_t rng_seed) const;

private:
    const MoveGenerator& movegen_;
    BayesianConfig config_;
};

}  // namespace scrabble
