#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "scrabble/bayesian_inference.hpp"
#include "scrabble/endgame_solver.hpp"
#include "scrabble/evaluator.hpp"
#include "scrabble/movegen.hpp"
#include "scrabble/onnx_evaluator.hpp"

namespace scrabble {

struct SearchConfig {
    std::string name{"Search_v3"};
    int top_m{12};                 // Prune to top-M candidate moves via 1-ply neural evaluator
    int num_samples{16};           // K determinized opponent racks (automatically 1 when bag is empty!)
    int plies{2};                  // 2 = horizon-debiased mover->opp, 3 = full mover->opp->mover rollout
    int search_threads{1};         // Worker threads inside a single turn (>1 for live play, 1 for parallel tournaments)
    float opp_reply_weight{0.65f}; // Horizon-debiasing weight on opponent reply score in 2-ply mode
    float opp_leave_weight{0.0f};  // Optional opponent leave-delta weight in 2-ply mode
    float tempo_offset{32.0f};     // Expected opponent baseline turn score (scaled by opp_reply_weight in 2-ply)
    uint64_t rng_seed{1337ULL};    // Deterministic base seed for opponent rack determinization

    // Phase 7 / 7.5 / 10.5: Multi-Stage Successive Halving Pre-Endgame Engine (1 <= bag <= pre_endgame_bag)
    //                       & Exact Bag-0 Alpha-Beta Endgame Solver
    bool use_endgame_solver{true};          // When bag == 0, run exact negamax alpha-beta solver
    bool use_pre_endgame{true};             // When 1 <= bag <= pre_endgame_bag, run full-game CRN playouts
    int pre_endgame_bag{7};                 // Bag threshold to activate pre-endgame engine
    bool pre_endgame_screen_all{false};     // Interactive 3-stage mode: Stage 0 screens ALL legal moves (zero static blind spots)
    int pre_endgame_stage0_max_m{512};      // Max candidates in Stage 0 when screen_all=true
    int pre_endgame_stage0_samples{10};     // Stage-0 fast CRN worlds across all legal moves
    int pre_endgame_wide_m{16};             // Stage-1 pool (in 3-stage mode: Stage-0 -> Stage-1 survivors, e.g. 36)
    int pre_endgame_stage1_samples{20};     // Stage-1 fast CRN playout worlds (interactive server uses 32)
    int pre_endgame_final_m{16};            // Stage-2 finalists (equals wide_m in fast tournament mode = zero lossy funnel)
    int pre_endgame_stage2_samples{24};     // Stage-2 high-precision CRN worlds (interactive server uses 128+)
    bool pre_endgame_embedded_ab{true};     // Call fast depth-4 alpha-beta solver inside Stage-2 once bag == 0
    int pre_endgame_ab_nodes{36};           // Node cap per embedded empty-bag solve inside Stage-2
    EndgameConfig endgame{};                // Exact alpha-beta solver configuration when bag == 0

    // Phase 8: Bayesian Opponent Rack Inference (SIR over opponent's previous observable move)
    bool use_bayesian_inference{true};      // Weight determinized worlds by likelihood of opp's last move
    BayesianConfig bayesian{};              // Temperature, floor, particle pool config
};

// A concrete example opponent play on a threatened lane (or exact reply when bag == 0).
struct ThreatMoveExample {
    Move move{};
    float hit_prob{0.0f};   // Fraction of sampled worlds choosing this exact placement/word
    bool is_bingo{false};
};

// Aggregated opponent threat lane grouped by (Direction, row/col index).
struct ThreatLane {
    Direction dir{Direction::Across};
    int line{0};            // Row index (Across) or Col index (Down), 0..14
    float hit_prob{0.0f};   // Fraction of sampled worlds where opp's best reply lands on this lane
    float avg_score{0.0f};  // Mean score of replies landing on this lane
    int max_score{0};       // Highest reply score seen on this lane
    bool hits_tw{false};    // Any reply on this lane covers an open Triple-Word square
    bool has_bingo{false};  // Any reply on this lane uses all 7 tiles
    std::vector<ThreatMoveExample> examples;  // Top 3 highest-scoring distinct examples on this lane
};

// Direct threats on the current board (what the opponent threatens right now if unblocked).
struct DirectThreatReport {
    int worlds{0};
    bool exact{false};            // True when bag == 0 (opponent rack is 100% deterministic)
    bool bayesian_active{false};  // True when worlds came from Bayesian SIR posterior
    float avg_opp_score{0.0f};
    float bingo_prob{0.0f};
    float high_score_prob{0.0f};  // Fraction of worlds with >= 35 pt opponent reply
    std::vector<ThreatLane> lanes;
};

// Detailed per-candidate breakdown from 2/3-ply determinized search (great for analysis & Web UI!).
struct CandidateSearchResult {
    Move move{};
    float p_win_1ply{0.5f};          // 1-ply ValueMLP P(win) before lookahead
    float p_win_2ply{0.5f};          // Expected 2/3-ply P(win) averaged over K determinized opponent racks
    float avg_opp_score{0.0f};       // Mean opponent counter-play score across K sampled racks
    float avg_spread_2ply{0.0f};     // Mean expected final spread (pts)
    float opp_bingo_prob{0.0f};      // Fraction of K worlds where opp replies with a 7-tile bingo
    float opp_high_score_prob{0.0f}; // Fraction of K worlds where opp replies with >= 35 pts
    int threat_worlds{0};            // Number of worlds summarized in `opp_threats`
    std::vector<ThreatLane> opp_threats;  // Top counterplay threat lanes after playing `move`
};

// Bot v3 (Imperfect-Information 2-Ply Determinized Search):
//   1. Scores all legal moves in ONE batched 1-ply ONNX forward pass and prunes to top-M.
//   2. Samples K shared opponent racks from strictly observable `unseen_counts`
//      (Common Random Numbers variance reduction; exact K=1 minimax when bag is empty).
//   3. Precomputes `PreparedBoard` once per candidate and simulates opponent's best counter-play
//      (via StaticLeave + exact endgame go-out detection) across all K worlds in parallel.
//   4. Evaluates all non-terminal 2-ply leaves in ONE batched ONNX forward pass and picks
//      the candidate with maximum expected P(win) = mean_k[sigmoid(win_logit)].
class SearchEvaluator final : public MoveEvaluator {
public:
    SearchEvaluator(
        const MoveGenerator& movegen,
        const OnnxValueEvaluator& leaf_eval,
        SearchConfig config = {});

    [[nodiscard]] std::string_view name() const noexcept override { return config_.name; }
    [[nodiscard]] const SearchConfig& config() const noexcept { return config_; }

    // Single-move fallback delegates to the 1-ply leaf evaluator.
    [[nodiscard]] float evaluate(
        const GameState& state,
        const Move& move,
        const Rack& leave) const override;

    // Evaluates top-M moves via 2-ply determinized search (non-top-M receive 1-ply scores - 1000).
    void evaluate_moves(
        const GameState& state,
        std::span<const Move> moves,
        std::vector<float>& scores_out) const override;

    [[nodiscard]] Move select_move(
        const GameState& state,
        std::span<const Move> moves) const override;

    // Returns top-M candidates sorted descending by expected P(win).
    // Any moves in `forced_candidates` (e.g. actual GCG played move or user-pinned move)
    // are guaranteed to be evaluated on the exact same CRN worlds alongside the top-M!
    [[nodiscard]] std::vector<CandidateSearchResult> analyze_moves(
        const GameState& state,
        std::span<const Move> moves,
        std::span<const Move> forced_candidates = {}) const;

    // Evaluates direct opponent threats on `state.board` (before the current player moves),
    // using `sampled_worlds` from BayesianRackSampler (or uniform unseen draws if empty;
    // exact opponent rack when bag == 0).
    [[nodiscard]] DirectThreatReport analyze_direct_threats(
        const GameState& state,
        std::span<const SampledWorld> sampled_worlds = {},
        bool bayesian_active = false) const;

private:
    const MoveGenerator& movegen_;
    const OnnxValueEvaluator& leaf_eval_;
    SearchConfig config_;
};

}  // namespace scrabble
