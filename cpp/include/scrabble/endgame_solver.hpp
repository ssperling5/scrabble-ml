#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "scrabble/game.hpp"
#include "scrabble/movegen.hpp"
#include "scrabble/types.hpp"

namespace scrabble {

// Reusable per-thread buffer workspace for zero-allocation embedded endgame solves
// inside Stage-2 pre-endgame playouts.
struct EmbeddedEndgameWorkspace {
    std::array<std::vector<Move>, 8> move_bufs;

    EmbeddedEndgameWorkspace() {
        for (auto& b : move_bufs) b.reserve(256);
    }
};

struct EndgameConfig {
    int max_depth{8};          // Iterative-deepening horizon (plies; 8 plies covers 4 turns each)
    int root_beam{24};         // Max ordered root candidates evaluated (all go-outs + Pass included)
    int internal_beam{14};     // Max ordered moves searched per internal node (all go-outs + Pass included)
    int max_nodes{6000};       // Node budget cap for tight p99 latency guarantees
    int top_exact_count{8};    // Number of top root candidates evaluated with full exact alpha-beta window
};

struct EndgameCandidate {
    Move move{};
    int exact_spread{0};       // Minimax final spread (my_score - opp_score) from mover's perspective
    float p_win{0.5f};         // 1.0 (forced win), 0.5 (draw), 0.0 (forced loss)
    bool is_go_out{false};
};

struct EndgameSolveSummary {
    std::vector<EndgameCandidate> candidates;
    int depth_completed{0};
    int nodes_visited{0};
    bool hit_node_budget{false};
};

// Perfect-information negamax alpha-beta solver for empty-bag Scrabble endgames (`bag.empty()`).
//
// Strictly information-set compliant: opponent's rack is reconstructed solely from
// `state.unseen_counts(state.current_player)` (identical to opponent's rack when bag is empty).
// Features:
//   - Iterative deepening (2, 4, ..., max_depth) so node-budget cutoffs always preserve
//     the last fully completed exact search depth.
//   - Instant O(1) go-out terminal detection (`m.tiles_placed == rack.total`) providing
//     tight lower bounds before recursing into non-terminal branches.
//   - Zero heap allocations inside recursion via per-depth preallocated move buffers.
//   - Handles zugzwang / pass-out endgames (2 consecutive empty-bag passes = terminal stalemate).
class EndgameSolver {
public:
    explicit EndgameSolver(const MoveGenerator& movegen, EndgameConfig config = {}) noexcept
        : movegen_(movegen), config_(config) {}

    [[nodiscard]] const EndgameConfig& config() const noexcept { return config_; }

    // Solves the empty-bag position and returns top root candidates sorted by exact minimax spread.
    // When `exact_all_top` is true (analysis / UI), top `top_exact_count` candidates (plus any
    // `forced_candidates`) receive exact full-window minimax spreads; when false (fast tournament
    // play), full alpha-beta pruning is used.
    [[nodiscard]] EndgameSolveSummary solve(
        const GameState& state,
        std::span<const Move> legal_moves,
        bool exact_all_top = true,
        std::span<const Move> forced_candidates = {}) const;

    // Convenience helper for direct play: returns the minimax-optimal move.
    [[nodiscard]] Move select_move(
        const GameState& state,
        std::span<const Move> legal_moves) const;

    // Fast zero-allocation exact spread solver for empty-bag positions reached inside
    // Stage-2 pre-endgame playouts (iterative deepening up to `max_depth`, capped at `max_nodes`).
    // Returns exact minimax spread from `my_rack`'s perspective (cur_score - opp_score).
    [[nodiscard]] int solve_embedded_spread(
        const Board& board,
        const Rack& my_rack,
        const Rack& opp_rack,
        int cur_spread,
        int consec_passes,
        EmbeddedEndgameWorkspace& ws,
        int max_depth = 4,
        int max_nodes = 220,
        int beam = 10) const;

private:
    const MoveGenerator& movegen_;
    EndgameConfig config_;
};

}  // namespace scrabble
