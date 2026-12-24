#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "scrabble/board.hpp"
#include "scrabble/gaddag.hpp"
#include "scrabble/types.hpp"

namespace scrabble {

inline constexpr uint32_t kAllLettersMask = (1u << kAlphabetSize) - 1u;

// Precomputed board geometry + perpendicular cross-check masks for a fixed board state.
// Reusing a PreparedBoard across K Monte Carlo opponent racks eliminates (K-1)/K of all
// board transpositions and cross-check computations during 2-ply search!
struct PreparedBoard {
    Board board{};
    Board board_t{};
    std::array<uint32_t, kNumCells> across_checks{};
    std::array<uint32_t, kNumCells> down_checks{};
};

// Fast GADDAG-based Scrabble move generator.
//
// Algorithm overview:
//   1. Compute 26-bit perpendicular cross-check masks for every empty square.
//      (A bit `1 << c` is set iff placing letter `c` forms a valid vertical cross-word.)
//   2. Find all "anchor" squares (empty squares adjacent to an existing tile,
//      or the center star (7, 7) on an empty board).
//   3. For each anchor, walk the GADDAG left-then-right (crossing '+') using rack tiles
//      and existing board tiles, filtering empty squares by their cross-check mask.
//   4. Run the exact same pass on `board.transposed()` to generate all Down moves!
class MoveGenerator {
public:
    explicit MoveGenerator(const Gaddag& gaddag) noexcept : gaddag_(gaddag) {}

    // For each empty cell (r, c), compute the 26-bit mask of letters that form a
    // valid perpendicular (vertical) word when scanning Across.
    [[nodiscard]] std::array<uint32_t, kNumCells> compute_cross_checks(const Board& board) const;

    // Precompute transposed board and both Across/Down cross-checks once for a board state.
    [[nodiscard]] PreparedBoard prepare_board(const Board& board) const;

    // Generate all legal moves for `rack` against a precomputed `PreparedBoard`.
    void generate_moves_prepared(
        const PreparedBoard& prepared,
        const Rack& rack,
        std::vector<Move>& out_moves) const;

    // Generate all legal word-placement moves (Across and Down) into `out_moves` (clears first).
    // Caller owns `out_moves` so repeated calls reuse memory with zero heap allocations.
    void generate_moves(const Board& board, const Rack& rack, std::vector<Move>& out_moves) const;

    // Append all unique non-empty tile exchange subsets (1..7 tiles) for `rack` into `out_moves`.
    // Official Scrabble rules allow exchanges only when `bag_remaining >= 7`.
    static void generate_exchanges(const Rack& rack, std::vector<Move>& out_moves);

    // Generate all legal word placements plus tile exchanges (when `bag_remaining >= 7`).
    void generate_all_moves(
        const Board& board,
        const Rack& rack,
        int bag_remaining,
        std::vector<Move>& out_moves) const;

    // Convenience helper for Baseline Bot v0 (Greedy): returns highest-scoring legal move (or Pass).
    [[nodiscard]] Move best_greedy_move(const Board& board, const Rack& rack) const;

private:
    void generate_horizontal_with_checks(
        const Board& board,
        const std::array<uint32_t, kNumCells>& cross_checks,
        const Rack& rack,
        Direction emit_dir,
        std::vector<Move>& out_moves) const;

    void generate_horizontal(
        const Board& board,
        const Rack& rack,
        Direction emit_dir,
        std::vector<Move>& out_moves) const;

    const Gaddag& gaddag_;
};

}  // namespace scrabble
