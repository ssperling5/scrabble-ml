#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "scrabble/types.hpp"

namespace scrabble {

class Board {
public:
    Board() = default;

    [[nodiscard]] static constexpr bool in_bounds(int r, int c) noexcept {
        return r >= 0 && r < kBoardSize && c >= 0 && c < kBoardSize;
    }

    [[nodiscard]] static constexpr size_t index(int r, int c) noexcept {
        return static_cast<size_t>(r * kBoardSize + c);
    }

    [[nodiscard]] Tile at(int r, int c) const noexcept { return cells_[index(r, c)]; }
    void set(int r, int c, Tile t) noexcept {
        const bool was_empty = is_empty(cells_[index(r, c)]);
        const bool now_empty = is_empty(t);
        cells_[index(r, c)] = t;
        if (was_empty && !now_empty) ++tiles_played_;
        else if (!was_empty && now_empty) --tiles_played_;
    }

    [[nodiscard]] bool is_empty_board() const noexcept { return tiles_played_ == 0; }
    [[nodiscard]] uint16_t tiles_played() const noexcept { return tiles_played_; }
    [[nodiscard]] const std::array<Tile, kNumCells>& cells() const noexcept { return cells_; }

    // Return a transposed copy (swaps rows and cols) so Down move generation
    // can reuse the exact same horizontal GADDAG traversal logic.
    [[nodiscard]] Board transposed() const noexcept;

    // Score a legal move against the current board WITHOUT mutating the board.
    // Includes letter/word multipliers on newly placed squares, all perpendicular
    // cross-words formed, and the +50 bingo bonus when 7 tiles are placed.
    [[nodiscard]] int score_move(const Move& move) const noexcept;

    // Apply a move to the board and return its score.
    int apply_move(const Move& move) noexcept;

    // Human-readable 15x15 board rendering for debugging and CLI play.
    [[nodiscard]] std::string to_string() const;

private:
    std::array<Tile, kNumCells> cells_{};
    uint16_t tiles_played_{0};
};

}  // namespace scrabble
