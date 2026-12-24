#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "scrabble/board.hpp"
#include "scrabble/game.hpp"
#include "scrabble/types.hpp"

namespace scrabble {

struct GcgTurnRecord {
    int turn{0};
    int player{0};
    Rack rack_before{};
    Move move{};
    int points{0};
    int cum_score{0};
    Board board_before{};
};

struct GcgGame {
    std::array<std::string, 2> player_nicks{"P0", "P1"};
    std::array<std::string, 2> player_names{"Player 0", "Player 1"};
    std::vector<GcgTurnRecord> turns;
    std::vector<GameState> states;  // states.size() == turns.size() + 1 (exact snapshot per ply!)
};

// Format a coordinate in standard GCG notation:
//   Across: row-first (1-indexed), e.g. (7, 3, Across) -> "8D"
//   Down:   col-first (A..O),      e.g. (6, 3, Down)   -> "D7"
[[nodiscard]] std::string format_gcg_coord(int row, int col, Direction dir);

// Format a word in standard GCG notation, wrapping existing board tiles in parentheses,
// e.g. playing HOAGIE across an existing 'A' at col 4 -> "HO(A)GIE".
[[nodiscard]] std::string format_gcg_word(const Board& board_before, const Move& move);

// Parse a standard .gcg text (Quackle / Woogles.io / Cross-Tables format) into a full
// sequence of reconstructed GameStates (with exact boards, racks, scores, and TileBags).
// Throws std::invalid_argument on malformed input.
[[nodiscard]] GcgGame parse_gcg(std::string_view gcg_text, uint64_t bag_seed = 42);

// Export a played game (player names, pre-move boards & racks, moves, scores) to standard .gcg text.
[[nodiscard]] std::string export_gcg(
    const std::array<std::string, 2>& player_nicks,
    const std::array<std::string, 2>& player_names,
    const std::vector<GcgTurnRecord>& turns,
    const GameState& final_state);

}  // namespace scrabble
