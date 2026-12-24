#pragma once

#include <array>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include "scrabble/board.hpp"
#include "scrabble/types.hpp"

namespace scrabble {

// Standard 100-tile Scrabble bag with deterministic PRNG shuffling.
class TileBag {
public:
    explicit TileBag(uint64_t seed = 42);

    // Construct a TileBag containing the exact specified tile multiset (used for GCG import!).
    [[nodiscard]] static TileBag from_counts(
        const std::array<uint8_t, kAlphabetSize + 1>& counts,
        uint64_t seed = 42) noexcept;

    // Draw up to `count` tiles from the bag onto `rack`. Returns number drawn.
    int draw_into(Rack& rack, int count) noexcept;

    // Refill `rack` back to 7 tiles (or until bag is empty).
    int refill(Rack& rack) noexcept;

    // Official Scrabble tile exchange (requires `remaining() >= 7`):
    // removes exchanged tiles from `rack`, draws fresh replacement tiles FIRST,
    // then returns discarded tiles to the bag and reshuffles deterministically.
    int exchange(Rack& rack, const Move& move) noexcept;

    // Move specific requested tile indices (0..26) from anywhere in the remaining bag
    // to the front of the draw queue in order (strictly preserves tile conservation!).
    // Returns true iff every requested tile was available in the remaining bag.
    bool stack_next_draws(std::span<const uint8_t> desired) noexcept;

    [[nodiscard]] int remaining() const noexcept { return static_cast<int>(tiles_.size()) - cursor_; }
    [[nodiscard]] bool empty() const noexcept { return cursor_ >= static_cast<int>(tiles_.size()); }
    [[nodiscard]] bool can_exchange() const noexcept { return remaining() >= kRackCapacity; }

    // Count remaining tiles in the bag by index (0..25 = A..Z, 26 = blank).
    [[nodiscard]] std::array<uint8_t, kAlphabetSize + 1> remaining_counts() const noexcept;

private:
    std::array<uint8_t, 100> tiles_{};
    int cursor_{0};
    std::mt19937_64 rng_{42};
};

// Strictly observable public record of a player's most recent move.
// Used for Bayesian opponent rack inference without ever peeking at hidden tiles.
struct ObservableMoveRecord {
    bool valid{false};
    Board board_before{};
    Move move{};
    int bag_before{0};
    int tiles_drawn{0};
    int score_diff_before{0};
};

// Complete 2-player Scrabble match state.
struct GameState {
    Board board{};
    std::array<Rack, 2> racks{};
    std::array<int, 2> scores{0, 0};
    TileBag bag;
    std::array<ObservableMoveRecord, 2> last_move_by{};
    int current_player{0};
    int consecutive_passes{0};
    int turn{0};
    bool game_over{false};

    explicit GameState(uint64_t seed = 42);

    // Compute the rack left behind if `player` plays `move` on the current board.
    [[nodiscard]] Rack leave_after_move(int player, const Move& move) const noexcept;

    // Apply `move` for `current_player`, update score, refill rack, check endgame,
    // and switch turns. Returns points scored on this turn.
    int step(const Move& move) noexcept;

    // Compute exact counts of tiles unseen by `player` (bag + opponent's rack).
    // This is the exact observable imperfect-information state available to an AI!
    [[nodiscard]] std::array<uint8_t, kAlphabetSize + 1> unseen_counts(int player) const noexcept;

private:
    void finalize_endgame(int emptied_player) noexcept;
};

[[nodiscard]] int rack_point_sum(const Rack& rack) noexcept;

}  // namespace scrabble
