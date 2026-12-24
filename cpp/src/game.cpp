#include "scrabble/game.hpp"

#include <algorithm>

namespace scrabble {

TileBag::TileBag(uint64_t seed) : rng_(seed) {
    int pos = 0;
    for (int idx = 0; idx <= kBlankIndex; ++idx) {
        const uint8_t count = kInitialTileCounts[static_cast<size_t>(idx)];
        for (uint8_t k = 0; k < count; ++k) {
            tiles_[static_cast<size_t>(pos++)] = static_cast<uint8_t>(idx);
        }
    }
    std::shuffle(tiles_.begin(), tiles_.end(), rng_);
}

TileBag TileBag::from_counts(
    const std::array<uint8_t, kAlphabetSize + 1>& counts,
    uint64_t seed) noexcept {
    TileBag bag(seed);
    int total = 0;
    for (uint8_t c : counts) total += static_cast<int>(c);
    total = std::clamp(total, 0, static_cast<int>(bag.tiles_.size()));
    bag.cursor_ = static_cast<int>(bag.tiles_.size()) - total;

    int pos = bag.cursor_;
    for (int idx = 0; idx <= kBlankIndex && pos < static_cast<int>(bag.tiles_.size()); ++idx) {
        for (uint8_t k = 0; k < counts[static_cast<size_t>(idx)] && pos < static_cast<int>(bag.tiles_.size()); ++k) {
            bag.tiles_[static_cast<size_t>(pos++)] = static_cast<uint8_t>(idx);
        }
    }
    std::shuffle(bag.tiles_.begin() + bag.cursor_, bag.tiles_.end(), bag.rng_);
    return bag;
}

int TileBag::draw_into(Rack& rack, int count) noexcept {
    int drawn = 0;
    while (drawn < count && cursor_ < static_cast<int>(tiles_.size())) {
        rack.add(tiles_[static_cast<size_t>(cursor_++)]);
        ++drawn;
    }
    return drawn;
}

int TileBag::refill(Rack& rack) noexcept {
    const int need = kRackCapacity - static_cast<int>(rack.total);
    return (need > 0) ? draw_into(rack, need) : 0;
}

int TileBag::exchange(Rack& rack, const Move& move) noexcept {
    if (!can_exchange() || !move.is_exchange || move.word_len == 0) return 0;

    std::array<uint8_t, kRackCapacity> discarded{};
    int count = 0;
    for (uint8_t i = 0; i < move.word_len && count < kRackCapacity; ++i) {
        const uint8_t tidx = move.tiles[i];
        if (tidx <= kBlankIndex && rack.remove(tidx)) {
            discarded[static_cast<size_t>(count++)] = tidx;
        }
    }
    if (count == 0) return 0;

    // Official Scrabble rule: draw replacement tiles BEFORE returning discarded tiles to bag!
    const int drawn = draw_into(rack, count);
    cursor_ -= drawn;
    for (int i = 0; i < drawn; ++i) {
        tiles_[static_cast<size_t>(cursor_ + i)] = discarded[static_cast<size_t>(i)];
    }
    std::shuffle(tiles_.begin() + cursor_, tiles_.end(), rng_);
    return drawn;
}

bool TileBag::stack_next_draws(std::span<const uint8_t> desired) noexcept {
    const int avail = remaining();
    if (static_cast<int>(desired.size()) > avail) return false;

    // Verify all requested tiles exist in remaining bag before mutating
    auto counts = remaining_counts();
    for (uint8_t tidx : desired) {
        if (tidx > kBlankIndex || counts[tidx] == 0) return false;
        --counts[tidx];
    }

    for (size_t i = 0; i < desired.size(); ++i) {
        const int target_pos = cursor_ + static_cast<int>(i);
        const uint8_t want = desired[i];
        for (int j = target_pos; j < static_cast<int>(tiles_.size()); ++j) {
            if (tiles_[static_cast<size_t>(j)] == want) {
                std::swap(tiles_[static_cast<size_t>(target_pos)], tiles_[static_cast<size_t>(j)]);
                break;
            }
        }
    }
    return true;
}

std::array<uint8_t, kAlphabetSize + 1> TileBag::remaining_counts() const noexcept {
    std::array<uint8_t, kAlphabetSize + 1> counts{};
    for (int i = cursor_; i < static_cast<int>(tiles_.size()); ++i) {
        ++counts[tiles_[static_cast<size_t>(i)]];
    }
    return counts;
}

int rack_point_sum(const Rack& rack) noexcept {
    int sum = 0;
    for (int i = 0; i < kAlphabetSize; ++i) {
        sum += static_cast<int>(rack.counts[static_cast<size_t>(i)]) * kLetterPoints[static_cast<size_t>(i)];
    }
    return sum;  // Blanks count as 0 points
}

GameState::GameState(uint64_t seed) : bag(seed) {
    bag.refill(racks[0]);
    bag.refill(racks[1]);
}

Rack GameState::leave_after_move(int player, const Move& move) const noexcept {
    Rack leave = racks[static_cast<size_t>(player)];
    if (move.is_pass || move.word_len == 0) return leave;

    if (move.is_exchange) {
        for (uint8_t i = 0; i < move.word_len; ++i) {
            if (move.tiles[i] <= kBlankIndex) {
                leave.remove(move.tiles[i]);
            }
        }
        return leave;
    }

    const int dr = (move.dir == Direction::Down) ? 1 : 0;
    const int dc = (move.dir == Direction::Across) ? 1 : 0;
    for (uint8_t i = 0; i < move.word_len; ++i) {
        const int r = static_cast<int>(move.row) + i * dr;
        const int c = static_cast<int>(move.col) + i * dc;
        if (is_empty(board.at(r, c))) {
            const Tile placed = move.tiles[i];
            if (is_blank_tile(placed)) {
                leave.remove(kBlankIndex);
            } else {
                leave.remove(tile_letter_idx(placed));
            }
        }
    }
    return leave;
}

int GameState::step(const Move& move) noexcept {
    if (game_over) return 0;

    const int mover = current_player;
    const Board board_before = board;
    const int bag_before = bag.remaining();
    const int score_diff_before = scores[static_cast<size_t>(mover)] - scores[static_cast<size_t>(1 - mover)];

    int pts = 0;
    int drawn = 0;
    if (move.is_exchange && bag.can_exchange() && move.word_len > 0) {
        // Official tournament rule: tile exchanges count as scoreless turns (6 consecutive ends game)
        ++consecutive_passes;
        drawn = static_cast<int>(move.word_len);
        bag.exchange(racks[static_cast<size_t>(mover)], move);
    } else if (move.is_pass || move.is_exchange || move.word_len == 0) {
        ++consecutive_passes;
    } else {
        consecutive_passes = 0;
        const Rack lv = leave_after_move(mover, move);
        racks[static_cast<size_t>(mover)] = lv;
        pts = board.apply_move(move);
        scores[static_cast<size_t>(mover)] += pts;
        bag.refill(racks[static_cast<size_t>(mover)]);
        drawn = static_cast<int>(racks[static_cast<size_t>(mover)].total) - static_cast<int>(lv.total);
    }

    last_move_by[static_cast<size_t>(mover)] = {
        true,
        board_before,
        move,
        bag_before,
        drawn,
        score_diff_before,
    };

    ++turn;

    // Official Scrabble endgame checks:
    //   1. Current player went out (empty rack & empty bag)
    //   2. Six consecutive scoreless turns (3 passes each)
    if (racks[static_cast<size_t>(current_player)].empty() && bag.empty()) {
        finalize_endgame(current_player);
    } else if (consecutive_passes >= 6) {
        finalize_endgame(-1);
    } else {
        current_player = 1 - current_player;
    }
    return pts;
}

void GameState::finalize_endgame(int emptied_player) noexcept {
    game_over = true;
    if (emptied_player >= 0) {
        const int opp = 1 - emptied_player;
        const int opp_pts = rack_point_sum(racks[static_cast<size_t>(opp)]);
        // Standard tournament rule: player who went out gains 2x opponent's unplayed rack
        scores[static_cast<size_t>(emptied_player)] += 2 * opp_pts;
    } else {
        // Both players passed out: each loses the face value of their own unplayed tiles
        scores[0] -= rack_point_sum(racks[0]);
        scores[1] -= rack_point_sum(racks[1]);
    }
}

std::array<uint8_t, kAlphabetSize + 1> GameState::unseen_counts(int player) const noexcept {
    auto counts = bag.remaining_counts();
    const Rack& opp_rack = racks[static_cast<size_t>(1 - player)];
    for (int i = 0; i <= kBlankIndex; ++i) {
        counts[static_cast<size_t>(i)] = static_cast<uint8_t>(
            counts[static_cast<size_t>(i)] + opp_rack.counts[static_cast<size_t>(i)]);
    }
    return counts;
}

}  // namespace scrabble
