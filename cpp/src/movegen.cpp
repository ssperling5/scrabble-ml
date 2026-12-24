#include "scrabble/movegen.hpp"

#include <algorithm>
#include <string>
#include <utility>

namespace scrabble {

namespace {

// Self-contained per-row GADDAG search state (lives entirely on the stack).
struct RowGen {
    const Board& board;
    const Gaddag& gaddag;
    const std::array<uint32_t, kNumCells>& cross_checks;
    Direction emit_dir;
    std::vector<Move>& out_moves;

    int row{0};
    int anchor_col{0};
    int prev_anchor{-1};
    Rack rack{};
    std::array<Tile, kBoardSize> placed{};

    void emit_move(int min_col, int max_col, uint8_t tiles_placed) {
        if (tiles_placed == 0) return;

        Move m;
        m.row = static_cast<uint8_t>(row);
        m.col = static_cast<uint8_t>(min_col);
        m.dir = Direction::Across;
        m.word_len = static_cast<uint8_t>(max_col - min_col + 1);
        m.tiles_placed = tiles_placed;
        for (int c = min_col; c <= max_col; ++c) {
            m.tiles[static_cast<size_t>(c - min_col)] = placed[static_cast<size_t>(c)];
        }

        // Score on the current (possibly transposed) board while horizontal,
        // then un-transpose coordinates if generating Down moves.
        m.score = static_cast<int16_t>(board.score_move(m));
        if (emit_dir == Direction::Down) {
            std::swap(m.row, m.col);
            m.dir = Direction::Down;
        }
        out_moves.push_back(m);
    }

    // Walk RIGHT from `anchor_col + 1` after crossing the GADDAG separator '+'.
    void go_right(int col, uint32_t node, int min_col, uint8_t tiles_placed) {
        if (col >= kBoardSize) return;

        const Tile existing = board.at(row, col);
        const bool right_clear = (col + 1 >= kBoardSize) || is_empty(board.at(row, col + 1));

        if (!is_empty(existing)) {
            const int letter = tile_letter_idx(existing);
            placed[static_cast<size_t>(col)] = existing;
            if (right_clear && gaddag.is_terminal(node, letter)) {
                emit_move(min_col, col, tiles_placed);
            }
            const uint32_t next_node = gaddag.next(node, letter);
            if (next_node != Gaddag::kInvalidNode) {
                go_right(col + 1, next_node, min_col, tiles_placed);
            }
            return;
        }

        // Empty square: try each legal rack tile (and blank) passing vertical cross-check
        const uint32_t allowed = cross_checks[Board::index(row, col)];
        if (allowed == 0 || rack.empty()) return;

        for (int letter = 0; letter < kAlphabetSize; ++letter) {
            if ((allowed & (1u << letter)) == 0) continue;

            const bool can_term = right_clear && gaddag.is_terminal(node, letter);
            const uint32_t next_node = gaddag.next(node, letter);
            if (!can_term && next_node == Gaddag::kInvalidNode) continue;

            // Try normal letter tile from rack
            if (rack.counts[static_cast<size_t>(letter)] > 0) {
                rack.remove(letter);
                placed[static_cast<size_t>(col)] = make_tile(letter, false);
                if (can_term) emit_move(min_col, col, static_cast<uint8_t>(tiles_placed + 1));
                if (next_node != Gaddag::kInvalidNode) {
                    go_right(col + 1, next_node, min_col, static_cast<uint8_t>(tiles_placed + 1));
                }
                rack.add(letter);
            }

            // Try blank tile '?' from rack as this letter
            if (rack.counts[kBlankIndex] > 0) {
                rack.remove(kBlankIndex);
                placed[static_cast<size_t>(col)] = make_tile(letter, true);
                if (can_term) emit_move(min_col, col, static_cast<uint8_t>(tiles_placed + 1));
                if (next_node != Gaddag::kInvalidNode) {
                    go_right(col + 1, next_node, min_col, static_cast<uint8_t>(tiles_placed + 1));
                }
                rack.add(kBlankIndex);
            }
        }
    }

    // Walk LEFT starting at `anchor_col`, building the reversed prefix in GADDAG.
    void go_left(int col, uint32_t node, uint8_t tiles_placed) {
        if (col < 0) return;

        const Tile existing = board.at(row, col);
        const bool left_clear = (col == 0) || is_empty(board.at(row, col - 1));
        const bool right_of_anchor_clear =
            (anchor_col + 1 >= kBoardSize) || is_empty(board.at(row, anchor_col + 1));

        auto advance = [&](int letter, Tile tile, uint8_t new_placed) {
            placed[static_cast<size_t>(col)] = tile;

            // Only emit a pure-left word OR cross '+' into go_right when there is
            // no existing tile immediately to our left (otherwise we MUST keep going left).
            if (left_clear) {
                if (right_of_anchor_clear && gaddag.is_terminal(node, letter)) {
                    emit_move(col, anchor_col, new_placed);
                }
            }

            const uint32_t next_node = gaddag.next(node, letter);
            if (next_node == Gaddag::kInvalidNode) return;

            if (left_clear) {
                const uint32_t sep = gaddag.next(next_node, Gaddag::kSeparator);
                if (sep != Gaddag::kInvalidNode) {
                    go_right(anchor_col + 1, sep, col, new_placed);
                }
            }

            // Continue extending left (either absorbing existing tiles or placing before prev_anchor)
            if (col > 0) {
                go_left(col - 1, next_node, new_placed);
            }
        };

        if (!is_empty(existing)) {
            advance(tile_letter_idx(existing), existing, tiles_placed);
            return;
        }

        // Empty square: cannot place a new tile at or left of the previous anchor
        // (guarantees every legal word is generated ONCE, by its leftmost anchor!)
        if (col <= prev_anchor) return;

        const uint32_t allowed = cross_checks[Board::index(row, col)];
        if (allowed == 0 || rack.empty()) return;

        for (int letter = 0; letter < kAlphabetSize; ++letter) {
            if ((allowed & (1u << letter)) == 0) continue;

            // Prune early if this letter can neither terminate nor continue in the GADDAG
            const bool can_term = left_clear && right_of_anchor_clear && gaddag.is_terminal(node, letter);
            const uint32_t next_node = gaddag.next(node, letter);
            if (!can_term && next_node == Gaddag::kInvalidNode) continue;

            if (rack.counts[static_cast<size_t>(letter)] > 0) {
                rack.remove(letter);
                advance(letter, make_tile(letter, false), static_cast<uint8_t>(tiles_placed + 1));
                rack.add(letter);
            }

            if (rack.counts[kBlankIndex] > 0) {
                rack.remove(kBlankIndex);
                advance(letter, make_tile(letter, true), static_cast<uint8_t>(tiles_placed + 1));
                rack.add(kBlankIndex);
            }
        }
    }
};

}  // namespace

std::array<uint32_t, kNumCells> MoveGenerator::compute_cross_checks(const Board& board) const {
    std::array<uint32_t, kNumCells> masks{};
    masks.fill(kAllLettersMask);
    for (int r = 0; r < kBoardSize; r++)
    {
        for (int c = 0; c < kBoardSize; c++)
        {
            const Tile t = board.at(r,c);
            if (!is_empty(t))
            {
                continue;
            }
            const bool has_above = Board::in_bounds(r - 1, c) && !is_empty(board.at(r - 1, c));
            const bool has_below = Board::in_bounds(r + 1, c) && !is_empty(board.at(r + 1, c));
            if (!has_above && !has_below)
            {
                continue;
            }
            std::string prefix, suffix;
            int d;
            if (has_above)
            {
                d = r-1;
                do {
                    prefix.push_back(tile_to_char(board.at(d,c)));
                    d--;
                } while (Board::in_bounds(d, c) && !is_empty(board.at(d, c)));
                std::reverse(prefix.begin(), prefix.end());
            }
            if (has_below)
            {
                d = r+1;
                do {
                    suffix.push_back(tile_to_char(board.at(d,c)));
                    d++;
                } while (Board::in_bounds(d, c) && !is_empty(board.at(d, c)));
            }
            uint32_t mask = 0;
            std::string word = prefix + 'A' + suffix;
            const size_t hole = prefix.size();
            for (int letter = 0; letter < kAlphabetSize; ++letter) {
                word[hole] = static_cast<char>('A' + letter);
                if (gaddag_.contains(word)) {
                    mask |= (1u << letter);
                }
            }
            masks[Board::index(r, c)] = mask;
        }
    }
    (void)board;
    return masks;
}

void MoveGenerator::generate_horizontal_with_checks(
    const Board& board,
    const std::array<uint32_t, kNumCells>& cross_checks,
    const Rack& rack,
    Direction emit_dir,
    std::vector<Move>& out_moves) const {
    RowGen gen{board, gaddag_, cross_checks, emit_dir, out_moves};
    gen.rack = rack;

    if (board.is_empty_board()) {
        gen.row = kCenterPos;
        gen.anchor_col = kCenterPos;
        gen.prev_anchor = -1;
        gen.go_left(kCenterPos, gaddag_.root(), 0);
        return;
    }

    for (int r = 0; r < kBoardSize; ++r) {
        gen.row = r;
        gen.prev_anchor = -1;

        for (int c = 0; c < kBoardSize; ++c) {
            if (!is_empty(board.at(r, c))) continue;

            const bool is_anchor =
                (Board::in_bounds(r - 1, c) && !is_empty(board.at(r - 1, c))) ||
                (Board::in_bounds(r + 1, c) && !is_empty(board.at(r + 1, c))) ||
                (Board::in_bounds(r, c - 1) && !is_empty(board.at(r, c - 1))) ||
                (Board::in_bounds(r, c + 1) && !is_empty(board.at(r, c + 1)));

            if (!is_anchor) continue;

            gen.anchor_col = c;
            gen.go_left(c, gaddag_.root(), 0);
            gen.prev_anchor = c;
        }
    }
}

void MoveGenerator::generate_horizontal(
    const Board& board,
    const Rack& rack,
    Direction emit_dir,
    std::vector<Move>& out_moves) const {
    const auto cross_checks = compute_cross_checks(board);
    generate_horizontal_with_checks(board, cross_checks, rack, emit_dir, out_moves);
}

PreparedBoard MoveGenerator::prepare_board(const Board& board) const {
    PreparedBoard prep;
    prep.board = board;
    prep.across_checks = compute_cross_checks(prep.board);
    if (!prep.board.is_empty_board()) {
        prep.board_t = prep.board.transposed();
        prep.down_checks = compute_cross_checks(prep.board_t);
    }
    return prep;
}

void MoveGenerator::generate_moves_prepared(
    const PreparedBoard& prepared,
    const Rack& rack,
    std::vector<Move>& out_moves) const {
    out_moves.clear();
    generate_horizontal_with_checks(
        prepared.board, prepared.across_checks, rack, Direction::Across, out_moves);
    if (!prepared.board.is_empty_board()) {
        generate_horizontal_with_checks(
            prepared.board_t, prepared.down_checks, rack, Direction::Down, out_moves);
    }
}

void MoveGenerator::generate_moves(
    const Board& board,
    const Rack& rack,
    std::vector<Move>& out_moves) const {
    out_moves.clear();
    generate_horizontal(board, rack, Direction::Across, out_moves);

    if (!board.is_empty_board()) {
        const Board t = board.transposed();
        generate_horizontal(t, rack, Direction::Down, out_moves);
    }
}

void MoveGenerator::generate_exchanges(const Rack& rack, std::vector<Move>& out_moves) {
    if (rack.empty()) return;

    // Collect distinct tile types present on rack (at most 7)
    struct Entry {
        uint8_t idx;
        uint8_t cnt;
    };
    std::array<Entry, kRackCapacity> present{};
    size_t n_types = 0;
    for (uint8_t idx = 0; idx <= kBlankIndex; ++idx) {
        const uint8_t c = rack.counts[idx];
        if (c > 0 && n_types < present.size()) {
            present[n_types++] = {idx, c};
        }
    }

    std::array<uint8_t, kRackCapacity> chosen{};
    auto dfs = [&](auto&& self, size_t pos, size_t len) -> void {
        if (pos == n_types) {
            if (len > 0) {
                Move m;
                m.is_exchange = true;
                m.word_len = static_cast<uint8_t>(len);
                m.tiles_placed = static_cast<uint8_t>(len);
                for (size_t i = 0; i < len; ++i) m.tiles[i] = chosen[i];
                out_moves.push_back(m);
            }
            return;
        }
        // Choose 0..cnt copies of present[pos].idx
        self(self, pos + 1, len);
        for (uint8_t take = 1; take <= present[pos].cnt; ++take) {
            chosen[len + take - 1] = present[pos].idx;
            self(self, pos + 1, len + take);
        }
    };
    dfs(dfs, 0, 0);
}

void MoveGenerator::generate_all_moves(
    const Board& board,
    const Rack& rack,
    int bag_remaining,
    std::vector<Move>& out_moves) const {
    generate_moves(board, rack, out_moves);
    if (bag_remaining >= kRackCapacity) {
        generate_exchanges(rack, out_moves);
    }
}

Move MoveGenerator::best_greedy_move(const Board& board, const Rack& rack) const {
    std::vector<Move> moves;
    moves.reserve(512);
    generate_moves(board, rack, moves);
    if (moves.empty()) return Move::pass();

    return *std::max_element(
        moves.begin(), moves.end(),
        [](const Move& a, const Move& b) { return a.score < b.score; });
}

}  // namespace scrabble
