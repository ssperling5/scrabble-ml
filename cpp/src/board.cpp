#include "scrabble/board.hpp"

#include <sstream>

namespace scrabble {

Board Board::transposed() const noexcept {
    Board out;
    out.tiles_played_ = tiles_played_;
    for (int r = 0; r < kBoardSize; ++r) {
        for (int c = 0; c < kBoardSize; ++c) {
            out.cells_[index(c, r)] = cells_[index(r, c)];
        }
    }
    return out;
}

int Board::score_move(const Move& move) const noexcept {
    if (move.is_pass || move.word_len == 0) return 0;

    const int dr = (move.dir == Direction::Down) ? 1 : 0;
    const int dc = (move.dir == Direction::Across) ? 1 : 0;
    // Perpendicular step for cross-word scoring
    const int pdr = dc;
    const int pdc = dr;

    int main_word_score = 0;
    int main_word_mult = 1;
    int cross_words_total = 0;
    int newly_placed = 0;

    for (uint8_t i = 0; i < move.word_len; ++i) {
        const int r = static_cast<int>(move.row) + i * dr;
        const int c = static_cast<int>(move.col) + i * dc;
        const Tile existing = at(r, c);
        const Tile played = move.tiles[i];

        if (!is_empty(existing)) {
            // Existing board tile: face points only, no bonus multipliers
            main_word_score += tile_points(existing);
            continue;
        }

        ++newly_placed;
        const int base_pts = tile_points(played);
        int letter_mult = 1;
        int word_mult = 1;

        switch (kBonusGrid[static_cast<size_t>(r)][static_cast<size_t>(c)]) {
            case Bonus::DL: letter_mult = 2; break;
            case Bonus::TL: letter_mult = 3; break;
            case Bonus::DW: word_mult = 2; break;
            case Bonus::TW: word_mult = 3; break;
            case Bonus::None: break;
        }

        const int placed_tile_pts = base_pts * letter_mult;
        main_word_score += placed_tile_pts;
        main_word_mult *= word_mult;

        // Check if this newly placed tile forms a perpendicular cross-word
        const bool has_before = in_bounds(r - pdr, c - pdc) && !is_empty(at(r - pdr, c - pdc));
        const bool has_after = in_bounds(r + pdr, c + pdc) && !is_empty(at(r + pdr, c + pdc));
        if (has_before || has_after) {
            int cross_score = placed_tile_pts;
            for (int cr = r - pdr, cc = c - pdc;
                 in_bounds(cr, cc) && !is_empty(at(cr, cc));
                 cr -= pdr, cc -= pdc) {
                cross_score += tile_points(at(cr, cc));
            }
            for (int cr = r + pdr, cc = c + pdc;
                 in_bounds(cr, cc) && !is_empty(at(cr, cc));
                 cr += pdr, cc += pdc) {
                cross_score += tile_points(at(cr, cc));
            }
            cross_words_total += cross_score * word_mult;
        }
    }

    int total = main_word_score * main_word_mult + cross_words_total;
    if (newly_placed == kRackCapacity) {
        total += kBingoBonus;
    }
    return total;
}

int Board::apply_move(const Move& move) noexcept {
    if (move.is_pass || move.word_len == 0) return 0;

    const int pts = score_move(move);
    const int dr = (move.dir == Direction::Down) ? 1 : 0;
    const int dc = (move.dir == Direction::Across) ? 1 : 0;

    for (uint8_t i = 0; i < move.word_len; ++i) {
        const int r = static_cast<int>(move.row) + i * dr;
        const int c = static_cast<int>(move.col) + i * dc;
        if (is_empty(at(r, c))) {
            set(r, c, move.tiles[i]);
        }
    }
    return pts;
}

std::string Board::to_string() const {
    std::ostringstream oss;
    oss << "    ";
    for (int c = 0; c < kBoardSize; ++c) {
        oss << static_cast<char>('A' + c) << ' ';
    }
    oss << '\n';

    for (int r = 0; r < kBoardSize; ++r) {
        if (r + 1 < 10) oss << ' ';
        oss << (r + 1) << "  ";
        for (int c = 0; c < kBoardSize; ++c) {
            const Tile t = at(r, c);
            if (!is_empty(t)) {
                oss << tile_to_char(t) << ' ';
            } else {
                switch (kBonusGrid[static_cast<size_t>(r)][static_cast<size_t>(c)]) {
                    case Bonus::TW: oss << "3 "; break;
                    case Bonus::DW: oss << (r == kCenterPos && c == kCenterPos ? "* " : "2 "); break;
                    case Bonus::TL: oss << "^ "; break;
                    case Bonus::DL: oss << "+ "; break;
                    case Bonus::None: oss << ". "; break;
                }
            }
        }
        oss << '\n';
    }
    return oss.str();
}

}  // namespace scrabble
