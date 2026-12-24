#include "scrabble/features.hpp"

#include <algorithm>
#include <cstdlib>

namespace scrabble {

namespace {

inline constexpr std::array<float, kAlphabetSize + 1> kInvInitialTileCounts = []() {
    std::array<float, kAlphabetSize + 1> inv{};
    for (size_t i = 0; i < kAlphabetSize + 1; ++i) {
        inv[i] = 1.0f / static_cast<float>(kInitialTileCounts[i]);
    }
    return inv;
}();

[[nodiscard]] constexpr bool is_vowel_idx(size_t i) noexcept {
    return i == 0 || i == 4 || i == 8 || i == 14 || i == 20;  // A, E, I, O, U
}

inline void write_leave_features(
    const std::array<uint8_t, kAlphabetSize + 1>& leave_counts,
    float* out) noexcept {
    int leave_total = 0;
    int leave_pts = 0;
    int leave_vowels = 0;
    int leave_non_blanks = 0;
    int unique_nb = 0;
    int unique_all = 0;

    for (size_t i = 0; i < kAlphabetSize; ++i) {
        const int cnt = static_cast<int>(leave_counts[i]);
        out[i] = static_cast<float>(cnt) / 7.0f;
        if (cnt > 0) {
            leave_total += cnt;
            leave_non_blanks += cnt;
            leave_pts += cnt * kLetterPoints[i];
            ++unique_nb;
            ++unique_all;
            if (is_vowel_idx(i)) {
                leave_vowels += cnt;
            }
        }
    }

    const int blanks = static_cast<int>(leave_counts[kBlankIndex]);
    out[kBlankIndex] = static_cast<float>(blanks) / 7.0f;
    if (blanks > 0) {
        leave_total += blanks;
        ++unique_all;
    }

    const int leave_consonants = leave_non_blanks - leave_vowels;
    const int duplicates = std::max(0, leave_total - unique_all);
    const bool q_no_u = (leave_counts['Q' - 'A'] > 0 && leave_counts['U' - 'A'] == 0);

    out[57] = static_cast<float>(leave_total) / 7.0f;
    out[58] = static_cast<float>(leave_pts) / 30.0f;
    out[59] = static_cast<float>(leave_vowels) / 7.0f;
    out[60] = static_cast<float>(leave_consonants) / 7.0f;

    out[67] = static_cast<float>(unique_nb) / 6.0f;
    out[68] = static_cast<float>(duplicates) / 6.0f;
    out[69] = q_no_u ? 1.0f : 0.0f;
    out[70] = static_cast<float>(std::abs(leave_vowels - leave_consonants)) / 6.0f;
}

[[nodiscard]] inline bool move_covers_cell(const Move* m, int r, int c) noexcept {
    if (!m || m->is_pass || m->is_exchange || m->word_len == 0) return false;
    if (m->dir == Direction::Across) {
        return r == static_cast<int>(m->row) &&
               c >= static_cast<int>(m->col) &&
               c < static_cast<int>(m->col) + static_cast<int>(m->word_len);
    }
    return c == static_cast<int>(m->col) &&
           r >= static_cast<int>(m->row) &&
           r < static_cast<int>(m->row) + static_cast<int>(m->word_len);
}

[[nodiscard]] inline bool cell_occ(const std::array<Tile, kBoardSize * kBoardSize>& cells, const Move* m, int r, int c) noexcept {
    if (r < 0 || r >= kBoardSize || c < 0 || c >= kBoardSize) return false;
    if (cells[Board::index(r, c)] != kEmptyTile) return true;
    return move_covers_cell(m, r, c);
}

inline void write_board_hot_bonus_features(
    const std::array<Tile, kBoardSize * kBoardSize>& cells,
    const Move* extra_move,
    float* out) noexcept {
    int open_tw = 0;
    int hot_tw = 0;
    for (const size_t idx : kTripleWordCells) {
        const int r = static_cast<int>(idx / kBoardSize);
        const int c = static_cast<int>(idx % kBoardSize);
        if (!cell_occ(cells, extra_move, r, c)) {
            ++open_tw;
            const bool hot =
                cell_occ(cells, extra_move, r - 1, c) || cell_occ(cells, extra_move, r + 1, c) ||
                cell_occ(cells, extra_move, r, c - 1) || cell_occ(cells, extra_move, r, c + 1) ||
                cell_occ(cells, extra_move, r - 2, c) || cell_occ(cells, extra_move, r + 2, c) ||
                cell_occ(cells, extra_move, r, c - 2) || cell_occ(cells, extra_move, r, c + 2);
            if (hot) ++hot_tw;
        }
    }

    int open_dw = 0;
    int hot_dw = 0;
    for (const size_t idx : kDoubleWordCells) {
        const int r = static_cast<int>(idx / kBoardSize);
        const int c = static_cast<int>(idx % kBoardSize);
        if (!cell_occ(cells, extra_move, r, c)) {
            ++open_dw;
            const bool hot =
                cell_occ(cells, extra_move, r - 1, c) || cell_occ(cells, extra_move, r + 1, c) ||
                cell_occ(cells, extra_move, r, c - 1) || cell_occ(cells, extra_move, r, c + 1);
            if (hot) ++hot_dw;
        }
    }

    int open_tl = 0;
    for (const size_t idx : kTripleLetterCells) {
        const int r = static_cast<int>(idx / kBoardSize);
        const int c = static_cast<int>(idx % kBoardSize);
        if (!cell_occ(cells, extra_move, r, c)) ++open_tl;
    }

    out[61] = static_cast<float>(open_tw) / 8.0f;
    out[62] = static_cast<float>(open_dw) / 17.0f;
    out[63] = static_cast<float>(open_tl) / 12.0f;
    out[64] = static_cast<float>(hot_tw) / 8.0f;
    out[65] = static_cast<float>(hot_dw) / 17.0f;
}

}  // namespace

void extract_scalar_features(const PositionRecord& rec, float* out) noexcept {
    write_leave_features(rec.leave, out);

    int unseen_vowels = 0;
    int unseen_nonblanks = 0;
    for (size_t i = 0; i < kAlphabetSize + 1; ++i) {
        const int cnt = static_cast<int>(rec.unseen[i]);
        out[27 + i] = static_cast<float>(cnt) / static_cast<float>(kInitialTileCounts[i]);
        if (i < kAlphabetSize) {
            unseen_nonblanks += cnt;
            if (is_vowel_idx(i)) unseen_vowels += cnt;
        }
    }

    out[54] = static_cast<float>(rec.score_diff) / 100.0f;
    out[55] = static_cast<float>(rec.bag_remaining) / 86.0f;
    out[56] = static_cast<float>(rec.turn) / 30.0f;

    write_board_hot_bonus_features(rec.board, nullptr, out);

    int occ = 0;
    for (size_t i = 0; i < kBoardSize * kBoardSize; ++i) {
        if (rec.board[i] != kEmptyTile) ++occ;
    }
    out[66] = static_cast<float>(occ) / 100.0f;
    out[71] = (unseen_nonblanks > 0)
                  ? (static_cast<float>(unseen_vowels) / static_cast<float>(unseen_nonblanks))
                  : 0.0f;
    out[72] = (rec.bag_remaining >= 1 && rec.bag_remaining <= 7) ? 1.0f : 0.0f;
    out[73] = (rec.bag_remaining == 0) ? 1.0f : 0.0f;
}

TurnFeatureContext make_turn_feature_context(const GameState& state, int mover) noexcept {
    TurnFeatureContext ctx{};
    const auto unseen = state.unseen_counts(mover);
    ctx.unseen_raw = unseen;
    int total_unseen = 0;
    int unseen_pts = 0;
    int unseen_vowels = 0;
    int unseen_nonblanks = 0;

    for (size_t i = 0; i < kAlphabetSize + 1; ++i) {
        const int cnt = static_cast<int>(unseen[i]);
        ctx.unseen_norm[i] = static_cast<float>(cnt) * kInvInitialTileCounts[i];
        total_unseen += cnt;
        if (i < kAlphabetSize) {
            unseen_pts += cnt * kLetterPoints[i];
            unseen_nonblanks += cnt;
            if (is_vowel_idx(i)) unseen_vowels += cnt;
        }
    }

    ctx.unseen_total = total_unseen;
    ctx.unseen_vowels = unseen_vowels;
    ctx.unseen_nonblanks = unseen_nonblanks;
    ctx.bag_before = state.bag.remaining();
    ctx.base_score_diff =
        state.scores[static_cast<size_t>(mover)] - state.scores[static_cast<size_t>(1 - mover)];
    ctx.turn_clamped = std::min(state.turn, 255);

    const auto& cells = state.board.cells();
    int open_tw = 0;
    for (const size_t idx : kTripleWordCells) {
        if (cells[idx] == kEmptyTile) ++open_tw;
    }
    int open_dw = 0;
    for (const size_t idx : kDoubleWordCells) {
        if (cells[idx] == kEmptyTile) ++open_dw;
    }
    int open_tl = 0;
    for (const size_t idx : kTripleLetterCells) {
        if (cells[idx] == kEmptyTile) ++open_tl;
    }
    int occ = 0;
    for (size_t i = 0; i < kBoardSize * kBoardSize; ++i) {
        if (cells[i] != kEmptyTile) ++occ;
    }

    ctx.base_open_tw = open_tw;
    ctx.base_open_dw = open_dw;
    ctx.base_open_tl = open_tl;
    ctx.base_occupied = occ;
    ctx.opp_rack_pts_if_bag_empty = (ctx.bag_before == 0) ? unseen_pts : 0;
    return ctx;
}

void extract_candidate_scalar_features(
    const Board& board,
    const TurnFeatureContext& ctx,
    const Move& move,
    const Rack& leave,
    float* out) noexcept {
    write_leave_features(leave.counts, out);

    // Compute exact post-draw bag size and exact pre-draw observable unseen distribution.
    const bool is_exch = move.is_exchange && move.word_len > 0;
    const int drawn = (move.is_pass || move.word_len == 0)
                          ? 0
                          : (is_exch ? static_cast<int>(move.word_len)
                                     : std::min(ctx.bag_before, kRackCapacity - static_cast<int>(leave.total)));
    const int bag_after = is_exch ? ctx.bag_before : (ctx.bag_before - drawn);

    int unseen_vowels = ctx.unseen_vowels;
    int unseen_nonblanks = ctx.unseen_nonblanks;
    for (size_t i = 0; i < kAlphabetSize + 1; ++i) {
        out[27 + i] = ctx.unseen_norm[i];
    }
    if (is_exch) {
        for (uint8_t j = 0; j < move.word_len; ++j) {
            const uint8_t tidx = move.tiles[j];
            if (tidx <= kBlankIndex) {
                out[27 + tidx] += kInvInitialTileCounts[tidx];
                if (tidx < kAlphabetSize) {
                    ++unseen_nonblanks;
                    if (is_vowel_idx(tidx)) ++unseen_vowels;
                }
            }
        }
    }

    const int score_diff_after = ctx.base_score_diff + static_cast<int>(move.score);
    out[54] = static_cast<float>(score_diff_after) / 100.0f;
    out[55] = static_cast<float>(bag_after) / 86.0f;
    out[56] = static_cast<float>(ctx.turn_clamped) / 30.0f;

    const Move* m_ptr = (!move.is_pass && !is_exch && move.word_len > 0) ? &move : nullptr;
    write_board_hot_bonus_features(board.cells(), m_ptr, out);

    int placed = 0;
    if (m_ptr) {
        const int dr = (move.dir == Direction::Down) ? 1 : 0;
        const int dc = (move.dir == Direction::Across) ? 1 : 0;
        for (uint8_t i = 0; i < move.word_len; ++i) {
            const int r = static_cast<int>(move.row) + static_cast<int>(i) * dr;
            const int c = static_cast<int>(move.col) + static_cast<int>(i) * dc;
            if (is_empty(board.at(r, c))) ++placed;
        }
    }
    out[66] = static_cast<float>(ctx.base_occupied + placed) / 100.0f;
    out[71] = (unseen_nonblanks > 0)
                  ? (static_cast<float>(unseen_vowels) / static_cast<float>(unseen_nonblanks))
                  : 0.0f;
    out[72] = (bag_after >= 1 && bag_after <= 7) ? 1.0f : 0.0f;
    out[73] = (bag_after == 0) ? 1.0f : 0.0f;
}

void write_extended_leaf_features(
    const Board& board,
    const Move* extra_move,
    const Rack& leave,
    const std::array<uint8_t, kAlphabetSize + 1>& unseen,
    int bag_after,
    float* out) noexcept {
    // Recompute leave structural features [67..70] cleanly
    int leave_total = 0;
    int leave_vowels = 0;
    int leave_non_blanks = 0;
    int unique_nb = 0;
    int unique_all = 0;
    for (size_t i = 0; i < kAlphabetSize; ++i) {
        const int cnt = static_cast<int>(leave.counts[i]);
        if (cnt > 0) {
            leave_total += cnt;
            leave_non_blanks += cnt;
            ++unique_nb;
            ++unique_all;
            if (is_vowel_idx(i)) leave_vowels += cnt;
        }
    }
    if (leave.counts[kBlankIndex] > 0) {
        leave_total += static_cast<int>(leave.counts[kBlankIndex]);
        ++unique_all;
    }
    const int leave_consonants = leave_non_blanks - leave_vowels;
    const int duplicates = std::max(0, leave_total - unique_all);
    const bool q_no_u = (leave.counts['Q' - 'A'] > 0 && leave.counts['U' - 'A'] == 0);

    out[67] = static_cast<float>(unique_nb) / 6.0f;
    out[68] = static_cast<float>(duplicates) / 6.0f;
    out[69] = q_no_u ? 1.0f : 0.0f;
    out[70] = static_cast<float>(std::abs(leave_vowels - leave_consonants)) / 6.0f;

    const Move* m_ptr =
        (extra_move && !extra_move->is_pass && !extra_move->is_exchange && extra_move->word_len > 0)
            ? extra_move
            : nullptr;
    write_board_hot_bonus_features(board.cells(), m_ptr, out);

    int occ = 0;
    const auto& cells = board.cells();
    for (size_t i = 0; i < kBoardSize * kBoardSize; ++i) {
        if (cells[i] != kEmptyTile) ++occ;
    }
    if (m_ptr) {
        const int dr = (m_ptr->dir == Direction::Down) ? 1 : 0;
        const int dc = (m_ptr->dir == Direction::Across) ? 1 : 0;
        for (uint8_t i = 0; i < m_ptr->word_len; ++i) {
            const int r = static_cast<int>(m_ptr->row) + static_cast<int>(i) * dr;
            const int c = static_cast<int>(m_ptr->col) + static_cast<int>(i) * dc;
            if (is_empty(board.at(r, c))) ++occ;
        }
    }
    out[66] = static_cast<float>(occ) / 100.0f;

    int unseen_vowels = 0;
    int unseen_nonblanks = 0;
    for (size_t i = 0; i < kAlphabetSize; ++i) {
        const int cnt = static_cast<int>(unseen[i]);
        unseen_nonblanks += cnt;
        if (is_vowel_idx(i)) unseen_vowels += cnt;
    }
    out[71] = (unseen_nonblanks > 0)
                  ? (static_cast<float>(unseen_vowels) / static_cast<float>(unseen_nonblanks))
                  : 0.0f;
    out[72] = (bag_after >= 1 && bag_after <= 7) ? 1.0f : 0.0f;
    out[73] = (bag_after == 0) ? 1.0f : 0.0f;
}

}  // namespace scrabble
