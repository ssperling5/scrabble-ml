#include "scrabble/endgame_solver.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>

namespace scrabble {

namespace {

inline constexpr int kInfSpread = 100000;
inline constexpr int kMaxDepthCap = 12;

[[nodiscard]] Rack remove_move_tiles_from_rack(
    const Board& board,
    const Rack& rack,
    const Move& move) noexcept {
    Rack leave = rack;
    if (move.is_pass || move.is_exchange || move.word_len == 0) return leave;
    const int dr = (move.dir == Direction::Down) ? 1 : 0;
    const int dc = (move.dir == Direction::Across) ? 1 : 0;
    for (uint8_t i = 0; i < move.word_len; ++i) {
        const int r = static_cast<int>(move.row) + static_cast<int>(i) * dr;
        const int c = static_cast<int>(move.col) + static_cast<int>(i) * dc;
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

[[nodiscard]] inline float spread_to_pwin(int spread) noexcept {
    if (spread > 0) return 1.0f;
    if (spread < 0) return 0.0f;
    return 0.5f;
}

// Fast O(1) move-ordering heuristic for empty-bag endgames (higher = search first).
// Prefers high immediate score + emptying tiles quickly so alpha-beta triggers cutoffs early.
[[nodiscard]] inline int endgame_order_key(const Move& m, uint8_t rack_total) noexcept {
    if (m.is_pass || m.word_len == 0) return -10000;
    if (m.tiles_placed >= rack_total) return 50000 + static_cast<int>(m.score);
    return static_cast<int>(m.score) * 2 + static_cast<int>(m.tiles_placed) * 5;
}

struct SearchWorkspace {
    const MoveGenerator& movegen;
    EndgameConfig cfg;
    int nodes_visited{0};
    bool aborted{false};
    std::array<std::vector<Move>, kMaxDepthCap + 2> move_bufs;

    SearchWorkspace(const MoveGenerator& mg, EndgameConfig c) : movegen(mg), cfg(c) {
        for (auto& b : move_bufs) b.reserve(256);
    }

    int negamax(
        const Board& board,
        const Rack& my_rack,
        const Rack& opp_rack,
        int spread,
        int consec_passes,
        int depth,
        int ply,
        int alpha,
        int beta) {
        if (aborted) return 0;
        if (++nodes_visited > cfg.max_nodes) {
            aborted = true;
            return 0;
        }

        const int my_pts = rack_point_sum(my_rack);
        const int opp_pts = rack_point_sum(opp_rack);

        // Two consecutive passes with empty bag = stalemate terminal (exact pass-out valuation).
        if (consec_passes >= 2) {
            return spread + opp_pts - my_pts;
        }

        // Depth limit reached: evaluate as pass-out spread (exact if neither player can improve).
        if (depth <= 0 || ply >= kMaxDepthCap) {
            return spread + opp_pts - my_pts;
        }

        auto& moves = move_bufs[static_cast<size_t>(ply)];
        movegen.generate_moves(board, my_rack, moves);

        // No legal word placements: forced Pass!
        if (moves.empty()) {
            if (consec_passes + 1 >= 2) {
                return spread + opp_pts - my_pts;
            }
            return -negamax(board, opp_rack, my_rack, -spread, consec_passes + 1, depth - 1, ply + 1, -beta, -alpha);
        }

        int best_val = -kInfSpread;

        // Pass 1: O(1) exact terminal check for ALL go-out moves!
        // Finding the best immediate go-out raises alpha BEFORE any recursion.
        bool found_go_out = false;
        int best_go_out_score = -1;
        for (const Move& m : moves) {
            if (!m.is_pass && !m.is_exchange && m.tiles_placed >= my_rack.total) {
                if (!found_go_out || static_cast<int>(m.score) > best_go_out_score) {
                    found_go_out = true;
                    best_go_out_score = static_cast<int>(m.score);
                }
            }
        }
        if (found_go_out) {
            const int go_out_spread = spread + best_go_out_score + 2 * opp_pts;
            best_val = go_out_spread;
            if (best_val > alpha) alpha = best_val;
            if (alpha >= beta) return best_val;
        }

        // Pass 2: Select top `internal_beam` non-go-out moves by fast ordering key
        const size_t beam = static_cast<size_t>(std::max(1, cfg.internal_beam));
        std::array<size_t, 64> top_idx{};
        std::array<int, 64> top_key{};
        const size_t cap = std::min<size_t>(beam, top_idx.size());
        size_t count = 0;

        for (size_t i = 0; i < moves.size(); ++i) {
            const Move& m = moves[i];
            if (m.is_pass || m.is_exchange || m.tiles_placed >= my_rack.total) continue;
            const int key = endgame_order_key(m, my_rack.total);
            if (count < cap) {
                size_t pos = count++;
                while (pos > 0 && top_key[pos - 1] < key) {
                    top_key[pos] = top_key[pos - 1];
                    top_idx[pos] = top_idx[pos - 1];
                    --pos;
                }
                top_key[pos] = key;
                top_idx[pos] = i;
            } else if (key > top_key[cap - 1]) {
                size_t pos = cap - 1;
                while (pos > 0 && top_key[pos - 1] < key) {
                    top_key[pos] = top_key[pos - 1];
                    top_idx[pos] = top_idx[pos - 1];
                    --pos;
                }
                top_key[pos] = key;
                top_idx[pos] = i;
            }
        }

        // Fast exact leaf shortcut at depth == 1: no board copy or recursion needed!
        if (depth == 1) {
            for (size_t k = 0; k < count; ++k) {
                const Move& m = moves[top_idx[k]];
                const Rack next_mr = remove_move_tiles_from_rack(board, my_rack, m);
                const int val = spread + static_cast<int>(m.score) + opp_pts - rack_point_sum(next_mr);
                if (val > best_val) best_val = val;
            }
            const int pass_val = spread + opp_pts - my_pts;
            if (pass_val > best_val) best_val = pass_val;
            return best_val;
        }

        for (size_t k = 0; k < count; ++k) {
            const Move& m = moves[top_idx[k]];
            Board next_board = board;
            next_board.apply_move(m);
            const Rack next_my_rack = remove_move_tiles_from_rack(board, my_rack, m);

            const int val = -negamax(
                next_board,
                opp_rack,
                next_my_rack,
                -(spread + static_cast<int>(m.score)),
                0,
                depth - 1,
                ply + 1,
                -beta,
                -alpha);
            if (aborted) return 0;

            if (val > best_val) best_val = val;
            if (best_val > alpha) alpha = best_val;
            if (alpha >= beta) return best_val;
        }

        // Pass 3: Consider intentional Pass (handles zugzwang / stick-opponent-with-Q endgames)
        const int pass_val = (consec_passes + 1 >= 2)
                                 ? (spread + opp_pts - my_pts)
                                 : -negamax(
                                       board,
                                       opp_rack,
                                       my_rack,
                                       -spread,
                                       consec_passes + 1,
                                       depth - 1,
                                       ply + 1,
                                       -beta,
                                       -alpha);
        if (aborted) return 0;
        if (pass_val > best_val) best_val = pass_val;
        return best_val;
    }
};

}  // namespace

[[nodiscard]] inline bool same_move_eg(const Move& a, const Move& b) noexcept {
    return a.row == b.row && a.col == b.col && a.dir == b.dir &&
           a.word_len == b.word_len && a.score == b.score &&
           a.is_pass == b.is_pass && a.is_exchange == b.is_exchange &&
           a.tiles == b.tiles;
}

EndgameSolveSummary EndgameSolver::solve(
    const GameState& state,
    std::span<const Move> legal_moves,
    bool exact_all_top,
    std::span<const Move> forced_candidates) const {
    EndgameSolveSummary summary;
    const int mover = state.current_player;
    const int opp = 1 - mover;
    const Rack my_rack = state.racks[static_cast<size_t>(mover)];

    // Strictly observable opponent rack reconstruction from `unseen_counts(mover)`
    Rack opp_rack;
    const auto unseen = state.unseen_counts(mover);
    for (int i = 0; i <= kBlankIndex; ++i) {
        for (uint8_t c = 0; c < unseen[static_cast<size_t>(i)]; ++c) {
            opp_rack.add(static_cast<uint8_t>(i));
        }
    }

    const int root_spread = state.scores[static_cast<size_t>(mover)] - state.scores[static_cast<size_t>(opp)];
    const int my_pts = rack_point_sum(my_rack);
    const int opp_pts = rack_point_sum(opp_rack);
    const int root_passes = state.consecutive_passes;

    // Build initial root candidate list: all go-out moves + top ordered non-go-out moves + Pass
    struct RootItem {
        Move move{};
        int order_key{0};
        int spread{0};
        bool is_go_out{false};
        bool evaluated{false};
        bool is_forced{false};
    };

    std::vector<RootItem> root_items;
    root_items.reserve(static_cast<size_t>(config_.root_beam) + forced_candidates.size() + 4);

    // Collect indices sorted by endgame_order_key
    std::vector<size_t> order(legal_moves.size());
    std::iota(order.begin(), order.end(), 0);
    const size_t beam = std::min<size_t>(
        legal_moves.size(),
        static_cast<size_t>(std::max(1, config_.root_beam)));

    std::partial_sort(
        order.begin(),
        order.begin() + static_cast<ptrdiff_t>(beam),
        order.end(),
        [&](size_t a, size_t b) {
            return endgame_order_key(legal_moves[a], my_rack.total) >
                   endgame_order_key(legal_moves[b], my_rack.total);
        });

    auto is_forced_move = [&](const Move& m) {
        for (const Move& fm : forced_candidates) {
            if (same_move_eg(m, fm)) return true;
        }
        return false;
    };

    bool has_pass = false;
    for (size_t i = 0; i < beam; ++i) {
        const Move& m = legal_moves[order[i]];
        if (m.is_exchange) continue;  // Illegal when bag is empty
        if (m.is_pass) has_pass = true;
        const bool go_out = (!m.is_pass && m.word_len > 0 && m.tiles_placed >= my_rack.total);
        const int init_spread = go_out
                                    ? (root_spread + static_cast<int>(m.score) + 2 * opp_pts)
                                    : (root_spread + static_cast<int>(m.score) + opp_pts - my_pts);
        root_items.push_back({m, endgame_order_key(m, my_rack.total), init_spread, go_out, go_out, is_forced_move(m)});
    }

    // Ensure every forced candidate (e.g. GCG played move or user-pinned move) is included!
    for (const Move& fm : forced_candidates) {
        if (fm.is_exchange) continue;
        bool already = false;
        for (auto& item : root_items) {
            if (same_move_eg(item.move, fm)) {
                item.is_forced = true;
                already = true;
                break;
            }
        }
        if (!already) {
            if (fm.is_pass) has_pass = true;
            const bool go_out = (!fm.is_pass && fm.word_len > 0 && fm.tiles_placed >= my_rack.total);
            const int init_spread = go_out
                                        ? (root_spread + static_cast<int>(fm.score) + 2 * opp_pts)
                                        : (root_spread + static_cast<int>(fm.score) + opp_pts - my_pts);
            root_items.push_back({fm, endgame_order_key(fm, my_rack.total), init_spread, go_out, go_out, true});
        }
    }

    // Always include Pass as a root candidate (crucial for zugzwang / blocked endgames)
    if (!has_pass) {
        const int pass_init = root_spread + opp_pts - my_pts;
        root_items.push_back({Move::pass(), -10000, pass_init, false, false, is_forced_move(Move::pass())});
    }

    if (root_items.empty()) return summary;

    // Fast path for tournament play when a forced winning immediate go-out exists:
    // Go-out moves are exact terminals — no non-go-out play can ever beat a winning go-out
    // in win/loss terms, and if `exact_all_top` is false we can return immediately!
    if (!exact_all_top) {
        int best_go_idx = -1;
        for (size_t i = 0; i < root_items.size(); ++i) {
            if (root_items[i].is_go_out && root_items[i].spread > 0) {
                if (best_go_idx < 0 || root_items[i].spread > root_items[static_cast<size_t>(best_go_idx)].spread) {
                    best_go_idx = static_cast<int>(i);
                }
            }
        }
        if (best_go_idx >= 0) {
            const auto& item = root_items[static_cast<size_t>(best_go_idx)];
            summary.candidates.push_back({item.move, item.spread, 1.0f, true});
            summary.depth_completed = 1;
            summary.nodes_visited = 1;
            return summary;
        }
    }

    SearchWorkspace ws(movegen_, config_);
    const int max_d = std::clamp(config_.max_depth, 2, kMaxDepthCap);
    const size_t exact_k = exact_all_top
                               ? std::min<size_t>(root_items.size(), static_cast<size_t>(std::max(1, config_.top_exact_count)))
                               : 1;

    // Iterative deepening: depth = 2, 4, 6, ... up to max_d
    // Each completed iteration updates `committed_spreads` atomically so node-budget cutoffs
    // never leave half-searched garbage in the rankings!
    std::vector<int> committed_spreads(root_items.size(), 0);
    for (size_t i = 0; i < root_items.size(); ++i) committed_spreads[i] = root_items[i].spread;

    std::vector<size_t> root_order(root_items.size());
    std::iota(root_order.begin(), root_order.end(), 0);

    for (int depth = 2; depth <= max_d; depth += 2) {
        std::vector<int> iter_spreads = committed_spreads;
        int alpha = -kInfSpread;
        bool completed_iter = true;

        for (size_t rank = 0; rank < root_order.size(); ++rank) {
            const size_t idx = root_order[rank];
            const RootItem& item = root_items[idx];
            int val = 0;

            if (item.is_go_out) {
                val = item.spread;
            } else if (item.move.is_pass) {
                if (root_passes + 1 >= 6 || root_passes + 1 >= 2) {
                    val = root_spread + opp_pts - my_pts;
                } else {
                    const int use_alpha = (rank < exact_k || item.is_forced) ? -kInfSpread : alpha;
                    val = -ws.negamax(
                        state.board,
                        opp_rack,
                        my_rack,
                        -root_spread,
                        root_passes + 1,
                        depth - 1,
                        1,
                        -kInfSpread,
                        -use_alpha);
                }
            } else {
                Board next_board = state.board;
                next_board.apply_move(item.move);
                const Rack next_my_rack = remove_move_tiles_from_rack(state.board, my_rack, item.move);

                const int use_alpha = (rank < exact_k || item.is_forced) ? -kInfSpread : alpha;
                val = -ws.negamax(
                    next_board,
                    opp_rack,
                    next_my_rack,
                    -(root_spread + static_cast<int>(item.move.score)),
                    0,
                    depth - 1,
                    1,
                    -kInfSpread,
                    -use_alpha);
            }

            if (ws.aborted) {
                completed_iter = false;
                break;
            }

            iter_spreads[idx] = val;
            if (val > alpha) alpha = val;
        }

        if (!completed_iter) {
            summary.hit_node_budget = true;
            break;
        }

        committed_spreads = std::move(iter_spreads);
        summary.depth_completed = depth;

        // Re-sort root_order descending by exact spread for optimal cutoffs in the next iteration
        std::stable_sort(root_order.begin(), root_order.end(), [&](size_t a, size_t b) {
            return committed_spreads[a] > committed_spreads[b];
        });

        // Early exit if every single candidate reached terminal leaves within `depth`
        // (very common when racks have <= 3 tiles left!)
        if (static_cast<int>(my_rack.total + opp_rack.total) <= depth) {
            break;
        }
    }

    summary.nodes_visited = ws.nodes_visited;
    summary.candidates.reserve(root_order.size());
    for (size_t idx : root_order) {
        const auto& item = root_items[idx];
        const int sp = committed_spreads[idx];
        summary.candidates.push_back({item.move, sp, spread_to_pwin(sp), item.is_go_out});
    }
    return summary;
}

Move EndgameSolver::select_move(
    const GameState& state,
    std::span<const Move> legal_moves) const {
    const auto res = solve(state, legal_moves, /*exact_all_top=*/false);
    if (res.candidates.empty()) return Move::pass();
    return res.candidates.front().move;
}

int EndgameSolver::solve_embedded_spread(
    const Board& board,
    const Rack& my_rack,
    const Rack& opp_rack,
    int cur_spread,
    int consec_passes,
    EmbeddedEndgameWorkspace& ws,
    int max_depth,
    int max_nodes,
    int beam) const {
    const int my_pts = rack_point_sum(my_rack);
    const int opp_pts = rack_point_sum(opp_rack);

    if (my_rack.empty()) return cur_spread + 2 * opp_pts;
    if (opp_rack.empty()) return cur_spread - 2 * my_pts;
    if (consec_passes >= 2) return cur_spread + opp_pts - my_pts;

    const int capped_depth = std::clamp(max_depth, 2, 6);
    const size_t cap = static_cast<size_t>(std::clamp(beam, 4, 24));

    int nodes_visited = 0;
    bool aborted = false;

    auto negamax = [&](auto&& self,
                       const Board& b,
                       const Rack& mr,
                       const Rack& orack,
                       int sp,
                       int cp,
                       int depth,
                       int ply,
                       int alpha,
                       int beta) -> int {
        if (aborted) return 0;
        if (++nodes_visited > max_nodes) {
            aborted = true;
            return 0;
        }

        const int mp = rack_point_sum(mr);
        const int op = rack_point_sum(orack);
        if (cp >= 2 || depth <= 0 || ply >= 6) {
            return sp + op - mp;
        }

        auto& moves = ws.move_bufs[static_cast<size_t>(ply)];
        movegen_.generate_moves(b, mr, moves);

        if (moves.empty()) {
            if (cp + 1 >= 2) return sp + op - mp;
            return -self(self, b, orack, mr, -sp, cp + 1, depth - 1, ply + 1, -beta, -alpha);
        }

        int best_val = -kInfSpread;

        // Instant O(1) exact terminal check for ALL go-out moves
        bool found_go_out = false;
        int best_go_score = -1;
        for (const Move& m : moves) {
            if (!m.is_pass && !m.is_exchange && m.tiles_placed >= mr.total) {
                if (!found_go_out || static_cast<int>(m.score) > best_go_score) {
                    found_go_out = true;
                    best_go_score = static_cast<int>(m.score);
                }
            }
        }
        if (found_go_out) {
            best_val = sp + best_go_score + 2 * op;
            if (best_val > alpha) alpha = best_val;
            if (alpha >= beta) return best_val;
        }

        std::array<size_t, 24> top_idx{};
        std::array<int, 24> top_key{};
        size_t count = 0;
        for (size_t i = 0; i < moves.size(); ++i) {
            const Move& m = moves[i];
            if (m.is_pass || m.is_exchange || m.tiles_placed >= mr.total) continue;
            const int key = endgame_order_key(m, mr.total);
            if (count < cap) {
                size_t pos = count++;
                while (pos > 0 && top_key[pos - 1] < key) {
                    top_key[pos] = top_key[pos - 1];
                    top_idx[pos] = top_idx[pos - 1];
                    --pos;
                }
                top_key[pos] = key;
                top_idx[pos] = i;
            } else if (key > top_key[cap - 1]) {
                size_t pos = cap - 1;
                while (pos > 0 && top_key[pos - 1] < key) {
                    top_key[pos] = top_key[pos - 1];
                    top_idx[pos] = top_idx[pos - 1];
                    --pos;
                }
                top_key[pos] = key;
                top_idx[pos] = i;
            }
        }

        // Fast exact leaf shortcut at depth == 1: avoids board copy & recursive call!
        if (depth == 1) {
            for (size_t k = 0; k < count; ++k) {
                const Move& m = moves[top_idx[k]];
                const Rack next_mr = remove_move_tiles_from_rack(b, mr, m);
                const int val = sp + static_cast<int>(m.score) + op - rack_point_sum(next_mr);
                if (val > best_val) best_val = val;
            }
            const int pass_val = sp + op - mp;
            if (pass_val > best_val) best_val = pass_val;
            return best_val;
        }

        for (size_t k = 0; k < count; ++k) {
            const Move& m = moves[top_idx[k]];
            Board next_b = b;
            next_b.apply_move(m);
            const Rack next_mr = remove_move_tiles_from_rack(b, mr, m);

            const int val = -self(
                self, next_b, orack, next_mr, -(sp + static_cast<int>(m.score)), 0,
                depth - 1, ply + 1, -beta, -alpha);
            if (aborted) return 0;
            if (val > best_val) best_val = val;
            if (best_val > alpha) alpha = best_val;
            if (alpha >= beta) return best_val;
        }

        // Consider Pass (zugzwang / stalemate)
        const int pass_val = (cp + 1 >= 2)
                                 ? (sp + op - mp)
                                 : -self(self, b, orack, mr, -sp, cp + 1, depth - 1, ply + 1, -beta, -alpha);
        if (aborted) return 0;
        if (pass_val > best_val) best_val = pass_val;
        return best_val;
    };

    // Iterative deepening: depth = 2, then 4 (and 6 if requested), keeping last completed exact value.
    int committed = cur_spread + opp_pts - my_pts;
    for (int d = 2; d <= capped_depth; d += 2) {
        aborted = false;
        const int val = negamax(negamax, board, my_rack, opp_rack, cur_spread, consec_passes, d, 0, -kInfSpread, kInfSpread);
        if (aborted) break;
        committed = val;
        if (static_cast<int>(my_rack.total + opp_rack.total) <= d) break;
    }
    return committed;
}

}  // namespace scrabble
