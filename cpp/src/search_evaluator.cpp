#include "scrabble/search_evaluator.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <thread>

#include "scrabble/features.hpp"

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
    return i == 0 || i == 4 || i == 8 || i == 14 || i == 20;
}

[[nodiscard]] inline float fast_sigmoid(float x) noexcept {
    if (x >= 20.0f) return 1.0f;
    if (x <= -20.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

// Fast FNV-1a board hash so determinization RNG varies cleanly across positions yet is deterministic.
[[nodiscard]] uint64_t hash_state(const GameState& state, int mover) noexcept {
    uint64_t h = 14695981039346656037ULL;
    const auto& cells = state.board.cells();
    for (size_t i = 0; i < kNumCells; ++i) {
        if (cells[i] != kEmptyTile) {
            h ^= (static_cast<uint64_t>(cells[i]) << 8) | static_cast<uint64_t>(i);
            h *= 1099511628211ULL;
        }
    }
    h ^= static_cast<uint64_t>(state.turn) * 0x9E3779B97F4A7C15ULL;
    h ^= static_cast<uint64_t>(mover + 1) * 0xBF58476D1CE4E5B9ULL;
    h ^= static_cast<uint64_t>(state.scores[0] * 131 + state.scores[1]);
    return h;
}

// Compute opponent's rack leave after playing `move` on `board`.
[[nodiscard]] Rack compute_leave_on_board(const Board& board, const Rack& rack, const Move& move) noexcept {
    Rack leave = rack;
    if (move.is_pass || move.word_len == 0) return leave;
    if (move.is_exchange) {
        for (uint8_t i = 0; i < move.word_len; ++i) {
            if (move.tiles[i] <= kBlankIndex) leave.remove(move.tiles[i]);
        }
        return leave;
    }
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

// Fast StaticLeave opponent reply selector (with exact empty-bag go-out detection!).
struct OppReply {
    Move move{};
    Rack leave{};
    bool went_out{false};
    float leave_val{0.0f};
};

[[nodiscard]] OppReply pick_opponent_reply(
    const Board& board_after_m,
    const Rack& opp_rack,
    const std::vector<Move>& opp_moves,
    int bag_after_m,
    int mover_leave_pts) noexcept {
    if (opp_moves.empty()) {
        return {Move::pass(), opp_rack, false, SynergyLeaveEvaluator::rack_leave_value(opp_rack)};
    }

    float best_val = -std::numeric_limits<float>::infinity();
    size_t best_idx = 0;
    Rack best_leave{};
    bool best_went_out = false;
    float best_lv = 0.0f;

    const bool bag_empty = (bag_after_m == 0);
    for (size_t i = 0; i < opp_moves.size(); ++i) {
        const Move& m = opp_moves[i];
        const Rack lv = compute_leave_on_board(board_after_m, opp_rack, m);
        float val = static_cast<float>(m.score);
        float lv_val = 0.0f;
        bool went_out = false;

        if (bag_empty) {
            if (lv.empty()) {
                went_out = true;
                // Exact endgame go-out bonus: +2x mover's remaining rack!
                val += static_cast<float>(2 * mover_leave_pts);
            } else {
                lv_val = -0.5f * static_cast<float>(rack_point_sum(lv));
                val += lv_val;
            }
        } else {
            lv_val = SynergyLeaveEvaluator::rack_leave_value(lv);
            val += lv_val;
        }

        if (val > best_val) {
            best_val = val;
            best_idx = i;
            best_leave = lv;
            best_went_out = went_out;
            best_lv = lv_val;
        }
    }

    return {opp_moves[best_idx], best_leave, best_went_out, best_lv};
}

// Precompute static leave portion [0..26] and [57..60] of the 62-dim feature vector once per candidate.
void fill_mover_leave_slice(const Rack& leave, std::array<float, kScalarFeatureDim>& tpl) noexcept {
    int total = 0;
    int pts = 0;
    int vowels = 0;
    int non_blanks = 0;
    for (size_t i = 0; i < kAlphabetSize; ++i) {
        const int cnt = static_cast<int>(leave.counts[i]);
        tpl[i] = static_cast<float>(cnt) / 7.0f;
        total += cnt;
        non_blanks += cnt;
        pts += cnt * kLetterPoints[i];
        if (is_vowel_idx(i)) vowels += cnt;
    }
    const int blanks = static_cast<int>(leave.counts[kBlankIndex]);
    tpl[kBlankIndex] = static_cast<float>(blanks) / 7.0f;
    total += blanks;

    tpl[57] = static_cast<float>(total) / 7.0f;
    tpl[58] = static_cast<float>(pts) / 30.0f;
    tpl[59] = static_cast<float>(vowels) / 7.0f;
    tpl[60] = static_cast<float>(non_blanks - vowels) / 7.0f;
}

[[nodiscard]] int count_open_tw(const Board& board) noexcept {
    int open = 0;
    const auto& cells = board.cells();
    for (const size_t idx : kTripleWordCells) {
        if (cells[idx] == kEmptyTile) ++open;
    }
    return open;
}

[[nodiscard]] inline uint64_t splitmix64(uint64_t& x) noexcept {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Returns true if `move` places any tile onto an outer edge (row/col 0 or 14) that still has
// an open Triple Word square on that edge, or lands directly on an open TW square.
[[nodiscard]] bool touches_open_tw_edge(const Board& board, const Move& move) noexcept {
    if (move.is_pass || move.is_exchange || move.word_len == 0) return false;
    const bool open_r0 = is_empty(board.at(0, 0)) || is_empty(board.at(0, 7)) || is_empty(board.at(0, 14));
    const bool open_r14 = is_empty(board.at(14, 0)) || is_empty(board.at(14, 7)) || is_empty(board.at(14, 14));
    const bool open_c0 = is_empty(board.at(0, 0)) || is_empty(board.at(7, 0)) || is_empty(board.at(14, 0));
    const bool open_c14 = is_empty(board.at(0, 14)) || is_empty(board.at(7, 14)) || is_empty(board.at(14, 14));

    const int dr = (move.dir == Direction::Down) ? 1 : 0;
    const int dc = (move.dir == Direction::Across) ? 1 : 0;
    for (uint8_t i = 0; i < move.word_len; ++i) {
        const int r = static_cast<int>(move.row) + static_cast<int>(i) * dr;
        const int c = static_cast<int>(move.col) + static_cast<int>(i) * dc;
        if (!is_empty(board.at(r, c))) continue;
        if (kBonusGrid[static_cast<size_t>(r)][static_cast<size_t>(c)] == Bonus::TW) return true;
        if ((r == 0 && open_r0) || (r == 14 && open_r14) ||
            (c == 0 && open_c0) || (c == 14 && open_c14)) {
            return true;
        }
    }
    return false;
}

// Fast endgame-aware move policy used inside pre-endgame full-game playouts.
[[nodiscard]] OppReply pick_playout_move(
    const Board& board,
    const Rack& rack,
    const std::vector<Move>& legal_moves,
    int bag_rem,
    int opp_rack_pts,
    int cur_spread) noexcept {
    if (legal_moves.empty()) {
        return {Move::pass(), rack, false, 0.0f};
    }

    float best_val = -std::numeric_limits<float>::infinity();
    size_t best_idx = 0;
    Rack best_leave{};
    bool best_went_out = false;
    float best_lv = 0.0f;

    const bool bag_empty = (bag_rem == 0);
    for (size_t i = 0; i < legal_moves.size(); ++i) {
        const Move& m = legal_moves[i];
        const Rack lv = compute_leave_on_board(board, rack, m);
        float val = static_cast<float>(m.score);
        float lv_val = 0.0f;
        bool went_out = false;

        if (bag_empty) {
            if (!m.is_pass && !m.is_exchange && lv.empty()) {
                went_out = true;
                const int final_sp = cur_spread + static_cast<int>(m.score) + 2 * opp_rack_pts;
                val += static_cast<float>(2 * opp_rack_pts);
                if (final_sp > 0) val += 10000.0f;  // Always take a guaranteed winning go-out!
            } else {
                lv_val = -0.6f * static_cast<float>(rack_point_sum(lv)) +
                         1.5f * static_cast<float>(m.tiles_placed);
                val += lv_val;
            }
        } else {
            lv_val = SynergyLeaveEvaluator::rack_leave_value(lv);
            // Trailing players in the pre-endgame (1..5 tiles left) prioritize bingo-prone leaves
            // (fishing plays like DUAD -> EIRST or GOUT -> DEIRS) over dead-end mid-score dumps.
            if (cur_spread <= -25 && bag_rem <= 5 && lv.total >= 4 && lv.total <= 6) {
                lv_val *= 1.4f;
            }
            val += lv_val;
        }

        if (val > best_val) {
            best_val = val;
            best_idx = i;
            best_leave = lv;
            best_went_out = went_out;
            best_lv = lv_val;
        }
    }

    return {legal_moves[best_idx], best_leave, best_went_out, best_lv};
}

[[nodiscard]] bool move_hits_open_tw(const Board& board, const Move& m) noexcept {
    if (m.is_pass || m.is_exchange || m.word_len == 0) return false;
    const int dr = (m.dir == Direction::Down) ? 1 : 0;
    const int dc = (m.dir == Direction::Across) ? 1 : 0;
    for (uint8_t i = 0; i < m.word_len; ++i) {
        const int r = static_cast<int>(m.row) + static_cast<int>(i) * dr;
        const int c = static_cast<int>(m.col) + static_cast<int>(i) * dc;
        if (is_empty(board.at(r, c)) && kBonusGrid[static_cast<size_t>(r)][static_cast<size_t>(c)] == Bonus::TW) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool same_threat_move(const Move& a, const Move& b) noexcept {
    return a.row == b.row && a.col == b.col && a.dir == b.dir &&
           a.word_len == b.word_len && a.score == b.score &&
           a.is_pass == b.is_pass && a.is_exchange == b.is_exchange &&
           a.tiles == b.tiles;
}

struct ThreatAggregate {
    float bingo_prob{0.0f};
    float high_score_prob{0.0f};
    float avg_score{0.0f};
    std::vector<ThreatLane> lanes;
};

// Aggregates K opponent reply moves on `board` into ranked ThreatLanes grouped by (dir, row/col).
// Ranks lanes by expected damage (`hit_prob * avg_score`) so frequent high-scoring lanes rise first.
[[nodiscard]] ThreatAggregate summarize_threat_lanes(
    const Board& board,
    std::span<const Move> opp_moves,
    size_t max_lanes = 6) {
    ThreatAggregate agg{};
    if (opp_moves.empty()) return agg;

    const float inv_k = 1.0f / static_cast<float>(opp_moves.size());
    int bingo_hits = 0;
    int high_hits = 0;
    float score_sum = 0.0f;

    struct ExampleAcc {
        Move move{};
        int count{0};
        bool is_bingo{false};
    };
    struct LaneAcc {
        Direction dir{Direction::Across};
        int line{0};
        int count{0};
        int score_sum{0};
        int max_score{0};
        bool hits_tw{false};
        bool has_bingo{false};
        std::vector<ExampleAcc> examples;
    };

    // 30 possible lanes: [0..14] = Across row 0..14, [15..29] = Down col 0..14
    std::array<LaneAcc, 30> lanes{};
    for (int i = 0; i < 15; ++i) {
        lanes[static_cast<size_t>(i)].dir = Direction::Across;
        lanes[static_cast<size_t>(i)].line = i;
        lanes[static_cast<size_t>(15 + i)].dir = Direction::Down;
        lanes[static_cast<size_t>(15 + i)].line = i;
    }

    for (const Move& m : opp_moves) {
        score_sum += static_cast<float>(m.score);
        if (m.is_pass || m.is_exchange || m.word_len == 0) continue;

        const bool is_b = (m.tiles_placed >= 7);
        if (is_b) ++bingo_hits;
        if (m.score >= 35) ++high_hits;

        const int line_idx = (m.dir == Direction::Down) ? static_cast<int>(m.col) : static_cast<int>(m.row);
        if (line_idx < 0 || line_idx >= 15) continue;
        LaneAcc& acc = lanes[static_cast<size_t>((m.dir == Direction::Down ? 15 : 0) + line_idx)];
        ++acc.count;
        acc.score_sum += static_cast<int>(m.score);
        if (m.score > acc.max_score) acc.max_score = m.score;
        if (is_b) acc.has_bingo = true;
        if (move_hits_open_tw(board, m)) acc.hits_tw = true;

        bool merged = false;
        for (auto& ex : acc.examples) {
            if (same_threat_move(ex.move, m)) {
                ++ex.count;
                merged = true;
                break;
            }
        }
        if (!merged) {
            acc.examples.push_back({m, 1, is_b});
        }
    }

    agg.bingo_prob = static_cast<float>(bingo_hits) * inv_k;
    agg.high_score_prob = static_cast<float>(high_hits) * inv_k;
    agg.avg_score = score_sum * inv_k;

    std::vector<const LaneAcc*> active;
    active.reserve(30);
    for (const auto& l : lanes) {
        if (l.count > 0) active.push_back(&l);
    }

    // Rank by expected damage (= total score mass = hit_prob * avg_score * K), tie-break by max_score
    std::sort(active.begin(), active.end(), [](const LaneAcc* a, const LaneAcc* b) {
        if (a->score_sum != b->score_sum) return a->score_sum > b->score_sum;
        if (a->max_score != b->max_score) return a->max_score > b->max_score;
        if (a->dir != b->dir) return static_cast<int>(a->dir) < static_cast<int>(b->dir);
        return a->line < b->line;
    });

    const size_t emit_n = std::min(max_lanes, active.size());
    agg.lanes.reserve(emit_n);
    for (size_t i = 0; i < emit_n; ++i) {
        const LaneAcc& l = *active[i];
        ThreatLane tl{};
        tl.dir = l.dir;
        tl.line = l.line;
        tl.hit_prob = static_cast<float>(l.count) * inv_k;
        tl.avg_score = static_cast<float>(l.score_sum) / static_cast<float>(l.count);
        tl.max_score = l.max_score;
        tl.hits_tw = l.hits_tw;
        tl.has_bingo = l.has_bingo;

        // Sort lane examples: highest score first, tie-break by frequency
        std::vector<ExampleAcc> exs = l.examples;
        std::sort(exs.begin(), exs.end(), [](const ExampleAcc& a, const ExampleAcc& b) {
            if (a.move.score != b.move.score) return a.move.score > b.move.score;
            return a.count > b.count;
        });
        const size_t keep_ex = std::min<size_t>(3, exs.size());
        tl.examples.reserve(keep_ex);
        for (size_t e = 0; e < keep_ex; ++e) {
            tl.examples.push_back({exs[e].move, static_cast<float>(exs[e].count) * inv_k, exs[e].is_bingo});
        }
        agg.lanes.push_back(std::move(tl));
    }

    return agg;
}

}  // namespace

SearchEvaluator::SearchEvaluator(
    const MoveGenerator& movegen,
    const OnnxValueEvaluator& leaf_eval,
    SearchConfig config)
    : movegen_(movegen),
      leaf_eval_(leaf_eval),
      config_(std::move(config)) {}

float SearchEvaluator::evaluate(
    const GameState& state,
    const Move& move,
    const Rack& leave) const {
    return leaf_eval_.evaluate(state, move, leave);
}

[[nodiscard]] inline bool same_move_srch(const Move& a, const Move& b) noexcept {
    return a.row == b.row && a.col == b.col && a.dir == b.dir &&
           a.word_len == b.word_len && a.score == b.score &&
           a.is_pass == b.is_pass && a.is_exchange == b.is_exchange &&
           a.tiles == b.tiles;
}

std::vector<CandidateSearchResult> SearchEvaluator::analyze_moves(
    const GameState& state,
    std::span<const Move> moves,
    std::span<const Move> forced_candidates) const {
    std::vector<CandidateSearchResult> results;
    if (moves.empty()) return results;

    const int mover = state.current_player;
    const int opp = 1 - mover;

    // Locate indices of any forced_candidates inside `moves`
    std::vector<size_t> forced_indices;
    forced_indices.reserve(forced_candidates.size());
    for (const Move& fm : forced_candidates) {
        for (size_t i = 0; i < moves.size(); ++i) {
            if (same_move_srch(moves[i], fm)) {
                if (std::find(forced_indices.begin(), forced_indices.end(), i) == forced_indices.end()) {
                    forced_indices.push_back(i);
                }
                break;
            }
        }
    }

    // Step 1: 1-ply batched neural evaluation & top-M pruning
    std::vector<float> scores_1ply;
    leaf_eval_.evaluate_moves(state, moves, scores_1ply);

    // Phase 7A: Exact perfect-information alpha-beta endgame solver when bag is empty!
    if (state.bag.empty() && config_.use_endgame_solver) {
        EndgameSolver solver(movegen_, config_.endgame);
        const auto solved = solver.solve(state, moves, /*exact_all_top=*/true, forced_candidates);

        // Reconstruct exact opponent rack from strictly observable unseen counts (bag == 0!)
        Rack exact_opp_rack{};
        const auto unseen_eg = state.unseen_counts(mover);
        for (size_t ti = 0; ti <= kBlankIndex; ++ti) {
            for (uint8_t c = 0; c < unseen_eg[ti]; ++c) {
                exact_opp_rack.add(static_cast<uint8_t>(ti));
            }
        }
        std::vector<Move> opp_buf;
        opp_buf.reserve(512);

        results.reserve(solved.candidates.size());
        for (const auto& cand : solved.candidates) {
            float p1 = cand.p_win;
            for (size_t i = 0; i < moves.size(); ++i) {
                if (moves[i].row == cand.move.row && moves[i].col == cand.move.col &&
                    moves[i].dir == cand.move.dir && moves[i].word_len == cand.move.word_len &&
                    moves[i].score == cand.move.score && moves[i].is_pass == cand.move.is_pass &&
                    moves[i].is_exchange == cand.move.is_exchange && moves[i].tiles == cand.move.tiles) {
                    p1 = fast_sigmoid(scores_1ply[i]);
                    break;
                }
            }

            CandidateSearchResult res{};
            res.move = cand.move;
            res.p_win_1ply = p1;
            res.p_win_2ply = cand.p_win;
            res.avg_spread_2ply = static_cast<float>(cand.exact_spread);

            // Populate exact 100% counterplay threats for non-go-out endgame candidates
            if (!cand.is_go_out && !exact_opp_rack.empty()) {
                Board b_after = state.board;
                if (!cand.move.is_pass && !cand.move.is_exchange && cand.move.word_len > 0) {
                    b_after.apply_move(cand.move);
                }
                movegen_.generate_moves(b_after, exact_opp_rack, opp_buf);
                if (!opp_buf.empty()) {
                    const int my_lv_pts = rack_point_sum(state.leave_after_move(mover, cand.move));
                    std::sort(opp_buf.begin(), opp_buf.end(), [&](const Move& a, const Move& b) {
                        const int a_go = (a.tiles_placed == exact_opp_rack.total) ? (2 * my_lv_pts + 200) : 0;
                        const int b_go = (b.tiles_placed == exact_opp_rack.total) ? (2 * my_lv_pts + 200) : 0;
                        return (static_cast<int>(a.score) + a_go) > (static_cast<int>(b.score) + b_go);
                    });
                    res.avg_opp_score = static_cast<float>(opp_buf[0].score);
                    res.opp_bingo_prob = (opp_buf[0].tiles_placed >= 7) ? 1.0f : 0.0f;
                    res.opp_high_score_prob = (opp_buf[0].score >= 35) ? 1.0f : 0.0f;
                    res.threat_worlds = 1;
                    const size_t emit = std::min<size_t>(4, opp_buf.size());
                    res.opp_threats.reserve(emit);
                    for (size_t e = 0; e < emit; ++e) {
                        const Move& om = opp_buf[e];
                        ThreatLane tl{};
                        tl.dir = om.dir;
                        tl.line = (om.dir == Direction::Down) ? static_cast<int>(om.col) : static_cast<int>(om.row);
                        tl.hit_prob = 1.0f;
                        tl.avg_score = static_cast<float>(om.score);
                        tl.max_score = static_cast<int>(om.score);
                        tl.hits_tw = move_hits_open_tw(b_after, om);
                        tl.has_bingo = (om.tiles_placed >= 7);
                        tl.examples.push_back({om, 1.0f, tl.has_bingo});
                        res.opp_threats.push_back(std::move(tl));
                    }
                }
            }
            results.push_back(std::move(res));
        }
        return results;
    }

    // Legacy exact empty-bag winning go-out short-circuit (when endgame solver is disabled)
    if (state.bag.empty()) {
        size_t best_go_out = moves.size();
        float best_val = 50.0f;
        for (size_t i = 0; i < moves.size(); ++i) {
            if (scores_1ply[i] > best_val) {
                best_val = scores_1ply[i];
                best_go_out = i;
            }
        }
        if (best_go_out < moves.size()) {
            CandidateSearchResult go_res{};
            go_res.move = moves[best_go_out];
            go_res.p_win_1ply = 1.0f;
            go_res.p_win_2ply = 1.0f;
            go_res.avg_spread_2ply = (best_val - 100.0f) * 100.0f;
            results.push_back(std::move(go_res));
            return results;
        }
    }

    if (moves.size() == 1) {
        const float p1 = fast_sigmoid(scores_1ply[0]);
        CandidateSearchResult solo{};
        solo.move = moves[0];
        solo.p_win_1ply = p1;
        solo.p_win_2ply = p1;
        results.push_back(std::move(solo));
        return results;
    }

    const int bag_before = state.bag.remaining();

    // Phase 7.5 / 10.5: Multi-Stage Successive Halving Pre-Endgame Engine (1 <= bag <= pre_endgame_bag).
    //   Interactive 3-Stage Mode (`pre_endgame_screen_all == true`):
    //     Stage 0 (Zero-Miss Screen): Evaluates ALL legal moves (up to `pre_endgame_stage0_max_m`)
    //       across K0 fast CRN worlds — no brittle 1-ply geometric blind spots (e.g. VELATE / ALL).
    //     Stage 1 (Medium Filter): Promotes top `pre_endgame_wide_m` survivors to K1 fresh CRN worlds.
    //     Stage 2 (High-Precision Confirmation): Promotes top `pre_endgame_final_m` finalists (+ forced)
    //       to K2 fresh CRN worlds, switching to embedded depth-4 alpha-beta `EndgameSolver` once bag == 0.
    //   Fast Tournament Mode (`pre_endgame_screen_all == false`):
    //     Preserves the lightweight static shortlist (`wide_m == final_m == 16`, K2 == 24) for 500+ g/s sims.
    if (config_.use_pre_endgame && bag_before >= 1 && bag_before <= config_.pre_endgame_bag) {
        const size_t wide_m = std::min<size_t>(
            moves.size(),
            static_cast<size_t>(std::max(config_.top_m, config_.pre_endgame_wide_m)));
        const size_t final_m = std::min<size_t>(
            moves.size(),
            static_cast<size_t>(std::max(1, config_.pre_endgame_final_m)));
        const size_t stage0_cap = static_cast<size_t>(std::max(64, config_.pre_endgame_stage0_max_m));
        const bool run_stage0 = config_.pre_endgame_screen_all && (moves.size() > wide_m);

        std::vector<size_t> stage0_order;
        std::vector<size_t> stage1_order;

        if (run_stage0) {
            if (moves.size() <= stage0_cap) {
                stage0_order.resize(moves.size());
                for (size_t i = 0; i < moves.size(); ++i) stage0_order[i] = i;
            } else {
                // Rare huge blank-rack board (> stage0_cap legal moves): union of all forced moves,
                // stratified exchanges, top ValueMLP_v2, and top SynergyLeave_v2 plays.
                stage0_order.reserve(stage0_cap + forced_indices.size());
                std::vector<uint8_t> picked(moves.size(), 0);
                for (size_t fidx : forced_indices) {
                    if (!picked[fidx]) {
                        picked[fidx] = 1;
                        stage0_order.push_back(fidx);
                    }
                }
                if (bag_before >= kRackCapacity) {
                    for (size_t i = 0; i < moves.size() && stage0_order.size() < stage0_cap; ++i) {
                        if (!picked[i] && moves[i].is_exchange) {
                            picked[i] = 1;
                            stage0_order.push_back(i);
                        }
                    }
                }
                std::vector<size_t> nn_idx(moves.size()), syn_idx(moves.size());
                std::vector<float> syn_val(moves.size(), 0.0f);
                for (size_t i = 0; i < moves.size(); ++i) {
                    nn_idx[i] = syn_idx[i] = i;
                    const Rack lv = state.leave_after_move(mover, moves[i]);
                    syn_val[i] = static_cast<float>(moves[i].score) + SynergyLeaveEvaluator::rack_leave_value(lv);
                }
                std::sort(nn_idx.begin(), nn_idx.end(), [&](size_t a, size_t b) {
                    return scores_1ply[a] > scores_1ply[b];
                });
                std::sort(syn_idx.begin(), syn_idx.end(), [&](size_t a, size_t b) {
                    return syn_val[a] > syn_val[b];
                });
                size_t p_nn = 0, p_syn = 0;
                while (stage0_order.size() < stage0_cap && (p_nn < nn_idx.size() || p_syn < syn_idx.size())) {
                    if (p_nn < nn_idx.size()) {
                        const size_t idx = nn_idx[p_nn++];
                        if (!picked[idx]) {
                            picked[idx] = 1;
                            stage0_order.push_back(idx);
                            if (stage0_order.size() >= stage0_cap) break;
                        }
                    }
                    if (p_syn < syn_idx.size()) {
                        const size_t idx = syn_idx[p_syn++];
                        if (!picked[idx]) {
                            picked[idx] = 1;
                            stage0_order.push_back(idx);
                        }
                    }
                }
            }
        } else if (config_.pre_endgame_screen_all) {
            // Fewer than `wide_m` legal moves total: screen every legal move directly in Stage 1 / Stage 2!
            stage1_order.resize(moves.size());
            for (size_t i = 0; i < moves.size(); ++i) stage1_order[i] = i;
        } else {
            std::vector<size_t> all_idx(moves.size());
            for (size_t i = 0; i < moves.size(); ++i) all_idx[i] = i;
            std::sort(all_idx.begin(), all_idx.end(), [&](size_t a, size_t b) {
                return scores_1ply[a] > scores_1ply[b];
            });

            stage1_order.reserve(wide_m);
            std::vector<uint8_t> picked(moves.size(), 0);

            const size_t exch_quota = (bag_before >= kRackCapacity && wide_m >= 8)
                                          ? ((wide_m >= 40) ? std::min<size_t>(18, wide_m / 3) : 3)
                                          : 0;
            const size_t def_quota = (wide_m >= 10) ? std::min<size_t>(12, wide_m / 4) : 0;
            const size_t nn_quota = (wide_m > exch_quota + def_quota) ? (wide_m - exch_quota - def_quota) : wide_m;

            // Class 1: Top 1-ply ValueMLP moves
            for (size_t idx : all_idx) {
                if (stage1_order.size() >= nn_quota) break;
                picked[idx] = 1;
                stage1_order.push_back(idx);
            }

            // Class 2A: High-tile-dump low-exposure defensive walls (e.g. 4-6 tile non-TW-edge plays like ALLEE)
            const size_t dump_def_quota = def_quota / 2;
            size_t def_added = 0;
            for (size_t idx : all_idx) {
                if (def_added >= dump_def_quota || stage1_order.size() >= wide_m) break;
                if (picked[idx] || moves[idx].is_exchange || moves[idx].tiles_placed < 4) continue;
                if (!touches_open_tw_edge(state.board, moves[idx])) {
                    picked[idx] = 1;
                    stage1_order.push_back(idx);
                    ++def_added;
                }
            }

            // Class 2B: General low-exposure defensive plays (any length, non-TW-edge)
            for (size_t idx : all_idx) {
                if (def_added >= def_quota || stage1_order.size() >= wide_m) break;
                if (picked[idx] || moves[idx].is_exchange) continue;
                if (!touches_open_tw_edge(state.board, moves[idx])) {
                    picked[idx] = 1;
                    stage1_order.push_back(idx);
                    ++def_added;
                }
            }

            // Class 3: Stratified tile exchanges across lengths 1..7
            if (exch_quota > 0) {
                std::array<std::vector<std::pair<float, size_t>>, 8> by_len;
                for (size_t i = 0; i < moves.size(); ++i) {
                    if (picked[i] || !moves[i].is_exchange || moves[i].word_len == 0 || moves[i].word_len > 7) continue;
                    const Rack lv = state.leave_after_move(mover, moves[i]);
                    by_len[moves[i].word_len].emplace_back(SynergyLeaveEvaluator::rack_leave_value(lv), i);
                }
                for (auto& vec : by_len) {
                    std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                constexpr std::array<int, 7> kLenPriority = {5, 4, 3, 2, 6, 7, 1};
                constexpr std::array<size_t, 8> kMaxPerLen = {0, 1, 3, 3, 4, 4, 2, 1};
                size_t exch_added = 0;
                for (size_t pass = 0; pass < 4 && exch_added < exch_quota && stage1_order.size() < wide_m; ++pass) {
                    for (int len : kLenPriority) {
                        if (exch_added >= exch_quota || stage1_order.size() >= wide_m) break;
                        if (pass >= kMaxPerLen[static_cast<size_t>(len)]) continue;
                        const auto& vec = by_len[static_cast<size_t>(len)];
                        if (pass < vec.size()) {
                            const size_t idx = vec[pass].second;
                            if (!picked[idx]) {
                                picked[idx] = 1;
                                stage1_order.push_back(idx);
                                ++exch_added;
                            }
                        }
                    }
                }
            }

            // Backfill remaining slots with next-best 1-ply moves
            for (size_t idx : all_idx) {
                if (stage1_order.size() >= wide_m) break;
                if (!picked[idx]) {
                    picked[idx] = 1;
                    stage1_order.push_back(idx);
                }
            }
            // Always include forced_candidates (e.g. GCG played move or user-pinned move)
            for (size_t fidx : forced_indices) {
                if (!picked[fidx]) {
                    picked[fidx] = 1;
                    stage1_order.push_back(fidx);
                }
            }
        }

        // Build strictly observable unseen tile pool (opponent rack + remaining bag)
        const auto unseen_before = state.unseen_counts(mover);
        const int opp_rack_len = static_cast<int>(state.racks[static_cast<size_t>(opp)].total);
        std::vector<uint8_t> tile_pool;
        tile_pool.reserve(20);
        for (int idx = 0; idx <= kBlankIndex; ++idx) {
            for (uint8_t c = 0; c < unseen_before[static_cast<size_t>(idx)]; ++c) {
                tile_pool.push_back(static_cast<uint8_t>(idx));
            }
        }
        const int unseen_total = static_cast<int>(tile_pool.size());
        const int draw_opp_n = std::min(opp_rack_len, unseen_total);
        const int sim_bag_len = std::max(0, unseen_total - draw_opp_n);

        struct PeWorld {
            Rack opp_rack{};
            std::array<uint8_t, 16> bag{};
            int bag_len{0};
        };

        auto sample_worlds = [&](int num_k, uint64_t seed_val) {
            std::vector<PeWorld> worlds(static_cast<size_t>(num_k));
            if (config_.use_bayesian_inference) {
                BayesianConfig bcfg = config_.bayesian;
                bcfg.threads = config_.search_threads;
                bcfg.max_pool = std::clamp(std::max(bcfg.max_pool, num_k * 2), 64, 512);
                const auto belief = BayesianRackSampler(movegen_, bcfg).sample_worlds(state, num_k, seed_val);
                const size_t n_avail = belief.worlds.size();
                for (int k = 0; k < num_k; ++k) {
                    const auto& bw = belief.worlds[static_cast<size_t>(k) % n_avail];
                    PeWorld& w = worlds[static_cast<size_t>(k)];
                    w.opp_rack = bw.opp_rack;
                    w.bag_len = std::min(bw.bag_len, 16);
                    for (int i = 0; i < w.bag_len; ++i) w.bag[static_cast<size_t>(i)] = bw.bag[static_cast<size_t>(i)];
                }
                // Permute systematic-resampled worlds so disjoint stage slices are well-mixed
                std::mt19937_64 perm_rng(seed_val ^ 0x9E3779B97F4A7C15ULL);
                std::shuffle(worlds.begin(), worlds.end(), perm_rng);
                return worlds;
            }
            std::mt19937_64 rng(seed_val);
            std::vector<uint8_t> scratch = tile_pool;
            for (int k = 0; k < num_k; ++k) {
                std::shuffle(scratch.begin(), scratch.end(), rng);
                PeWorld& w = worlds[static_cast<size_t>(k)];
                for (int i = 0; i < draw_opp_n; ++i) w.opp_rack.add(scratch[static_cast<size_t>(i)]);
                w.bag_len = std::min(sim_bag_len, 16);
                for (int i = 0; i < w.bag_len; ++i) {
                    w.bag[static_cast<size_t>(i)] = scratch[static_cast<size_t>(draw_opp_n + i)];
                }
            }
            return worlds;
        };

        const uint64_t base_hash = config_.rng_seed ^ hash_state(state, mover);
        const int my_score_before = state.scores[static_cast<size_t>(mover)];
        const int opp_score_before = state.scores[static_cast<size_t>(opp)];
        EndgameSolver embedded_solver(movegen_, config_.endgame);

        auto run_pe_stage = [&](
                                const std::vector<size_t>& cand_indices,
                                const std::vector<PeWorld>& worlds,
                                uint64_t stage_seed,
                                bool use_embedded_ab,
                                bool record_threats = false) {
            const size_t n_cands = cand_indices.size();
            const int n_k = static_cast<int>(worlds.size());
            std::vector<CandidateSearchResult> stage_res(n_cands);

            auto eval_one = [&](size_t ci, std::vector<Move>& move_buf, EmbeddedEndgameWorkspace& eg_ws) {
                const size_t move_idx = cand_indices[ci];
                const Move& cand = moves[move_idx];
                const Rack mover_leave = state.leave_after_move(mover, cand);
                const bool is_exch = cand.is_exchange && cand.word_len > 0;
                const int score_after_m = my_score_before + static_cast<int>(cand.score);

                Board board_after_m = state.board;
                if (!cand.is_pass && !cand.is_exchange && cand.word_len > 0) {
                    board_after_m.apply_move(cand);
                }
                const PreparedBoard prep = movegen_.prepare_board(board_after_m);

                float sum_win = 0.0f;
                float sum_spread = 0.0f;
                float sum_opp_p2 = 0.0f;
                std::vector<Move> opp_p2_moves;
                if (record_threats) opp_p2_moves.reserve(static_cast<size_t>(n_k));

                for (int k = 0; k < n_k; ++k) {
                    const PeWorld& w = worlds[static_cast<size_t>(k)];
                    Board b = board_after_m;
                    std::array<Rack, 2> racks{};
                    racks[static_cast<size_t>(mover)] = mover_leave;
                    racks[static_cast<size_t>(opp)] = w.opp_rack;
                    std::array<int, 2> scores{};
                    scores[static_cast<size_t>(mover)] = score_after_m;
                    scores[static_cast<size_t>(opp)] = opp_score_before;

                    std::array<uint8_t, 16> bag = w.bag;
                    int bag_pos = 0;
                    const int bag_len = w.bag_len;
                    uint64_t prng = stage_seed ^ (static_cast<uint64_t>(k + 1) * 0x9E3779B97F4A7C15ULL);

                    if (is_exch && (bag_len - bag_pos) >= kRackCapacity) {
                        const int n_exch = std::min<int>(cand.word_len, bag_len - bag_pos);
                        for (int d = 0; d < n_exch; ++d) {
                            racks[static_cast<size_t>(mover)].add(bag[static_cast<size_t>(bag_pos + d)]);
                            bag[static_cast<size_t>(bag_pos + d)] = cand.tiles[static_cast<size_t>(d)];
                        }
                        const int rem = bag_len - bag_pos;
                        for (int i = rem - 1; i > 0; --i) {
                            const int j = static_cast<int>(splitmix64(prng) % static_cast<uint64_t>(i + 1));
                            std::swap(bag[static_cast<size_t>(bag_pos + i)], bag[static_cast<size_t>(bag_pos + j)]);
                        }
                    } else if (!cand.is_pass && !cand.is_exchange && cand.word_len > 0) {
                        while (racks[static_cast<size_t>(mover)].total < kRackCapacity && bag_pos < bag_len) {
                            racks[static_cast<size_t>(mover)].add(bag[static_cast<size_t>(bag_pos++)]);
                        }
                    }

                    int consec_passes = (cand.is_pass || is_exch) ? (state.consecutive_passes + 1) : 0;
                    int cur = opp;
                    bool finalized = false;
                    int final_spread = 0;

                    for (int ply = 2; ply <= 20; ++ply) {
                        const int bag_rem = bag_len - bag_pos;
                        const int other = 1 - cur;

                        if (consec_passes >= 6 || (bag_rem == 0 && consec_passes >= 2)) {
                            scores[0] -= rack_point_sum(racks[0]);
                            scores[1] -= rack_point_sum(racks[1]);
                            final_spread = scores[static_cast<size_t>(mover)] - scores[static_cast<size_t>(opp)];
                            finalized = true;
                            break;
                        }

                        // Exact depth-4 alpha-beta handoff inside Stage-2 once the bag is empty AND
                        // racks have compacted to <= 7 total tiles (so depth 4 reaches exact game_over
                        // without premature depth-2 pass-out truncation on 5v5 empty-bag boards!).
                        const int total_rack_tiles =
                            static_cast<int>(racks[0].total) + static_cast<int>(racks[1].total);
                        if (use_embedded_ab && bag_rem == 0 && total_rack_tiles <= 7) {
                            const int cur_sp = scores[static_cast<size_t>(cur)] - scores[static_cast<size_t>(other)];
                            const int exact_sp = embedded_solver.solve_embedded_spread(
                                b,
                                racks[static_cast<size_t>(cur)],
                                racks[static_cast<size_t>(other)],
                                cur_sp,
                                consec_passes,
                                eg_ws,
                                /*max_depth=*/4,
                                config_.pre_endgame_ab_nodes,
                                /*beam=*/6);
                            final_spread = (cur == mover) ? exact_sp : -exact_sp;
                            finalized = true;
                            break;
                        }

                        if (ply == 2) {
                            movegen_.generate_moves_prepared(prep, racks[static_cast<size_t>(cur)], move_buf);
                        } else {
                            movegen_.generate_moves(b, racks[static_cast<size_t>(cur)], move_buf);
                        }
                        if (bag_rem >= kRackCapacity) {
                            MoveGenerator::generate_exchanges(racks[static_cast<size_t>(cur)], move_buf);
                        }

                        const int opp_pts = rack_point_sum(racks[static_cast<size_t>(other)]);
                        const int cur_sp = scores[static_cast<size_t>(cur)] - scores[static_cast<size_t>(other)];
                        const OppReply rep = pick_playout_move(
                            b, racks[static_cast<size_t>(cur)], move_buf, bag_rem, opp_pts, cur_sp);

                        if (ply == 2) {
                            sum_opp_p2 += static_cast<float>(rep.move.score);
                            if (record_threats) opp_p2_moves.push_back(rep.move);
                        }

                        if (rep.move.is_exchange && rep.move.word_len > 0 && bag_rem >= kRackCapacity) {
                            ++consec_passes;
                            racks[static_cast<size_t>(cur)] = rep.leave;
                            const int n_ex = std::min<int>(rep.move.word_len, bag_rem);
                            for (int d = 0; d < n_ex; ++d) {
                                racks[static_cast<size_t>(cur)].add(bag[static_cast<size_t>(bag_pos + d)]);
                                bag[static_cast<size_t>(bag_pos + d)] = rep.move.tiles[static_cast<size_t>(d)];
                            }
                            for (int i = bag_rem - 1; i > 0; --i) {
                                const int j = static_cast<int>(splitmix64(prng) % static_cast<uint64_t>(i + 1));
                                std::swap(bag[static_cast<size_t>(bag_pos + i)], bag[static_cast<size_t>(bag_pos + j)]);
                            }
                        } else if (rep.move.is_pass || rep.move.word_len == 0) {
                            ++consec_passes;
                        } else {
                            consec_passes = 0;
                            racks[static_cast<size_t>(cur)] = rep.leave;
                            scores[static_cast<size_t>(cur)] += b.apply_move(rep.move);
                            while (racks[static_cast<size_t>(cur)].total < kRackCapacity && bag_pos < bag_len) {
                                racks[static_cast<size_t>(cur)].add(bag[static_cast<size_t>(bag_pos++)]);
                            }
                            if (bag_pos >= bag_len && racks[static_cast<size_t>(cur)].empty()) {
                                scores[static_cast<size_t>(cur)] += 2 * rack_point_sum(racks[static_cast<size_t>(other)]);
                                final_spread = scores[static_cast<size_t>(mover)] - scores[static_cast<size_t>(opp)];
                                finalized = true;
                                break;
                            }
                        }

                        cur = other;
                    }

                    if (!finalized) {
                        scores[0] -= rack_point_sum(racks[0]);
                        scores[1] -= rack_point_sum(racks[1]);
                        final_spread = scores[static_cast<size_t>(mover)] - scores[static_cast<size_t>(opp)];
                    }

                    sum_spread += static_cast<float>(final_spread);
                    sum_win += (final_spread > 0) ? 1.0f : (final_spread == 0 ? 0.5f : 0.0f);
                }

                const float inv_k = 1.0f / static_cast<float>(n_k);
                CandidateSearchResult res{};
                res.move = cand;
                res.p_win_1ply = fast_sigmoid(scores_1ply[move_idx]);
                res.p_win_2ply = sum_win * inv_k;
                res.avg_opp_score = sum_opp_p2 * inv_k;
                res.avg_spread_2ply = sum_spread * inv_k;
                if (record_threats && !opp_p2_moves.empty()) {
                    auto agg = summarize_threat_lanes(board_after_m, opp_p2_moves, /*max_lanes=*/5);
                    res.opp_bingo_prob = agg.bingo_prob;
                    res.opp_high_score_prob = agg.high_score_prob;
                    res.threat_worlds = static_cast<int>(opp_p2_moves.size());
                    res.opp_threats = std::move(agg.lanes);
                }
                stage_res[ci] = std::move(res);
            };

            const int n_threads = std::min<int>(std::max(1, config_.search_threads), static_cast<int>(n_cands));
            if (n_threads <= 1) {
                thread_local std::vector<Move> pe_buf;
                thread_local EmbeddedEndgameWorkspace eg_ws;
                if (pe_buf.capacity() < 1024) pe_buf.reserve(1024);
                for (size_t ci = 0; ci < n_cands; ++ci) eval_one(ci, pe_buf, eg_ws);
            } else {
                std::atomic<size_t> next_ci{0};
                std::vector<std::thread> workers;
                workers.reserve(static_cast<size_t>(n_threads));
                for (int t = 0; t < n_threads; ++t) {
                    workers.emplace_back([&]() {
                        std::vector<Move> local_buf;
                        EmbeddedEndgameWorkspace local_eg_ws;
                        local_buf.reserve(1024);
                        while (true) {
                            const size_t ci = next_ci.fetch_add(1, std::memory_order_relaxed);
                            if (ci >= n_cands) break;
                            eval_one(ci, local_buf, local_eg_ws);
                        }
                    });
                }
                for (auto& w : workers) w.join();
            }

            return stage_res;
        };

        const bool use_seq_halving = config_.pre_endgame_screen_all && (moves.size() > final_m);
        const int k2 = std::max(config_.num_samples, config_.pre_endgame_stage2_samples);

        // Soft-win screening metric for early small-K pruning: light spread tie-break
        // (<= 0.12) cuts binary quantization noise without penalizing lower-spread
        // high-win-rate plays like EATEN (leave LL).
        auto rank_stage_soft = [](const std::vector<CandidateSearchResult>& res, float spread_blend) {
            std::vector<size_t> idx(res.size());
            for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
            auto score_of = [&](size_t i) noexcept {
                const float soft = fast_sigmoid(res[i].avg_spread_2ply / 28.0f);
                return (1.0f - spread_blend) * res[i].p_win_2ply + spread_blend * soft;
            };
            std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
                const float sa = score_of(a);
                const float sb = score_of(b);
                if (std::abs(sa - sb) > 1e-6f) return sa > sb;
                return res[a].avg_spread_2ply > res[b].avg_spread_2ply;
            });
            return idx;
        };

        std::vector<size_t> stage2_order;
        std::vector<PeWorld> worlds_s2;

        if (use_seq_halving) {
            // Cumulative Sequential Halving (Karnin et al. 2013):
            //   Instead of one steep 317->40 cut on K=10 (which can drop #3-#5 moves via
            //   multiple-testing noise), gently halve survivors across 3 cumulative rounds
            //   (e.g. all@8 -> 120@20 -> 44@44 -> final_m@K2+αβ), accumulating every world
            //   so zero playouts are wasted, while keeping Stage-2 K2 completely disjoint/unbiased!
            struct HalvingRound {
                int add_k;
                size_t keep_m;
                float spread_blend;
            };
            const std::vector<size_t>& initial_pool = run_stage0 ? stage0_order : stage1_order;
            const size_t n0 = initial_pool.size();
            const size_t r1_keep = std::max(final_m, std::min<size_t>(120, std::max<size_t>(wide_m, n0 / 3)));
            const size_t r2_keep = std::max(final_m, std::min<size_t>(wide_m, r1_keep));

            std::vector<HalvingRound> rounds;
            if (n0 > r1_keep) {
                rounds.push_back({std::max(6, config_.pre_endgame_stage0_samples), r1_keep, 0.12f});
            }
            if (std::min(n0, r1_keep) > r2_keep) {
                rounds.push_back({12, r2_keep, 0.08f});
            }
            if (std::min(n0, r2_keep) > final_m) {
                rounds.push_back({std::max(16, config_.pre_endgame_stage1_samples), final_m, 0.05f});
            }

            int pre_k_total = 0;
            for (const auto& rd : rounds) pre_k_total += rd.add_k;

            // Single Bayesian SIR pass across all halving rounds + Stage 2, then disjoint slices!
            const auto all_worlds = sample_worlds(pre_k_total + k2, base_hash);
            size_t world_off = 0;
            auto take_worlds = [&](int n) {
                std::vector<PeWorld> slice(
                    all_worlds.begin() + static_cast<ptrdiff_t>(world_off),
                    all_worlds.begin() + static_cast<ptrdiff_t>(world_off + static_cast<size_t>(n)));
                world_off += static_cast<size_t>(n);
                return slice;
            };

            std::vector<size_t> active = initial_pool;
            std::vector<double> cum_win(moves.size(), 0.0);
            std::vector<double> cum_spread(moves.size(), 0.0);
            std::vector<double> cum_opp(moves.size(), 0.0);
            std::vector<int> cum_k(moves.size(), 0);

            for (size_t ri = 0; ri < rounds.size(); ++ri) {
                const auto& rd = rounds[ri];
                const auto w_slice = take_worlds(rd.add_k);
                const uint64_t r_seed = base_hash ^ (0x3C6EF372FE94F82BULL * static_cast<uint64_t>(ri + 1));
                const auto r_res = run_pe_stage(active, w_slice, r_seed, /*use_embedded_ab=*/false);

                std::vector<CandidateSearchResult> cum_res(active.size());
                for (size_t i = 0; i < active.size(); ++i) {
                    const size_t m_idx = active[i];
                    cum_win[m_idx] += static_cast<double>(r_res[i].p_win_2ply) * static_cast<double>(rd.add_k);
                    cum_spread[m_idx] += static_cast<double>(r_res[i].avg_spread_2ply) * static_cast<double>(rd.add_k);
                    cum_opp[m_idx] += static_cast<double>(r_res[i].avg_opp_score) * static_cast<double>(rd.add_k);
                    cum_k[m_idx] += rd.add_k;
                    const float inv = 1.0f / static_cast<float>(cum_k[m_idx]);
                    CandidateSearchResult c{};
                    c.move = r_res[i].move;
                    c.p_win_1ply = r_res[i].p_win_1ply;
                    c.p_win_2ply = static_cast<float>(cum_win[m_idx]) * inv;
                    c.avg_opp_score = static_cast<float>(cum_opp[m_idx]) * inv;
                    c.avg_spread_2ply = static_cast<float>(cum_spread[m_idx]) * inv;
                    cum_res[i] = std::move(c);
                }

                const auto r_rank = rank_stage_soft(cum_res, rd.spread_blend);
                const size_t keep = std::min(rd.keep_m, active.size());
                std::vector<size_t> next_active;
                next_active.reserve(keep + 3);
                size_t exch_kept = 0;
                for (size_t r = 0; r < keep; ++r) {
                    const size_t m_idx = active[r_rank[r]];
                    if (moves[m_idx].is_exchange) ++exch_kept;
                    next_active.push_back(m_idx);
                }
                // Preserve competitive exchange(s) through each halving cut
                const size_t min_exch = (ri + 1 == rounds.size()) ? 1 : 3;
                const float exch_margin = (ri + 1 == rounds.size()) ? 0.15f : 0.20f;
                if (bag_before >= kRackCapacity && exch_kept < min_exch && keep < r_rank.size()) {
                    const float cutoff_p = cum_res[r_rank[keep - 1]].p_win_2ply;
                    for (size_t r = keep; r < r_rank.size() && exch_kept < min_exch; ++r) {
                        const size_t pos = r_rank[r];
                        const size_t m_idx = active[pos];
                        if (moves[m_idx].is_exchange && cum_res[pos].p_win_2ply >= cutoff_p - exch_margin) {
                            next_active.push_back(m_idx);
                            ++exch_kept;
                        }
                    }
                }
                active = std::move(next_active);
            }

            stage2_order = std::move(active);
            worlds_s2 = take_worlds(k2);
        } else {
            // Fast tournament 2-stage / single-stage path (untouched speed & Elo)
            const bool will_run_stage1 = (stage1_order.size() > final_m);
            const int k1 = will_run_stage1 ? std::max(4, config_.pre_endgame_stage1_samples) : 0;
            const auto all_worlds = sample_worlds(k1 + k2, base_hash);
            size_t world_off = 0;
            auto take_worlds = [&](int n) {
                std::vector<PeWorld> slice(
                    all_worlds.begin() + static_cast<ptrdiff_t>(world_off),
                    all_worlds.begin() + static_cast<ptrdiff_t>(world_off + static_cast<size_t>(n)));
                world_off += static_cast<size_t>(n);
                return slice;
            };

            if (will_run_stage1) {
                const auto worlds_s1 = take_worlds(k1);
                const auto s1_res = run_pe_stage(stage1_order, worlds_s1, base_hash, /*use_embedded_ab=*/false);
                const auto s1_rank = rank_stage_soft(s1_res, 0.10f);

                stage2_order.reserve(final_m + 1 + forced_indices.size());
                bool has_exch_finalist = false;
                for (size_t r = 0; r < final_m; ++r) {
                    const size_t m_idx = stage1_order[s1_rank[r]];
                    if (moves[m_idx].is_exchange) has_exch_finalist = true;
                    stage2_order.push_back(m_idx);
                }
                if (!has_exch_finalist && bag_before >= kRackCapacity) {
                    const float cutoff_p = s1_res[s1_rank[final_m - 1]].p_win_2ply;
                    for (size_t r = final_m; r < s1_rank.size(); ++r) {
                        const size_t s1_pos = s1_rank[r];
                        const size_t m_idx = stage1_order[s1_pos];
                        if (moves[m_idx].is_exchange) {
                            if (s1_res[s1_pos].p_win_2ply >= cutoff_p - 0.15f) {
                                stage2_order.push_back(m_idx);
                            }
                            break;
                        }
                    }
                }
            } else {
                stage2_order = stage1_order;
            }
            worlds_s2 = take_worlds(k2);
        }

        // Always promote forced_candidates into Stage-2 high-precision CRN!
        for (size_t fidx : forced_indices) {
            if (std::find(stage2_order.begin(), stage2_order.end(), fidx) == stage2_order.end()) {
                stage2_order.push_back(fidx);
            }
        }

        // Stage 2: High-precision CRN evaluation on fresh worlds with embedded bag-0 alpha-beta!
        const uint64_t stage2_seed = base_hash ^ 0xA5A5A5A55A5A5A5AULL;
        results = run_pe_stage(stage2_order, worlds_s2, stage2_seed, config_.pre_endgame_embedded_ab, /*record_threats=*/true);

        std::sort(
            results.begin(),
            results.end(),
            [](const CandidateSearchResult& a, const CandidateSearchResult& b) {
                if (std::abs(a.p_win_2ply - b.p_win_2ply) > 1e-6f) {
                    return a.p_win_2ply > b.p_win_2ply;
                }
                return a.avg_spread_2ply > b.avg_spread_2ply;
            });
        return results;
    }

    const size_t m_count = std::min<size_t>(static_cast<size_t>(std::max(1, config_.top_m)), moves.size());
    std::vector<size_t> order(moves.size());
    for (size_t i = 0; i < moves.size(); ++i) order[i] = i;

    std::partial_sort(
        order.begin(),
        order.begin() + static_cast<ptrdiff_t>(m_count),
        order.end(),
        [&](size_t a, size_t b) { return scores_1ply[a] > scores_1ply[b]; });
    order.resize(m_count);

    // Always append any forced_candidates not already inside top-M!
    for (size_t fidx : forced_indices) {
        if (std::find(order.begin(), order.end(), fidx) == order.end()) {
            order.push_back(fidx);
        }
    }
    const size_t eval_m = order.size();

    // Step 2: Determinize K shared opponent racks from strictly observable `unseen_counts` (CRN!)
    const auto unseen_before = state.unseen_counts(mover);
    const int opp_rack_len = static_cast<int>(state.racks[static_cast<size_t>(opp)].total);

    std::vector<uint8_t> tile_pool;
    tile_pool.reserve(100);
    for (int idx = 0; idx <= kBlankIndex; ++idx) {
        const uint8_t cnt = unseen_before[static_cast<size_t>(idx)];
        for (uint8_t c = 0; c < cnt; ++c) {
            tile_pool.push_back(static_cast<uint8_t>(idx));
        }
    }
    const int unseen_total = static_cast<int>(tile_pool.size());

    // When bag is empty, unseen_counts IS opponent's exact rack -> exact K=1 minimax!
    const int effective_k = (bag_before == 0 || opp_rack_len >= unseen_total)
                                ? 1
                                : std::max(1, config_.num_samples);

    std::vector<Rack> opp_racks(static_cast<size_t>(effective_k));
    std::vector<float> opp_initial_lv(static_cast<size_t>(effective_k), 0.0f);
    // Common Random Numbers draw buffer for mover's refill before ply-3 (up to 7 tiles per world)
    std::vector<std::array<uint8_t, kRackCapacity>> mover_draws(static_cast<size_t>(effective_k));
    std::vector<int> mover_draw_avail(static_cast<size_t>(effective_k), 0);

    if (effective_k == 1 && (bag_before == 0 || opp_rack_len >= unseen_total)) {
        for (uint8_t t : tile_pool) opp_racks[0].add(t);
        opp_initial_lv[0] = SynergyLeaveEvaluator::rack_leave_value(opp_racks[0]);
    } else if (config_.use_bayesian_inference) {
        BayesianConfig bcfg = config_.bayesian;
        bcfg.threads = config_.search_threads;
        const auto belief = BayesianRackSampler(movegen_, bcfg)
                                .sample_worlds(state, effective_k, config_.rng_seed ^ hash_state(state, mover));
        const size_t n_avail = belief.worlds.size();
        for (int k = 0; k < effective_k; ++k) {
            const auto& bw = belief.worlds[static_cast<size_t>(k) % n_avail];
            opp_racks[static_cast<size_t>(k)] = bw.opp_rack;
            opp_initial_lv[static_cast<size_t>(k)] = SynergyLeaveEvaluator::rack_leave_value(bw.opp_rack);
            const int draw_mover_n = std::min(kRackCapacity, bw.bag_len);
            mover_draw_avail[static_cast<size_t>(k)] = draw_mover_n;
            for (int d = 0; d < draw_mover_n; ++d) {
                mover_draws[static_cast<size_t>(k)][static_cast<size_t>(d)] = bw.bag[static_cast<size_t>(d)];
            }
        }
    } else {
        std::mt19937_64 rng(config_.rng_seed ^ hash_state(state, mover));
        std::vector<uint8_t> scratch = tile_pool;
        for (int k = 0; k < effective_k; ++k) {
            Rack r;
            const int draw_opp_n = std::min(opp_rack_len, unseen_total);
            const int draw_mover_n = std::min(kRackCapacity, std::max(0, unseen_total - draw_opp_n));
            const int total_pick = draw_opp_n + draw_mover_n;
            for (int d = 0; d < total_pick; ++d) {
                std::uniform_int_distribution<int> dist(d, unseen_total - 1);
                const int pick = dist(rng);
                std::swap(scratch[static_cast<size_t>(d)], scratch[static_cast<size_t>(pick)]);
                if (d < draw_opp_n) {
                    r.add(scratch[static_cast<size_t>(d)]);
                } else {
                    mover_draws[static_cast<size_t>(k)][static_cast<size_t>(d - draw_opp_n)] =
                        scratch[static_cast<size_t>(d)];
                }
            }
            opp_racks[static_cast<size_t>(k)] = r;
            opp_initial_lv[static_cast<size_t>(k)] = SynergyLeaveEvaluator::rack_leave_value(r);
            mover_draw_avail[static_cast<size_t>(k)] = draw_mover_n;
        }
    }

    // Step 3: Simulate opponent counter-play (and optional ply-3 mover counter-reply!) for all M x K pairs.
    // Precompute each candidate's PreparedBoard once, then work-steal across flattened (ci, k) slots
    // with Longest-Processing-Time-first ordering (blank-holding leaves first!) so a single candidate
    // keeping ?? into ply 3 (e.g. HA leaving EEN??) is split across all cores instead of straggling on 1!
    const bool use_3ply = (config_.plies >= 3);
    const size_t total_slots = eval_m * static_cast<size_t>(effective_k);
    std::vector<float> leaf_feats(total_slots * kScalarFeatureDim, 0.0f);
    std::vector<uint8_t> is_terminal(total_slots, 0);
    std::vector<float> terminal_pwin(total_slots, 0.5f);
    std::vector<float> terminal_spread(total_slots, 0.0f);
    std::vector<float> slot_opp_score(total_slots, 0.0f);
    std::vector<Move> slot_opp_move(total_slots);

    const int my_score_before = state.scores[static_cast<size_t>(mover)];
    const int opp_score_before = state.scores[static_cast<size_t>(opp)];
    const float turn_after_2ply = static_cast<float>(std::min(state.turn + 2, 255)) / 30.0f;

    struct CandContext {
        Move cand{};
        Rack mover_leave{};
        int mover_leave_pts{0};
        int score_after_m{0};
        bool is_exch{false};
        bool already_went_out{false};
        Board board_after_m{};
        PreparedBoard prep{};
        int open_tw_after_m{0};
        int drawn_m{0};
        int bag_after_m{0};
        std::array<float, kScalarFeatureDim> feat_tpl{};
        float tempo_adj{0.0f};
    };

    std::vector<CandContext> cand_ctx(eval_m);
    for (size_t ci = 0; ci < eval_m; ++ci) {
        CandContext& ctx = cand_ctx[ci];
        ctx.cand = moves[order[ci]];
        ctx.mover_leave = state.leave_after_move(mover, ctx.cand);
        ctx.mover_leave_pts = rack_point_sum(ctx.mover_leave);
        ctx.score_after_m = my_score_before + static_cast<int>(ctx.cand.score);
        ctx.is_exch = ctx.cand.is_exchange && ctx.cand.word_len > 0;
        ctx.board_after_m = state.board;
        if (!ctx.cand.is_pass && !ctx.cand.is_exchange && ctx.cand.word_len > 0) {
            ctx.board_after_m.apply_move(ctx.cand);
        }

        if (bag_before == 0 && !ctx.is_exch && ctx.mover_leave.empty()) {
            ctx.already_went_out = true;
            const int final_spread = ctx.score_after_m - opp_score_before + 2 * rack_point_sum(opp_racks[0]);
            const float pw = (final_spread > 0) ? 1.0f : (final_spread == 0 ? 0.5f : 0.0f);
            for (int k = 0; k < effective_k; ++k) {
                const size_t slot = ci * static_cast<size_t>(effective_k) + static_cast<size_t>(k);
                is_terminal[slot] = 1;
                terminal_pwin[slot] = pw;
                terminal_spread[slot] = static_cast<float>(final_spread);
            }
            continue;
        }

        ctx.prep = movegen_.prepare_board(ctx.board_after_m);
        ctx.open_tw_after_m = count_open_tw(ctx.board_after_m);
        ctx.drawn_m = (ctx.cand.is_pass || ctx.cand.word_len == 0)
                          ? 0
                          : (ctx.is_exch ? static_cast<int>(ctx.cand.word_len)
                                         : std::min(bag_before, kRackCapacity - static_cast<int>(ctx.mover_leave.total)));
        ctx.bag_after_m = ctx.is_exch ? bag_before : (bag_before - ctx.drawn_m);
        fill_mover_leave_slice(ctx.mover_leave, ctx.feat_tpl);
        ctx.feat_tpl[56] = turn_after_2ply;
        ctx.tempo_adj = (ctx.bag_after_m > 0) ? config_.tempo_offset : (0.5f * config_.tempo_offset);
    }

    auto process_slot = [&](size_t ci, int k, std::vector<Move>& opp_move_buf, std::vector<Move>& p3_move_buf) {
        const CandContext& ctx = cand_ctx[ci];
        if (ctx.already_went_out) return;

        const size_t slot = ci * static_cast<size_t>(effective_k) + static_cast<size_t>(k);
        movegen_.generate_moves_prepared(ctx.prep, opp_racks[static_cast<size_t>(k)], opp_move_buf);
        if (ctx.bag_after_m >= kRackCapacity) {
            MoveGenerator::generate_exchanges(opp_racks[static_cast<size_t>(k)], opp_move_buf);
        }

        const OppReply reply = pick_opponent_reply(
            ctx.board_after_m, opp_racks[static_cast<size_t>(k)], opp_move_buf, ctx.bag_after_m, ctx.mover_leave_pts);

        slot_opp_score[slot] = static_cast<float>(reply.move.score);
        slot_opp_move[slot] = reply.move;

        // Exact terminal check: opponent went out on reply!
        if (reply.went_out) {
            const int final_spread =
                ctx.score_after_m - (opp_score_before + static_cast<int>(reply.move.score) + 2 * ctx.mover_leave_pts);
            is_terminal[slot] = 1;
            terminal_pwin[slot] = (final_spread > 0) ? 1.0f : (final_spread == 0 ? 0.5f : 0.0f);
            terminal_spread[slot] = static_cast<float>(final_spread);
            return;
        }

        // Track tiles placed by opponent & open TW squares after opponent's reply
        auto unseen_after = unseen_before;
        int opp_placed_count = 0;
        int open_tw_after_both = ctx.open_tw_after_m;

        if (!reply.move.is_pass && !reply.move.is_exchange && reply.move.word_len > 0) {
            const int dr = (reply.move.dir == Direction::Down) ? 1 : 0;
            const int dc = (reply.move.dir == Direction::Across) ? 1 : 0;
            for (uint8_t i = 0; i < reply.move.word_len; ++i) {
                const int r = static_cast<int>(reply.move.row) + static_cast<int>(i) * dr;
                const int c = static_cast<int>(reply.move.col) + static_cast<int>(i) * dc;
                if (is_empty(ctx.board_after_m.at(r, c))) {
                    const Tile placed = reply.move.tiles[i];
                    const size_t tidx = is_blank_tile(placed)
                                            ? static_cast<size_t>(kBlankIndex)
                                            : static_cast<size_t>(tile_letter_idx(placed));
                    if (unseen_after[tidx] > 0) --unseen_after[tidx];
                    ++opp_placed_count;
                    if (kBonusGrid[static_cast<size_t>(r)][static_cast<size_t>(c)] == Bonus::TW) {
                        --open_tw_after_both;
                    }
                }
            }
        }

        const int unseen_rem = std::max(0, unseen_total - opp_placed_count);
        const int drawn_opp = std::min(ctx.bag_after_m, opp_placed_count);
        const int bag_after_both = ctx.bag_after_m - drawn_opp;

        float* dst = leaf_feats.data() + slot * kScalarFeatureDim;

        if (!use_3ply) {
            // --- 2-Ply Leaf Evaluation (mover -> opp) ---
            std::copy(ctx.feat_tpl.begin(), ctx.feat_tpl.end(), dst);

            auto unseen_2ply = unseen_after;
            for (size_t i = 0; i < kAlphabetSize + 1; ++i) {
                dst[27 + i] = static_cast<float>(unseen_after[i]) * kInvInitialTileCounts[i];
            }
            if (ctx.is_exch) {
                for (uint8_t j = 0; j < ctx.cand.word_len; ++j) {
                    const uint8_t tidx = ctx.cand.tiles[j];
                    if (tidx <= kBlankIndex) {
                        dst[27 + tidx] += kInvInitialTileCounts[tidx];
                        ++unseen_2ply[tidx];
                    }
                }
            }

            const float opp_leave_delta =
                config_.opp_leave_weight * (reply.leave_val - opp_initial_lv[static_cast<size_t>(k)]);
            const float opp_counterplay_delta =
                config_.opp_reply_weight * (static_cast<float>(reply.move.score) - ctx.tempo_adj);
            const float effective_score_diff =
                static_cast<float>(ctx.score_after_m - opp_score_before) -
                opp_counterplay_delta - opp_leave_delta;

            dst[54] = effective_score_diff / 100.0f;
            dst[55] = static_cast<float>(ctx.bag_after_m) / 86.0f;
            write_extended_leaf_features(ctx.board_after_m, &reply.move, ctx.mover_leave, unseen_2ply, ctx.bag_after_m, dst);
        } else {
            // --- 3-Ply Rollout (mover -> opp -> mover's refilled counter-reply!) ---
            Board board_after_opp = ctx.board_after_m;
            if (!reply.move.is_pass && !reply.move.is_exchange && reply.move.word_len > 0) {
                board_after_opp.apply_move(reply.move);
            }

            // Refill mover's rack using the CRN draw from sim_bag[k]
            Rack mover_rack_p3 = ctx.mover_leave;
            const int actual_draw_m = std::min(ctx.drawn_m, mover_draw_avail[static_cast<size_t>(k)]);
            int unseen_rem_p3 = unseen_rem;
            for (int d = 0; d < actual_draw_m; ++d) {
                const uint8_t t = mover_draws[static_cast<size_t>(k)][static_cast<size_t>(d)];
                mover_rack_p3.add(t);
                if (unseen_after[t] > 0) {
                    --unseen_after[t];
                    --unseen_rem_p3;
                }
            }
            if (ctx.is_exch) {
                for (uint8_t j = 0; j < ctx.cand.word_len; ++j) {
                    const uint8_t tidx = ctx.cand.tiles[j];
                    if (tidx <= kBlankIndex) {
                        ++unseen_after[tidx];
                        ++unseen_rem_p3;
                    }
                }
            }

            movegen_.generate_all_moves(board_after_opp, mover_rack_p3, bag_after_both, p3_move_buf);
            const int opp_leave_pts = rack_point_sum(reply.leave);
            const OppReply p3 = pick_opponent_reply(
                board_after_opp, mover_rack_p3, p3_move_buf, bag_after_both, opp_leave_pts);

            const int score_after_p3 = ctx.score_after_m + static_cast<int>(p3.move.score);
            const int opp_score_after_p2 = opp_score_before + static_cast<int>(reply.move.score);

            // Exact terminal check: mover goes out on ply 3!
            if (p3.went_out) {
                const int final_spread = score_after_p3 + 2 * opp_leave_pts - opp_score_after_p2;
                is_terminal[slot] = 1;
                terminal_pwin[slot] = (final_spread > 0) ? 1.0f : (final_spread == 0 ? 0.5f : 0.0f);
                terminal_spread[slot] = static_cast<float>(final_spread);
                return;
            }

            // Build exact post-mover-turn 74-dim feature vector for ValueMLP
            std::array<float, kScalarFeatureDim> p3_feat{};
            fill_mover_leave_slice(p3.leave, p3_feat);

            const bool p3_exch = p3.move.is_exchange && p3.move.word_len > 0;
            const int drawn_p3 = (p3.move.is_pass || p3.move.word_len == 0)
                                     ? 0
                                     : (p3_exch ? static_cast<int>(p3.move.word_len)
                                                : std::min(bag_after_both, kRackCapacity - static_cast<int>(p3.leave.total)));
            const int bag_after_p3 = p3_exch ? bag_after_both : (bag_after_both - drawn_p3);
            (void)unseen_rem_p3;

            auto unseen_p3 = unseen_after;
            for (size_t i = 0; i < kAlphabetSize + 1; ++i) {
                p3_feat[27 + i] = static_cast<float>(unseen_after[i]) * kInvInitialTileCounts[i];
            }
            if (p3_exch) {
                for (uint8_t j = 0; j < p3.move.word_len; ++j) {
                    const uint8_t tidx = p3.move.tiles[j];
                    if (tidx <= kBlankIndex) {
                        p3_feat[27 + tidx] += kInvInitialTileCounts[tidx];
                        ++unseen_p3[tidx];
                    }
                }
            }
            p3_feat[54] = static_cast<float>(score_after_p3 - opp_score_after_p2) / 100.0f;
            p3_feat[55] = static_cast<float>(bag_after_p3) / 86.0f;
            p3_feat[56] = turn_after_2ply;
            write_extended_leaf_features(board_after_opp, &p3.move, p3.leave, unseen_p3, bag_after_p3, p3_feat.data());

            std::copy(p3_feat.begin(), p3_feat.end(), dst);
        }
    };

    // Build LPT-ordered (ci, k) task list: candidates keeping blanks into ply-3 go first!
    std::vector<size_t> ci_dispatch(eval_m);
    for (size_t ci = 0; ci < eval_m; ++ci) ci_dispatch[ci] = ci;
    if (use_3ply) {
        std::stable_sort(ci_dispatch.begin(), ci_dispatch.end(), [&](size_t a, size_t b) {
            return cand_ctx[a].mover_leave.counts[kBlankIndex] > cand_ctx[b].mover_leave.counts[kBlankIndex];
        });
    }

    struct SlotTask {
        size_t ci;
        int k;
    };
    std::vector<SlotTask> tasks;
    tasks.reserve(total_slots);
    for (size_t ci : ci_dispatch) {
        if (cand_ctx[ci].already_went_out) continue;
        for (int k = 0; k < effective_k; ++k) {
            tasks.push_back({ci, k});
        }
    }

    const int n_threads = std::min<int>(
        std::max(1, config_.search_threads),
        static_cast<int>(tasks.size()));

    if (n_threads <= 1) {
        thread_local std::vector<Move> opp_move_buf;
        thread_local std::vector<Move> p3_move_buf;
        if (opp_move_buf.capacity() < 1024) opp_move_buf.reserve(1024);
        if (p3_move_buf.capacity() < 1024) p3_move_buf.reserve(1024);
        for (const auto& task : tasks) {
            process_slot(task.ci, task.k, opp_move_buf, p3_move_buf);
        }
    } else {
        std::atomic<size_t> next_task{0};
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(n_threads));
        for (int t = 0; t < n_threads; ++t) {
            workers.emplace_back([&]() {
                std::vector<Move> local_buf;
                std::vector<Move> local_p3_buf;
                local_buf.reserve(1024);
                local_p3_buf.reserve(1024);
                while (true) {
                    const size_t ti = next_task.fetch_add(1, std::memory_order_relaxed);
                    if (ti >= tasks.size()) break;
                    process_slot(tasks[ti].ci, tasks[ti].k, local_buf, local_p3_buf);
                }
            });
        }
        for (auto& w : workers) w.join();
    }

    std::vector<float> opp_scores_sum(eval_m, 0.0f);
    for (size_t ci = 0; ci < eval_m; ++ci) {
        float sum = 0.0f;
        for (int k = 0; k < effective_k; ++k) {
            sum += slot_opp_score[ci * static_cast<size_t>(effective_k) + static_cast<size_t>(k)];
        }
        opp_scores_sum[ci] = sum;
    }

    // Step 4: Pack all non-terminal leaves and run ONE single batched ONNX forward pass!
    std::vector<float> compact_feats;
    std::vector<size_t> nn_slots;
    compact_feats.reserve(total_slots * kScalarFeatureDim);
    nn_slots.reserve(total_slots);

    for (size_t slot = 0; slot < total_slots; ++slot) {
        if (!is_terminal[slot]) {
            const float* src = leaf_feats.data() + slot * kScalarFeatureDim;
            compact_feats.insert(compact_feats.end(), src, src + kScalarFeatureDim);
            nn_slots.push_back(slot);
        }
    }

    std::vector<ValuePrediction> nn_preds;
    if (!nn_slots.empty()) {
        leaf_eval_.infer_batch(compact_feats, nn_slots.size(), nn_preds);
    }

    // Scatter neural predictions into per-slot P(win) and spread arrays
    std::vector<float> slot_pwin = terminal_pwin;
    std::vector<float> slot_spread = terminal_spread;
    for (size_t i = 0; i < nn_slots.size(); ++i) {
        const size_t slot = nn_slots[i];
        slot_pwin[slot] = fast_sigmoid(nn_preds[i].win_logit);
        slot_spread[slot] = nn_preds[i].spread_pred * 100.0f;
    }

    // Step 5: Aggregate expected P(win) = mean_k[P(win | m, w_k)] per candidate
    results.resize(eval_m);
    const float inv_k = 1.0f / static_cast<float>(effective_k);
    for (size_t ci = 0; ci < eval_m; ++ci) {
        float sum_p = 0.0f;
        float sum_s = 0.0f;
        for (int k = 0; k < effective_k; ++k) {
            const size_t slot = ci * static_cast<size_t>(effective_k) + static_cast<size_t>(k);
            sum_p += slot_pwin[slot];
            sum_s += slot_spread[slot];
        }
        CandidateSearchResult res{};
        res.move = moves[order[ci]];
        res.p_win_1ply = fast_sigmoid(scores_1ply[order[ci]]);
        res.p_win_2ply = sum_p * inv_k;
        res.avg_opp_score = opp_scores_sum[ci] * inv_k;
        res.avg_spread_2ply = sum_s * inv_k;
        if (!cand_ctx[ci].already_went_out && effective_k > 0) {
            const std::span<const Move> opp_slice(
                slot_opp_move.data() + ci * static_cast<size_t>(effective_k),
                static_cast<size_t>(effective_k));
            auto agg = summarize_threat_lanes(cand_ctx[ci].board_after_m, opp_slice, /*max_lanes=*/5);
            res.opp_bingo_prob = agg.bingo_prob;
            res.opp_high_score_prob = agg.high_score_prob;
            res.threat_worlds = effective_k;
            res.opp_threats = std::move(agg.lanes);
        }
        results[ci] = std::move(res);
    }

    // Sort descending by 2-ply expected P(win) with exact lexicographic spread tie-break
    std::sort(
        results.begin(),
        results.end(),
        [](const CandidateSearchResult& a, const CandidateSearchResult& b) {
            if (std::abs(a.p_win_2ply - b.p_win_2ply) > 1e-6f) {
                return a.p_win_2ply > b.p_win_2ply;
            }
            return a.avg_spread_2ply > b.avg_spread_2ply;
        });

    return results;
}

void SearchEvaluator::evaluate_moves(
    const GameState& state,
    std::span<const Move> moves,
    std::vector<float>& scores_out) const {
    // Baseline 1-ply scores shifted down so top-M search scores strictly dominate
    leaf_eval_.evaluate_moves(state, moves, scores_out);
    for (float& s : scores_out) s -= 1000.0f;

    const auto analyzed = analyze_moves(state, moves);
    for (const auto& res : analyzed) {
        for (size_t i = 0; i < moves.size(); ++i) {
            if (moves[i].row == res.move.row && moves[i].col == res.move.col &&
                moves[i].dir == res.move.dir && moves[i].word_len == res.move.word_len &&
                moves[i].score == res.move.score && moves[i].is_exchange == res.move.is_exchange &&
                moves[i].is_pass == res.move.is_pass && moves[i].tiles == res.move.tiles) {
                scores_out[i] = res.p_win_2ply + 1e-6f * res.avg_spread_2ply;
                break;
            }
        }
    }
}

Move SearchEvaluator::select_move(
    const GameState& state,
    std::span<const Move> moves) const {
    if (moves.empty()) return Move::pass();
    if (state.bag.empty() && config_.use_endgame_solver) {
        EndgameSolver solver(movegen_, config_.endgame);
        return solver.select_move(state, moves);
    }
    const auto analyzed = analyze_moves(state, moves);
    return analyzed.empty() ? moves[0] : analyzed[0].move;
}

DirectThreatReport SearchEvaluator::analyze_direct_threats(
    const GameState& state,
    std::span<const SampledWorld> sampled_worlds,
    bool bayesian_active) const {
    DirectThreatReport report{};
    if (state.game_over) return report;

    const int mover = state.current_player;
    const int opp = 1 - mover;
    const auto unseen = state.unseen_counts(mover);
    const int my_rack_pts = rack_point_sum(state.racks[static_cast<size_t>(mover)]);
    const int bag_rem = state.bag.remaining();

    // Case 1: Empty bag — opponent's rack is 100% deterministic from `unseen_counts(mover)`.
    if (bag_rem == 0) {
        Rack exact_opp{};
        for (size_t ti = 0; ti <= kBlankIndex; ++ti) {
            for (uint8_t c = 0; c < unseen[ti]; ++c) {
                exact_opp.add(static_cast<uint8_t>(ti));
            }
        }
        report.worlds = 1;
        report.exact = true;
        report.bayesian_active = false;
        if (exact_opp.empty()) return report;

        std::vector<Move> opp_moves;
        opp_moves.reserve(512);
        movegen_.generate_moves(state.board, exact_opp, opp_moves);
        if (opp_moves.empty()) return report;

        std::sort(opp_moves.begin(), opp_moves.end(), [&](const Move& a, const Move& b) {
            const int a_go = (a.tiles_placed == exact_opp.total) ? (2 * my_rack_pts + 200) : 0;
            const int b_go = (b.tiles_placed == exact_opp.total) ? (2 * my_rack_pts + 200) : 0;
            if ((static_cast<int>(a.score) + a_go) != (static_cast<int>(b.score) + b_go)) {
                return (static_cast<int>(a.score) + a_go) > (static_cast<int>(b.score) + b_go);
            }
            return a.score > b.score;
        });

        report.avg_opp_score = static_cast<float>(opp_moves[0].score);
        report.bingo_prob = (opp_moves[0].tiles_placed >= 7) ? 1.0f : 0.0f;
        report.high_score_prob = (opp_moves[0].score >= 35) ? 1.0f : 0.0f;

        const size_t emit = std::min<size_t>(8, opp_moves.size());
        report.lanes.reserve(emit);
        for (size_t i = 0; i < emit; ++i) {
            const Move& m = opp_moves[i];
            ThreatLane tl{};
            tl.dir = m.dir;
            tl.line = (m.dir == Direction::Down) ? static_cast<int>(m.col) : static_cast<int>(m.row);
            tl.hit_prob = 1.0f;
            tl.avg_score = static_cast<float>(m.score);
            tl.max_score = static_cast<int>(m.score);
            tl.hits_tw = move_hits_open_tw(state.board, m);
            tl.has_bingo = (m.tiles_placed >= 7);
            tl.examples.push_back({m, 1.0f, tl.has_bingo});
            report.lanes.push_back(std::move(tl));
        }
        return report;
    }

    // Case 2: Non-empty bag — evaluate opponent's best reply across W Bayesian (or uniform) racks!
    std::vector<Rack> opp_racks;
    if (!sampled_worlds.empty()) {
        opp_racks.reserve(sampled_worlds.size());
        for (const auto& w : sampled_worlds) opp_racks.push_back(w.opp_rack);
        report.bayesian_active = bayesian_active;
    } else {
        std::vector<uint8_t> pool;
        pool.reserve(100);
        for (int ti = 0; ti <= kBlankIndex; ++ti) {
            for (uint8_t c = 0; c < unseen[static_cast<size_t>(ti)]; ++c) {
                pool.push_back(static_cast<uint8_t>(ti));
            }
        }
        const int draw_n = std::min<int>(
            static_cast<int>(state.racks[static_cast<size_t>(opp)].total),
            static_cast<int>(pool.size()));
        constexpr int kDefaultWorlds = 64;
        opp_racks.resize(kDefaultWorlds);
        std::mt19937_64 rng(config_.rng_seed ^ hash_state(state, mover) ^ 0x517CC1B727220A95ULL);
        for (int w = 0; w < kDefaultWorlds; ++w) {
            std::shuffle(pool.begin(), pool.end(), rng);
            Rack r{};
            for (int i = 0; i < draw_n; ++i) r.add(pool[static_cast<size_t>(i)]);
            opp_racks[static_cast<size_t>(w)] = r;
        }
        report.bayesian_active = false;
    }

    const size_t num_w = opp_racks.size();
    report.worlds = static_cast<int>(num_w);
    if (num_w == 0) return report;

    const PreparedBoard prep = movegen_.prepare_board(state.board);
    std::vector<Move> best_replies(num_w, Move::pass());

    const int n_threads = std::min<int>(
        std::max(1, config_.search_threads),
        static_cast<int>(num_w));

    auto run_range = [&](size_t begin, size_t end) {
        std::vector<Move> buf;
        buf.reserve(1024);
        for (size_t wi = begin; wi < end; ++wi) {
            movegen_.generate_moves_prepared(prep, opp_racks[wi], buf);
            if (bag_rem >= kRackCapacity) {
                MoveGenerator::generate_exchanges(opp_racks[wi], buf);
            }
            const OppReply rep = pick_opponent_reply(state.board, opp_racks[wi], buf, bag_rem, my_rack_pts);
            best_replies[wi] = rep.move;
        }
    };

    if (n_threads <= 1) {
        run_range(0, num_w);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(n_threads));
        const size_t chunk = (num_w + static_cast<size_t>(n_threads) - 1) / static_cast<size_t>(n_threads);
        for (int t = 0; t < n_threads; ++t) {
            const size_t b = static_cast<size_t>(t) * chunk;
            const size_t e = std::min(num_w, b + chunk);
            if (b < e) workers.emplace_back(run_range, b, e);
        }
        for (auto& th : workers) th.join();
    }

    auto agg = summarize_threat_lanes(state.board, best_replies, /*max_lanes=*/8);
    report.avg_opp_score = agg.avg_score;
    report.bingo_prob = agg.bingo_prob;
    report.high_score_prob = agg.high_score_prob;
    report.lanes = std::move(agg.lanes);
    return report;
}

}  // namespace scrabble
