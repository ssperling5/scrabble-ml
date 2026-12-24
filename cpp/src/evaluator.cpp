#include "scrabble/evaluator.hpp"
#include "scrabble/leave_mlp_weights.hpp"
#include "scrabble/synergy_leave_tables.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace scrabble {

void MoveEvaluator::evaluate_moves(
    const GameState& state,
    std::span<const Move> moves,
    std::vector<float>& scores_out) const {
    scores_out.resize(moves.size());
    for (size_t i = 0; i < moves.size(); ++i) {
        const Rack leave = state.leave_after_move(state.current_player, moves[i]);
        scores_out[i] = evaluate(state, moves[i], leave);
    }
}

Move MoveEvaluator::select_move(const GameState& state, std::span<const Move> moves) const {
    if (moves.empty()) return Move::pass();

    float best_val = -std::numeric_limits<float>::infinity();
    const Move* best = &moves[0];

    for (const Move& m : moves) {
        const Rack leave = state.leave_after_move(state.current_player, m);
        const float val = evaluate(state, m, leave);
        if (val > best_val) {
            best_val = val;
            best = &m;
        }
    }
    return *best;
}

float GreedyEvaluator::evaluate(const GameState&, const Move& move, const Rack&) const {
    return static_cast<float>(move.score);
}

float StaticLeaveEvaluator::rack_leave_value(const Rack& leave) noexcept {
    // Classic approximate single-tile leave values (inspired by Quackle / tournament heuristics):
    // Blank (?) and S are huge assets; E, R, T, N, A, I, X, Z are strong; Q, V, W, U, B, G drag.
    static constexpr std::array<float, kAlphabetSize + 1> kTileLeave = {
         1.0f,  // A
        -2.5f,  // B
        -0.5f,  // C
        -0.5f,  // D
         2.0f,  // E
        -2.0f,  // F
        -2.5f,  // G
         1.0f,  // H
        -0.5f,  // I
        -2.0f,  // J
        -1.0f,  // K
        -0.5f,  // L
        -0.5f,  // M
         0.5f,  // N
        -1.5f,  // O
        -1.0f,  // P
        -8.5f,  // Q
         1.5f,  // R
         8.0f,  // S
         0.5f,  // T
        -3.5f,  // U
        -5.5f,  // V
        -3.5f,  // W
         3.5f,  // X
        -1.5f,  // Y
         5.0f,  // Z
        24.0f   // ? (Blank)
    };

    static constexpr auto is_vowel = [](int idx) noexcept {
        return idx == ('A' - 'A') || idx == ('E' - 'A') || idx == ('I' - 'A') ||
               idx == ('O' - 'A') || idx == ('U' - 'A');
    };

    float val = 0.0f;
    int vowels = 0;
    int consonants = 0;

    for (int i = 0; i < kAlphabetSize; ++i) {
        const int cnt = static_cast<int>(leave.counts[static_cast<size_t>(i)]);
        if (cnt == 0) continue;

        val += static_cast<float>(cnt) * kTileLeave[static_cast<size_t>(i)];

        // Duplicate-tile synergy penalty (keeping 2+ of the same letter clogs the rack)
        if (cnt >= 2) {
            const float dup_pen = (i == ('S' - 'A')) ? -1.5f : -3.5f;
            val += static_cast<float>(cnt - 1) * dup_pen;
        }

        if (is_vowel(i)) {
            vowels += cnt;
        } else {
            consonants += cnt;
        }
    }

    // Blanks
    val += static_cast<float>(leave.counts[kBlankIndex]) * kTileLeave[kBlankIndex];

    // Q+U synergy recovery: holding U alongside Q softens Q's penalty
    if (leave.counts['Q' - 'A'] > 0 && leave.counts['U' - 'A'] > 0) {
        val += 5.5f;
    }

    // Vowel / consonant balance penalty (for leaves with 2+ non-blank tiles)
    const int non_blanks = vowels + consonants;
    if (non_blanks >= 2) {
        const float ideal_vowels = 0.42f * static_cast<float>(non_blanks);
        const float imbalance = std::abs(static_cast<float>(vowels) - ideal_vowels);
        val -= 1.6f * imbalance * imbalance;
    }

    return val;
}

float StaticLeaveEvaluator::evaluate(
    const GameState& state,
    const Move& move,
    const Rack& leave) const {
    float val = static_cast<float>(move.score);

    // When the bag is empty, going out (emptying your rack) is huge; otherwise rack leave
    // matters less than shedding high-point tiles!
    if (state.bag.empty()) {
        if (leave.empty()) {
            val += 20.0f;  // Going out captures 2x opponent's rack
        } else {
            val -= 0.5f * static_cast<float>(rack_point_sum(leave));
        }
    } else {
        val += rack_leave_value(leave);
    }
    return val;
}

float SynergyLeaveEvaluator::rack_leave_value(const Rack& leave) noexcept {
    if (leave.empty()) return 0.0f;

    std::array<uint8_t, kRackCapacity> active_idx{};
    std::array<uint8_t, kRackCapacity> active_cnt{};
    int n_active = 0;
    int vowels = 0;
    int consonants = 0;

    float val = 0.0f;
    for (int i = 0; i <= kBlankIndex; ++i) {
        const uint8_t cnt = leave.counts[static_cast<size_t>(i)];
        if (cnt == 0) continue;

        val += static_cast<float>(cnt) * synergy_tables::kSingleTile[static_cast<size_t>(i)];
        if (cnt >= 2) {
            const int pairs = static_cast<int>(cnt) * static_cast<int>(cnt - 1) / 2;
            val += static_cast<float>(pairs) *
                   synergy_tables::kPairSynergy[static_cast<size_t>(i)][static_cast<size_t>(i)];
        }
        if (n_active < kRackCapacity) {
            active_idx[static_cast<size_t>(n_active)] = static_cast<uint8_t>(i);
            active_cnt[static_cast<size_t>(n_active)] = cnt;
            ++n_active;
        }

        if (i < kAlphabetSize) {
            if (i == 0 || i == 4 || i == 8 || i == 14 || i == 20) {
                vowels += static_cast<int>(cnt);
            } else {
                consonants += static_cast<int>(cnt);
            }
        }
    }

    for (int a = 0; a < n_active; ++a) {
        const size_t ia = active_idx[static_cast<size_t>(a)];
        const float ca = static_cast<float>(active_cnt[static_cast<size_t>(a)]);
        for (int b = a + 1; b < n_active; ++b) {
            const size_t ib = active_idx[static_cast<size_t>(b)];
            const float cb = static_cast<float>(active_cnt[static_cast<size_t>(b)]);
            val += (ca * cb) * synergy_tables::kPairSynergy[ia][ib];
        }
    }

    const size_t vi = static_cast<size_t>(std::min(vowels, 6));
    const size_t ci = static_cast<size_t>(std::min(consonants, 6));
    val += synergy_tables::kVowelConsGrid[vi][ci];
    return val;
}

float SynergyLeaveEvaluator::evaluate(
    const GameState& state,
    const Move& move,
    const Rack& leave) const {
    if (state.bag.empty()) {
        if (leave.empty() && !move.is_pass && !move.is_exchange) {
            const int opp_pts = rack_point_sum(state.racks[static_cast<size_t>(1 - state.current_player)]);
            return static_cast<float>(move.score + 2 * opp_pts);
        }
        return static_cast<float>(move.score) - 0.5f * static_cast<float>(rack_point_sum(leave));
    }
    return static_cast<float>(move.score) + rack_leave_value(leave);
}

float LeaveMLPEvaluator::rack_leave_value(const Rack& leave) noexcept {
    if (leave.empty()) return 0.0f;

    using namespace leave_mlp_weights;

    alignas(64) float h1[kHidden1];
    for (int j = 0; j < kHidden1; ++j) h1[j] = kB1[static_cast<size_t>(j)];

    float skip_sum = 0.0f;
    int total = 0;
    int vowels = 0;
    int consonants = 0;
    int unique_all = 0;
    int unique_nb = 0;

    // Sparse accumulation over the <= 6 non-zero tile counts in `leave`
    for (int i = 0; i <= kBlankIndex; ++i) {
        const uint8_t cnt = leave.counts[static_cast<size_t>(i)];
        if (cnt == 0) continue;

        const float cf = static_cast<float>(cnt);
        skip_sum += cf * kWSkip[static_cast<size_t>(i)];
        const auto& col = kW1T[static_cast<size_t>(i)];
        for (int j = 0; j < kHidden1; ++j) {
            h1[j] += cf * col[static_cast<size_t>(j)];
        }

        total += static_cast<int>(cnt);
        ++unique_all;
        if (i < kAlphabetSize) {
            ++unique_nb;
            if (i == 0 || i == 4 || i == 8 || i == 14 || i == 20) {
                vowels += static_cast<int>(cnt);
            } else {
                consonants += static_cast<int>(cnt);
            }
        }
    }

    const float dups = static_cast<float>(std::max(0, total - unique_all));
    const float qu_pair = (leave.counts['Q' - 'A'] > 0 && leave.counts['U' - 'A'] > 0) ? 1.0f : 0.0f;
    const std::array<float, 6> extra = {
        static_cast<float>(total) / 6.0f,
        static_cast<float>(vowels) / 6.0f,
        static_cast<float>(consonants) / 6.0f,
        static_cast<float>(unique_nb) / 6.0f,
        dups / 6.0f,
        qu_pair,
    };

    for (int e = 0; e < 6; ++e) {
        const float xf = extra[static_cast<size_t>(e)];
        if (xf == 0.0f) continue;
        const size_t idx = static_cast<size_t>(27 + e);
        skip_sum += xf * kWSkip[idx];
        const auto& col = kW1T[idx];
        for (int j = 0; j < kHidden1; ++j) {
            h1[j] += xf * col[static_cast<size_t>(j)];
        }
    }

    for (int j = 0; j < kHidden1; ++j) {
        if (h1[j] < 0.0f) h1[j] = 0.0f;
    }

    float out = skip_sum + kB3MinusEmpty;
    for (int i = 0; i < kHidden2; ++i) {
        const auto& row = kW2[static_cast<size_t>(i)];
        float acc = kB2[static_cast<size_t>(i)];
        for (int j = 0; j < kHidden1; ++j) {
            acc += row[static_cast<size_t>(j)] * h1[j];
        }
        if (acc > 0.0f) {
            out += kW3[static_cast<size_t>(i)] * acc;
        }
    }
    return out;
}

float LeaveMLPEvaluator::evaluate(
    const GameState& state,
    const Move& move,
    const Rack& leave) const {
    if (state.bag.empty()) {
        if (leave.empty() && !move.is_pass && !move.is_exchange) {
            const int opp_pts = rack_point_sum(state.racks[static_cast<size_t>(1 - state.current_player)]);
            return static_cast<float>(move.score + 2 * opp_pts);
        }
        return static_cast<float>(move.score) - 0.5f * static_cast<float>(rack_point_sum(leave));
    }
    return static_cast<float>(move.score) + rack_leave_value(leave);
}

}  // namespace scrabble
