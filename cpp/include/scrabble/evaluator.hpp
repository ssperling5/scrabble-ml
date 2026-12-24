#pragma once

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "scrabble/game.hpp"
#include "scrabble/types.hpp"

namespace scrabble {

// Abstract move evaluation interface (implemented by Greedy, StaticLeave, and
// ONNX Runtime Neural Value Networks in Phase 4!).
class MoveEvaluator {
public:
    virtual ~MoveEvaluator() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;

    // Score a single candidate move from `state.current_player`'s perspective.
    // Higher is better.
    [[nodiscard]] virtual float evaluate(
        const GameState& state,
        const Move& move,
        const Rack& leave) const = 0;

    // Score all candidate `moves` in a single call. Neural evaluators override this
    // to run one batched forward pass `[M, 62]` instead of M separate evaluations.
    virtual void evaluate_moves(
        const GameState& state,
        std::span<const Move> moves,
        std::vector<float>& scores_out) const;

    // Pick the best move from `moves` (returns Move::pass() if `moves` is empty).
    [[nodiscard]] virtual Move select_move(
        const GameState& state,
        std::span<const Move> moves) const;
};

// Bot v0 (Greedy): maximizes immediate turn score only.
class GreedyEvaluator final : public MoveEvaluator {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "Greedy_v0"; }
    [[nodiscard]] float evaluate(
        const GameState& state,
        const Move& move,
        const Rack& leave) const override;
};

// Bot v1 (Static Rack-Leave): turn score + heuristic value of leftover rack tiles
// (captures blank/S synergy, Q-without-U penalty, duplicates, and vowel/consonant balance).
class StaticLeaveEvaluator final : public MoveEvaluator {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "StaticLeave_v1"; }
    [[nodiscard]] float evaluate(
        const GameState& state,
        const Move& move,
        const Rack& leave) const override;

    [[nodiscard]] static float rack_leave_value(const Rack& leave) noexcept;
};

// Phase 9 (SynergyLeave_v2): L1-cache-resident (~3.1 KB) learned leave evaluator
// fitted via Ridge regression on 1.55M midgame self-play positions (27 singles +
// 27x27 pairwise/duplicate synergies + 7x7 vowel/consonant grid, ~25 ns/eval).
class SynergyLeaveEvaluator final : public MoveEvaluator {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "SynergyLeave_v2"; }
    [[nodiscard]] float evaluate(
        const GameState& state,
        const Move& move,
        const Rack& leave) const override;

    [[nodiscard]] static float rack_leave_value(const Rack& leave) noexcept;
};

// Phase 10 (LeaveMLP): L1-cache-resident (~17 KB) pure-C++20 nonlinear 6-tile neural
// leave evaluator (LinearSkip + 33->64->32->1 ReLU MLP, ~80 ns/eval with sparse column gather).
// Captures higher-order 3..6-tile bingo-stem synergies (DEIRST, EINRST, AEINRS, QU, duplicates).
class LeaveMLPEvaluator final : public MoveEvaluator {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "LeaveMLP_v3"; }
    [[nodiscard]] float evaluate(
        const GameState& state,
        const Move& move,
        const Rack& leave) const override;

    [[nodiscard]] static float rack_leave_value(const Rack& leave) noexcept;
};

}  // namespace scrabble
