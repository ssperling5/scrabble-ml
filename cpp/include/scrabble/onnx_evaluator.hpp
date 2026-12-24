#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "scrabble/evaluator.hpp"
#include "scrabble/features.hpp"

namespace scrabble {

struct OnnxEvaluatorConfig {
    std::string name{"ValueMLP_v2"};
    int intra_op_threads{1};  // 1 avoids thread-pool contention during multithreaded self-play
    int inter_op_threads{1};
    float spread_weight{0.0f};  // Optional tie-break weight: score = win_logit + spread_weight * spread_pred
};

struct ValuePrediction {
    float win_logit{0.0f};
    float spread_pred{0.0f};
};

// Bot v2 (Neural Value Network): evaluates all M legal candidate moves on a turn
// in ONE single batched ONNX Runtime forward pass `[M, 62] -> ([M], [M])`.
//
// Thread-safe: concurrent threads may call `evaluate_moves` / `select_move` / `infer_batch`
// on the same `OnnxValueEvaluator` instance using per-thread scratch buffers.
class OnnxValueEvaluator final : public MoveEvaluator {
public:
    explicit OnnxValueEvaluator(
        const std::filesystem::path& model_path,
        OnnxEvaluatorConfig config = {});
    ~OnnxValueEvaluator() override;

    OnnxValueEvaluator(const OnnxValueEvaluator&) = delete;
    OnnxValueEvaluator& operator=(const OnnxValueEvaluator&) = delete;
    OnnxValueEvaluator(OnnxValueEvaluator&&) noexcept;
    OnnxValueEvaluator& operator=(OnnxValueEvaluator&&) noexcept;

    [[nodiscard]] std::string_view name() const noexcept override { return config_.name; }
    [[nodiscard]] size_t input_dim() const noexcept;

    [[nodiscard]] float evaluate(
        const GameState& state,
        const Move& move,
        const Rack& leave) const override;

    void evaluate_moves(
        const GameState& state,
        std::span<const Move> moves,
        std::vector<float>& scores_out) const override;

    [[nodiscard]] Move select_move(
        const GameState& state,
        std::span<const Move> moves) const override;

    // Low-level batched ONNX forward pass over contiguous `[batch_size, 62]` float32 features.
    // Exposed for parity unit tests and pure-inference latency microbenchmarks.
    void infer_batch(
        std::span<const float> features,
        size_t batch_size,
        std::vector<ValuePrediction>& out) const;

    [[nodiscard]] std::vector<ValuePrediction> infer_batch(
        std::span<const float> features,
        size_t batch_size) const;

private:
    struct Impl;
    OnnxEvaluatorConfig config_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace scrabble
