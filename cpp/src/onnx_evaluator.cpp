#include "scrabble/onnx_evaluator.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace scrabble {

namespace {

// Process-wide singleton Ort::Env (ONNX Runtime recommends a single Env per process).
Ort::Env& shared_ort_env() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "scrabble_ml");
    return env;
}

// Analytical terminal score when `bag` is empty and the candidate move empties `mover`'s rack.
// Strictly uses observable state (when bag is empty, `unseen_counts` equals opponent's exact rack!).
[[nodiscard]] float exact_go_out_score(const TurnFeatureContext& ctx, const Move& move) noexcept {
    const int final_spread =
        ctx.base_score_diff + static_cast<int>(move.score) + 2 * ctx.opp_rack_pts_if_bag_empty;
    if (final_spread > 0) {
        return 100.0f + 0.01f * static_cast<float>(final_spread);
    }
    if (final_spread == 0) {
        return 0.0f;
    }
    return -100.0f + 0.01f * static_cast<float>(final_spread);
}

}  // namespace

struct OnnxValueEvaluator::Impl {
    Ort::Session session{nullptr};
    Ort::MemoryInfo mem_info{nullptr};
    std::string input_name{"scalars"};
    std::string win_out_name{"win_logit"};
    std::string spread_out_name{"spread_pred"};
    size_t input_dim{kScalarFeatureDim};

    Impl(const std::filesystem::path& model_path, const OnnxEvaluatorConfig& cfg)
        : mem_info(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
        if (!std::filesystem::exists(model_path)) {
            throw std::runtime_error("ONNX model file not found: " + model_path.string());
        }

        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(std::max(1, cfg.intra_op_threads));
        opts.SetInterOpNumThreads(std::max(1, cfg.inter_op_threads));
        opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        // Disable ORT busy-wait spinning so parallel search workers on shared cloud vCPUs
        // don't burn CFS quota or contend on spinlocks across tiny MLP batches.
        opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
        opts.AddConfigEntry("session.inter_op.allow_spinning", "0");

        session = Ort::Session(shared_ort_env(), model_path.c_str(), opts);

        Ort::AllocatorWithDefaultOptions alloc;
        if (session.GetInputCount() != 1) {
            throw std::runtime_error(
                "OnnxValueEvaluator expects a 1-input scalar MLP model (got " +
                std::to_string(session.GetInputCount()) + " inputs)");
        }
        input_name = session.GetInputNameAllocated(0, alloc).get();

        const auto in_shape = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (in_shape.size() >= 2 && in_shape[1] > 0) {
            input_dim = static_cast<size_t>(in_shape[1]);
        }
        if (input_dim != kScalarFeatureDim && input_dim != kLegacyScalarFeatureDim) {
            throw std::runtime_error(
                "Unsupported ONNX scalar input_dim=" + std::to_string(input_dim) +
                " (expected 62 or 74)");
        }

        if (session.GetOutputCount() < 2) {
            throw std::runtime_error(
                "OnnxValueEvaluator expects 2 outputs (win_logit, spread_pred)");
        }
        win_out_name = session.GetOutputNameAllocated(0, alloc).get();
        spread_out_name = session.GetOutputNameAllocated(1, alloc).get();
    }
};

OnnxValueEvaluator::OnnxValueEvaluator(
    const std::filesystem::path& model_path,
    OnnxEvaluatorConfig config)
    : config_(std::move(config)),
      impl_(std::make_unique<Impl>(model_path, config_)) {}

OnnxValueEvaluator::~OnnxValueEvaluator() = default;
OnnxValueEvaluator::OnnxValueEvaluator(OnnxValueEvaluator&&) noexcept = default;
OnnxValueEvaluator& OnnxValueEvaluator::operator=(OnnxValueEvaluator&&) noexcept = default;

size_t OnnxValueEvaluator::input_dim() const noexcept {
    return impl_->input_dim;
}

void OnnxValueEvaluator::infer_batch(
    std::span<const float> features,
    size_t batch_size,
    std::vector<ValuePrediction>& out) const {
    out.resize(batch_size);
    if (batch_size == 0) return;

    const size_t model_dim = impl_->input_dim;
    const size_t stride = (features.size() >= batch_size * kScalarFeatureDim)
                              ? kScalarFeatureDim
                              : ((features.size() >= batch_size * model_dim) ? model_dim : 0);
    if (stride == 0) {
        throw std::invalid_argument("infer_batch: feature buffer smaller than batch_size * model_dim");
    }

    thread_local std::vector<float> sliced_buf;
    float* data_ptr = const_cast<float*>(features.data());
    if (stride != model_dim) {
        sliced_buf.resize(batch_size * model_dim);
        for (size_t b = 0; b < batch_size; ++b) {
            std::copy_n(features.data() + b * stride, model_dim, sliced_buf.data() + b * model_dim);
        }
        data_ptr = sliced_buf.data();
    }

    const std::array<int64_t, 2> input_shape = {
        static_cast<int64_t>(batch_size),
        static_cast<int64_t>(model_dim),
    };

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        impl_->mem_info,
        data_ptr,
        batch_size * model_dim,
        input_shape.data(),
        input_shape.size());

    const std::array<const char*, 1> input_names = {impl_->input_name.c_str()};
    const std::array<const char*, 2> output_names = {
        impl_->win_out_name.c_str(),
        impl_->spread_out_name.c_str(),
    };

    auto outputs = impl_->session.Run(
        Ort::RunOptions{nullptr},
        input_names.data(),
        &input_tensor,
        input_names.size(),
        output_names.data(),
        output_names.size());

    const float* win_ptr = outputs[0].GetTensorData<float>();
    const float* spread_ptr = outputs[1].GetTensorData<float>();

    for (size_t i = 0; i < batch_size; ++i) {
        out[i] = {win_ptr[i], spread_ptr[i]};
    }
}

std::vector<ValuePrediction> OnnxValueEvaluator::infer_batch(
    std::span<const float> features,
    size_t batch_size) const {
    std::vector<ValuePrediction> out;
    infer_batch(features, batch_size, out);
    return out;
}

float OnnxValueEvaluator::evaluate(
    const GameState& state,
    const Move& move,
    const Rack& leave) const {
    const int mover = state.current_player;
    const TurnFeatureContext ctx = make_turn_feature_context(state, mover);

    if (ctx.bag_before == 0 && leave.empty()) {
        return exact_go_out_score(ctx, move);
    }

    std::array<float, kScalarFeatureDim> feat{};
    extract_candidate_scalar_features(state.board, ctx, move, leave, feat.data());

    thread_local std::vector<ValuePrediction> preds;
    infer_batch(feat, 1, preds);
    return preds[0].win_logit + config_.spread_weight * preds[0].spread_pred;
}

void OnnxValueEvaluator::evaluate_moves(
    const GameState& state,
    std::span<const Move> moves,
    std::vector<float>& scores_out) const {
    const size_t n = moves.size();
    scores_out.resize(n);
    if (n == 0) return;

    const int mover = state.current_player;
    const TurnFeatureContext ctx = make_turn_feature_context(state, mover);

    // Per-thread reusable scratch buffers (zero heap allocations after warmup, lock-free!)
    thread_local std::vector<float> feat_buf;
    thread_local std::vector<size_t> nn_move_indices;
    thread_local std::vector<ValuePrediction> preds_buf;

    feat_buf.clear();
    nn_move_indices.clear();
    if (feat_buf.capacity() < n * kScalarFeatureDim) {
        feat_buf.reserve(n * kScalarFeatureDim);
    }
    if (nn_move_indices.capacity() < n) {
        nn_move_indices.reserve(n);
    }

    size_t nn_count = 0;
    for (size_t i = 0; i < n; ++i) {
        const Move& m = moves[i];
        const Rack leave = state.leave_after_move(mover, m);

        if (ctx.bag_before == 0 && leave.empty()) {
            scores_out[i] = exact_go_out_score(ctx, m);
            continue;
        }

        const size_t offset = nn_count * kScalarFeatureDim;
        feat_buf.resize(offset + kScalarFeatureDim);
        extract_candidate_scalar_features(state.board, ctx, m, leave, feat_buf.data() + offset);
        nn_move_indices.push_back(i);
        ++nn_count;
    }

    if (nn_count > 0) {
        infer_batch(feat_buf, nn_count, preds_buf);
        const float w = config_.spread_weight;
        for (size_t k = 0; k < nn_count; ++k) {
            const size_t move_idx = nn_move_indices[k];
            scores_out[move_idx] = preds_buf[k].win_logit + w * preds_buf[k].spread_pred;
        }
    }
}

Move OnnxValueEvaluator::select_move(
    const GameState& state,
    std::span<const Move> moves) const {
    if (moves.empty()) return Move::pass();

    thread_local std::vector<float> scores;
    evaluate_moves(state, moves, scores);

    float best_val = -std::numeric_limits<float>::infinity();
    size_t best_idx = 0;
    for (size_t i = 0; i < scores.size(); ++i) {
        if (scores[i] > best_val) {
            best_val = scores[i];
            best_idx = i;
        }
    }
    return moves[best_idx];
}

}  // namespace scrabble
