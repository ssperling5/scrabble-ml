#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <filesystem>
#include <vector>

#include "scrabble/features.hpp"
#include "scrabble/game.hpp"
#include "scrabble/onnx_evaluator.hpp"

namespace scrabble {
namespace {

std::filesystem::path find_mlp_model() {
    const std::array<std::filesystem::path, 9> candidates = {
        "models/value_mlp_v35.onnx",
        "../models/value_mlp_v35.onnx",
        "../../models/value_mlp_v35.onnx",
        "models/value_mlp.onnx",
        "../models/value_mlp.onnx",
        "../../models/value_mlp.onnx",
        "models/value_mlp_v35_int8.onnx",
        "../models/value_mlp_v35_int8.onnx",
        "../../models/value_mlp_v35_int8.onnx",
    };
    for (const auto& p : candidates) {
        if (std::filesystem::exists(p)) return p;
    }
    return {};
}

TEST(OnnxEvaluatorTest, BatchedMatchesSingleItemInference) {
    const auto model_path = find_mlp_model();
    if (model_path.empty()) {
        GTEST_SKIP() << "models/value_mlp.onnx not found in working directory hierarchy";
    }

    OnnxValueEvaluator eval(model_path);

    GameState state(42);
    state.racks[0] = Rack::from_string("AEINRST");

    std::vector<Move> moves;
    for (int score : {12, 24, 68}) {
        Move m{};
        m.row = 7;
        m.col = 7;
        m.dir = Direction::Across;
        m.word_len = 3;
        m.tiles_placed = 3;
        m.score = static_cast<int16_t>(score);
        m.tiles[0] = tile_from_char('A');
        m.tiles[1] = tile_from_char('R');
        m.tiles[2] = tile_from_char('E');
        moves.push_back(m);
    }

    std::vector<float> batch_scores;
    eval.evaluate_moves(state, moves, batch_scores);
    ASSERT_EQ(batch_scores.size(), moves.size());

    // Dynamic INT8 quantization computes activation min/max across the full batch tensor,
    // so batch_size=3 vs batch_size=1 differs slightly (~5e-3), while FP32 matches to < 1e-5.
    const bool is_int8 = model_path.filename().string().find("int8") != std::string::npos;
    const float tol = is_int8 ? 2e-2f : 1e-5f;

    for (size_t i = 0; i < moves.size(); ++i) {
        const Rack leave = state.leave_after_move(0, moves[i]);
        const float single = eval.evaluate(state, moves[i], leave);
        EXPECT_NEAR(batch_scores[i], single, tol) << "batch vs single mismatch at move " << i;
    }

    // Higher score with identical leave must have strictly higher win_logit!
    EXPECT_LT(batch_scores[0], batch_scores[1]);
    EXPECT_LT(batch_scores[1], batch_scores[2]);
}

TEST(OnnxEvaluatorTest, ExactEmptyBagGoOutWinsOverNonTerminalPlay) {
    const auto model_path = find_mlp_model();
    if (model_path.empty()) {
        GTEST_SKIP() << "models/value_mlp.onnx not found in working directory hierarchy";
    }

    OnnxValueEvaluator eval(model_path);

    GameState state(101);
    Rack sink;
    while (!state.bag.empty()) {
        sink = Rack{};
        state.bag.draw_into(sink, 7);
    }
    state.racks[0] = Rack::from_string("AT");
    state.racks[1] = Rack::from_string("QZ");  // 20 pts -> +40 bonus for going out!
    state.scores = {300, 325};                 // Down by 25, so going out for 4 pts wins by +19!

    Move go_out{};
    go_out.row = 7;
    go_out.col = 7;
    go_out.dir = Direction::Across;
    go_out.word_len = 2;
    go_out.tiles_placed = 2;
    go_out.score = 4;
    go_out.tiles[0] = tile_from_char('A');
    go_out.tiles[1] = tile_from_char('T');

    Move partial{};
    partial.row = 7;
    partial.col = 7;
    partial.dir = Direction::Across;
    partial.word_len = 1;
    partial.tiles_placed = 1;
    partial.score = 10;
    partial.tiles[0] = tile_from_char('A');

    std::vector<Move> moves = {partial, go_out};
    const Move chosen = eval.select_move(state, moves);
    EXPECT_EQ(chosen.word_len, 2);
}

}  // namespace
}  // namespace scrabble
