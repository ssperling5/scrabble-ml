#include <gtest/gtest.h>

#include <array>
#include <cmath>

#include "scrabble/features.hpp"
#include "scrabble/game.hpp"

namespace scrabble {
namespace {

TEST(FeaturesTest, PositionRecordExtractionExactValues) {
    PositionRecord rec{};
    // Leave: A(1), E(2), S(1), Q(1), ?(1) -> total=6, pts=1+2+1+10+0=14, vowels=3, consonants=2
    rec.leave['A' - 'A'] = 1;
    rec.leave['E' - 'A'] = 2;
    rec.leave['S' - 'A'] = 1;
    rec.leave['Q' - 'A'] = 1;
    rec.leave[kBlankIndex] = 1;

    // Unseen: all 9 A's, 1 Q, 2 blanks
    rec.unseen['A' - 'A'] = 9;
    rec.unseen['Q' - 'A'] = 1;
    rec.unseen[kBlankIndex] = 2;

    rec.score_diff = -42;
    rec.bag_remaining = 43;
    rec.turn = 15;

    // Occupy 2 of the 8 Triple Word squares: (0, 0) and (7, 14)
    rec.board[Board::index(0, 0)] = tile_from_char('A');
    rec.board[Board::index(7, 14)] = tile_from_char('s');  // played blank

    std::array<float, kScalarFeatureDim> feat{};
    extract_scalar_features(rec, feat.data());

    EXPECT_FLOAT_EQ(feat['A' - 'A'], 1.0f / 7.0f);
    EXPECT_FLOAT_EQ(feat['E' - 'A'], 2.0f / 7.0f);
    EXPECT_FLOAT_EQ(feat['Q' - 'A'], 1.0f / 7.0f);
    EXPECT_FLOAT_EQ(feat[kBlankIndex], 1.0f / 7.0f);

    EXPECT_FLOAT_EQ(feat[27 + ('A' - 'A')], 1.0f);
    EXPECT_FLOAT_EQ(feat[27 + ('Q' - 'A')], 1.0f);
    EXPECT_FLOAT_EQ(feat[27 + kBlankIndex], 1.0f);
    EXPECT_FLOAT_EQ(feat[27 + ('Z' - 'A')], 0.0f);

    EXPECT_FLOAT_EQ(feat[54], -0.42f);
    EXPECT_FLOAT_EQ(feat[55], 43.0f / 86.0f);
    EXPECT_FLOAT_EQ(feat[56], 15.0f / 30.0f);
    EXPECT_FLOAT_EQ(feat[57], 6.0f / 7.0f);
    EXPECT_FLOAT_EQ(feat[58], 14.0f / 30.0f);
    EXPECT_FLOAT_EQ(feat[59], 3.0f / 7.0f);
    EXPECT_FLOAT_EQ(feat[60], 2.0f / 7.0f);
    EXPECT_FLOAT_EQ(feat[61], 6.0f / 8.0f);
}

TEST(FeaturesTest, CandidateExtractionTracksTripleWordAndPostDrawBag) {
    GameState state(123);
    state.scores = {120, 100};
    state.turn = 10;

    // Place a move covering TW at (0, 0) using 3 tiles from rack
    Move m{};
    m.row = 0;
    m.col = 0;
    m.dir = Direction::Across;
    m.word_len = 3;
    m.tiles_placed = 3;
    m.score = 33;
    m.tiles[0] = tile_from_char('C');
    m.tiles[1] = tile_from_char('A');
    m.tiles[2] = tile_from_char('T');

    const Rack leave = Rack::from_string("ERS?");
    const TurnFeatureContext ctx = make_turn_feature_context(state, 0);

    std::array<float, kScalarFeatureDim> feat{};
    extract_candidate_scalar_features(state.board, ctx, m, leave, feat.data());

    // score_diff = (120 + 33 - 100) / 100 = 0.53
    EXPECT_NEAR(feat[54], 0.53f, 1e-6f);
    // bag_before = 86, leave.total = 4 -> drawn = 3 -> bag_after = 83
    EXPECT_NEAR(feat[55], 83.0f / 86.0f, 1e-6f);
    // turn = 10 / 30
    EXPECT_NEAR(feat[56], 10.0f / 30.0f, 1e-6f);
    // open_tw dropped from 8 to 7 because (0, 0) was covered
    EXPECT_NEAR(feat[61], 7.0f / 8.0f, 1e-6f);

    // Pre-draw unseen counts stay exact (ctx.unseen_total) — zero hidden-bag leakage!
    double expected_unseen_sum = 0.0;
    for (size_t i = 0; i < kAlphabetSize + 1; ++i) {
        expected_unseen_sum += static_cast<double>(feat[27 + i]) * kInitialTileCounts[i];
    }
    EXPECT_NEAR(expected_unseen_sum, static_cast<double>(ctx.unseen_total), 1e-4);
}

TEST(FeaturesTest, CandidateMatchesPositionRecordWhenBagIsEmpty) {
    GameState state(999);
    // Drain the bag completely
    Rack sink;
    while (!state.bag.empty()) {
        sink = Rack{};
        state.bag.draw_into(sink, 7);
    }
    ASSERT_TRUE(state.bag.empty());

    state.racks[0] = Rack::from_string("CATS");
    state.racks[1] = Rack::from_string("QZ");
    state.scores = {310, 300};
    state.turn = 24;

    Move m{};
    m.row = 7;
    m.col = 7;
    m.dir = Direction::Across;
    m.word_len = 3;
    m.tiles_placed = 3;
    m.score = 10;
    m.tiles[0] = tile_from_char('C');
    m.tiles[1] = tile_from_char('A');
    m.tiles[2] = tile_from_char('T');

    const Rack leave = state.leave_after_move(0, m);
    const TurnFeatureContext ctx = make_turn_feature_context(state, 0);
    std::array<float, kScalarFeatureDim> cand_feat{};
    extract_candidate_scalar_features(state.board, ctx, m, leave, cand_feat.data());

    // Now actually step the game and construct the exact PositionRecord as scrabble_sim does
    const int turn_before = state.turn;
    state.step(m);
    PositionRecord rec{};
    rec.board = state.board.cells();
    rec.leave = leave.counts;
    rec.unseen = state.unseen_counts(0);
    rec.bag_remaining = static_cast<uint8_t>(state.bag.remaining());
    rec.turn = static_cast<uint8_t>(turn_before);
    rec.score_diff = static_cast<int16_t>(state.scores[0] - state.scores[1]);

    std::array<float, kScalarFeatureDim> rec_feat{};
    extract_scalar_features(rec, rec_feat.data());

    // With empty bag, zero tiles are drawn -> candidate features must match PositionRecord bit-for-bit!
    for (size_t i = 0; i < kScalarFeatureDim; ++i) {
        EXPECT_NEAR(cand_feat[i], rec_feat[i], 1e-6f) << "mismatch at feature " << i;
    }
}

TEST(FeaturesTest, CandidateExtractionHandlesTileExchangeExactly) {
    GameState state(55);
    state.scores = {100, 100};
    state.turn = 6;

    // Exchange the first 3 real tiles from player 0's dealt rack (preserves 100-tile conservation!)
    const std::string r0_str = state.racks[0].to_string();
    const Move exch = Move::exchange_from_string(r0_str.substr(0, 3));
    const Rack leave = state.leave_after_move(0, exch);
    const TurnFeatureContext ctx = make_turn_feature_context(state, 0);

    std::array<float, kScalarFeatureDim> feat{};
    extract_candidate_scalar_features(state.board, ctx, exch, leave, feat.data());

    // Score diff unchanged (0 pts), bag unchanged (still 86), open TWs unchanged (8)
    EXPECT_NEAR(feat[54], 0.0f, 1e-6f);
    EXPECT_NEAR(feat[55], 86.0f / 86.0f, 1e-6f);
    EXPECT_NEAR(feat[61], 1.0f, 1e-6f);

    // Pre-draw unseen + 3 returned tiles = ctx.unseen_total + 3
    double unseen_sum = 0.0;
    for (size_t i = 0; i < kAlphabetSize + 1; ++i) {
        unseen_sum += static_cast<double>(feat[27 + i]) * kInitialTileCounts[i];
    }
    EXPECT_NEAR(unseen_sum, static_cast<double>(ctx.unseen_total + 3), 1e-4);

    // Every exchanged tile type's unseen count increased by at least 1 returned tile
    const uint8_t t0 = exch.tiles[0];
    const float expected_min = ctx.unseen_norm[t0] + 1.0f / static_cast<float>(kInitialTileCounts[t0]);
    EXPECT_GE(feat[27 + t0], expected_min - 1e-5f);
}

}  // namespace
}  // namespace scrabble
