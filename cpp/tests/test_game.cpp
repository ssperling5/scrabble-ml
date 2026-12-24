#include <gtest/gtest.h>

#include <numeric>

#include "scrabble/dataset.hpp"
#include "scrabble/evaluator.hpp"
#include "scrabble/gaddag.hpp"
#include "scrabble/game.hpp"
#include "scrabble/movegen.hpp"

using namespace scrabble;

TEST(GameTest, TileBagContainsExactOfficial100Tiles) {
    TileBag bag(123);
    EXPECT_EQ(bag.remaining(), 100);

    const auto counts = bag.remaining_counts();
    for (size_t i = 0; i < counts.size(); ++i) {
        EXPECT_EQ(counts[i], kInitialTileCounts[i]);
    }

    Rack r;
    EXPECT_EQ(bag.refill(r), 7);
    EXPECT_EQ(r.total, 7);
    EXPECT_EQ(bag.remaining(), 93);
}

TEST(GameTest, UnseenCountsEqualBagPlusOpponentRack) {
    GameState state(42);
    EXPECT_EQ(state.bag.remaining(), 86);
    EXPECT_EQ(state.racks[0].total, 7);
    EXPECT_EQ(state.racks[1].total, 7);

    const auto unseen0 = state.unseen_counts(0);
    const int sum_unseen = std::accumulate(unseen0.begin(), unseen0.end(), 0);
    EXPECT_EQ(sum_unseen, 93);  // 86 in bag + 7 on player 1's rack
}

TEST(GameTest, StaticLeavePrefersBlankAndSOverLoneQ) {
    const float blank_leave = StaticLeaveEvaluator::rack_leave_value(Rack::from_string("?AE"));
    const float s_leave = StaticLeaveEvaluator::rack_leave_value(Rack::from_string("SAE"));
    const float q_alone = StaticLeaveEvaluator::rack_leave_value(Rack::from_string("QAE"));
    const float q_with_u = StaticLeaveEvaluator::rack_leave_value(Rack::from_string("QUAE"));

    EXPECT_GT(blank_leave, s_leave);
    EXPECT_GT(s_leave, q_alone);
    EXPECT_GT(q_with_u, q_alone);
}

TEST(GameTest, FullGameTerminatesCleanlyAndPreservesTileConservation) {
    Gaddag g;
    for (const char* w : {"AT", "TO", "TA", "IN", "ON", "NO", "AN", "AS", "IS", "IT",
                          "CAT", "SAT", "RAT", "TAN", "TIN", "TON", "SON", "NOT", "ART", "TAR"}) {
        g.insert(w);
    }

    MoveGenerator mg(g);
    StaticLeaveEvaluator eval;
    GameState state(77);
    std::vector<Move> moves;

    int safety = 0;
    while (!state.game_over && safety++ < 200) {
        mg.generate_moves(state.board, state.racks[static_cast<size_t>(state.current_player)], moves);
        const Move m = eval.select_move(state, moves);
        state.step(m);
    }

    EXPECT_TRUE(state.game_over);
    const int total_tiles =
        static_cast<int>(state.board.tiles_played()) +
        static_cast<int>(state.racks[0].total) +
        static_cast<int>(state.racks[1].total) +
        state.bag.remaining();
    EXPECT_EQ(total_tiles, 100);
}

TEST(GameTest, TileExchangeConservesTilesAndCountsAsScorelessTurn) {
    GameState state(314);
    ASSERT_TRUE(state.bag.can_exchange());
    const int bag_before = state.bag.remaining();
    const Rack r0_before = state.racks[0];

    // Pick the first 3 tiles on player 0's rack to exchange
    const std::string rack_str = r0_before.to_string();
    ASSERT_EQ(rack_str.size(), 7u);
    const Move exch = Move::exchange_from_string(rack_str.substr(0, 3));
    EXPECT_TRUE(exch.is_exchange);
    EXPECT_EQ(exch.word_len, 3);

    const Rack expected_leave = state.leave_after_move(0, exch);
    EXPECT_EQ(expected_leave.total, 4);

    const int pts = state.step(exch);
    EXPECT_EQ(pts, 0);
    EXPECT_EQ(state.bag.remaining(), bag_before);
    EXPECT_EQ(state.racks[0].total, 7);
    EXPECT_EQ(state.consecutive_passes, 1);
    EXPECT_EQ(state.current_player, 1);

    // Verify exact 100-tile conservation across racks + bag
    const auto bag_cnt = state.bag.remaining_counts();
    for (size_t i = 0; i <= kBlankIndex; ++i) {
        const int total = bag_cnt[i] + state.racks[0].counts[i] + state.racks[1].counts[i];
        EXPECT_EQ(total, kInitialTileCounts[i]) << "tile conservation broken at idx " << i;
    }
}

TEST(GameTest, GenerateExchangesProducesExactUniqueSubsets) {
    std::vector<Move> out;
    MoveGenerator::generate_exchanges(Rack::from_string("AAB"), out);
    // Unique non-empty subsets of {A, A, B}: A, AA, B, AB, AAB -> 5
    EXPECT_EQ(out.size(), 5u);

    out.clear();
    MoveGenerator::generate_exchanges(Rack::from_string("AEINRST"), out);
    // 7 distinct tiles -> 2^7 - 1 = 127 unique non-empty subsets
    EXPECT_EQ(out.size(), 127u);
}

TEST(GameTest, SynergyLeaveLearnsBlankSQuSynergyAndVowelBalance) {
    EXPECT_FLOAT_EQ(SynergyLeaveEvaluator::rack_leave_value(Rack{}), 0.0f);
    EXPECT_GT(SynergyLeaveEvaluator::rack_leave_value(Rack::from_string("?")), 25.0f);
    EXPECT_GT(SynergyLeaveEvaluator::rack_leave_value(Rack::from_string("S")), 5.0f);
    EXPECT_GT(SynergyLeaveEvaluator::rack_leave_value(Rack::from_string("QU")),
              SynergyLeaveEvaluator::rack_leave_value(Rack::from_string("Q")) + 4.0f);
    EXPECT_GT(SynergyLeaveEvaluator::rack_leave_value(Rack::from_string("AEINRS")),
              SynergyLeaveEvaluator::rack_leave_value(Rack::from_string("AEIOU")) + 20.0f);
}

TEST(GameTest, LeaveMLPMatchesPythonParityAndCapturesSixTileBingoSynergy) {
    EXPECT_FLOAT_EQ(LeaveMLPEvaluator::rack_leave_value(Rack{}), 0.0f);
    EXPECT_NEAR(LeaveMLPEvaluator::rack_leave_value(Rack::from_string("?")), 32.31f, 0.05f);
    EXPECT_NEAR(LeaveMLPEvaluator::rack_leave_value(Rack::from_string("S")), 8.61f, 0.05f);
    EXPECT_NEAR(LeaveMLPEvaluator::rack_leave_value(Rack::from_string("DEIRST")), 18.65f, 0.05f);
    EXPECT_NEAR(LeaveMLPEvaluator::rack_leave_value(Rack::from_string("EINRST")), 20.24f, 0.05f);
    EXPECT_GT(LeaveMLPEvaluator::rack_leave_value(Rack::from_string("DEIRST")),
              LeaveMLPEvaluator::rack_leave_value(Rack::from_string("AEILNT")) + 10.0f);
    EXPECT_GT(LeaveMLPEvaluator::rack_leave_value(Rack::from_string("AN")),
              LeaveMLPEvaluator::rack_leave_value(Rack::from_string("EN")));
}

TEST(GameTest, StaticLeaveChoosesExchangeOverTerriblePlayWithBadRack) {
    Gaddag g;
    g.insert("QI");
    MoveGenerator mg(g);
    StaticLeaveEvaluator eval;

    GameState state(99);
    state.racks[0] = Rack::from_string("QVVWWUI");
    std::vector<Move> moves;
    mg.generate_all_moves(state.board, state.racks[0], state.bag.remaining(), moves);
    ASSERT_FALSE(moves.empty());

    // Even if QI is playable (22 pts leaving VVWWU), verify exchanges are generated & evaluated;
    // with an even worse rack (no legal words on empty board -> e.g. QVVWWGG), must exchange!
    state.racks[0] = Rack::from_string("QVVWWGG");
    mg.generate_all_moves(state.board, state.racks[0], state.bag.remaining(), moves);
    const Move chosen = eval.select_move(state, moves);
    EXPECT_TRUE(chosen.is_exchange);
    EXPECT_GE(chosen.word_len, 5);
}

TEST(GameTest, StackNextDrawsPullsExactTilesAndConservesBag) {
    GameState state(42);
    const auto bag_cnt = state.bag.remaining_counts();

    // Pick 2 tiles guaranteed to be in the bag (e.g. 'E' and 'A' if available)
    std::vector<uint8_t> want;
    for (uint8_t i = 0; i <= kBlankIndex && want.size() < 2; ++i) {
        if (bag_cnt[i] > 0) want.push_back(i);
    }
    ASSERT_EQ(want.size(), 2u);
    EXPECT_TRUE(state.bag.stack_next_draws(want));

    Rack drawn_rack;
    EXPECT_EQ(state.bag.draw_into(drawn_rack, 2), 2);
    for (uint8_t tidx : want) {
        EXPECT_GT(drawn_rack.counts[tidx], 0);
    }

    // Requesting 15 Q's must fail cleanly without mutating the bag
    std::vector<uint8_t> impossible(15, static_cast<uint8_t>('Q' - 'A'));
    EXPECT_FALSE(state.bag.stack_next_draws(impossible));
}
