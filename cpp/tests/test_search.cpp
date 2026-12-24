#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <vector>

#include "scrabble/gaddag.hpp"
#include "scrabble/game.hpp"
#include "scrabble/movegen.hpp"
#include "scrabble/onnx_evaluator.hpp"
#include "scrabble/search_evaluator.hpp"

namespace scrabble {
namespace {

std::filesystem::path find_model(const char* name = "value_mlp_v35_int8.onnx") {
    for (const char* try_name : {name, "value_mlp_v35_int8.onnx", "value_mlp_int8.onnx", "value_mlp.onnx"}) {
        if (!try_name) continue;
        const std::array<std::filesystem::path, 3> candidates = {
            std::filesystem::path("models") / try_name,
            std::filesystem::path("..") / "models" / try_name,
            std::filesystem::path("../..") / "models" / try_name,
        };
        for (const auto& p : candidates) {
            if (std::filesystem::exists(p)) return p;
        }
    }
    return {};
}

TEST(SearchTest, PreparedBoardGeneratesIdenticalMovesToGenerateMoves) {
    Gaddag g;
    for (const char* w : {"CAT", "CATS", "AT", "TA", "SAT", "ART", "RAT", "TAR", "STAR", "CART"}) {
        g.insert(w);
    }
    MoveGenerator movegen(g);

    Board b;
    Move open{};
    open.row = 7;
    open.col = 7;
    open.dir = Direction::Across;
    open.word_len = 3;
    open.tiles_placed = 3;
    open.tiles[0] = tile_from_char('C');
    open.tiles[1] = tile_from_char('A');
    open.tiles[2] = tile_from_char('T');
    b.apply_move(open);

    const PreparedBoard prep = movegen.prepare_board(b);

    for (const char* rack_str : {"ARST", "S?", "CAT"}) {
        const Rack rack = Rack::from_string(rack_str);
        std::vector<Move> m1, m2;
        movegen.generate_moves(b, rack, m1);
        movegen.generate_moves_prepared(prep, rack, m2);

        ASSERT_EQ(m1.size(), m2.size());
        for (size_t i = 0; i < m1.size(); ++i) {
            EXPECT_EQ(m1[i].row, m2[i].row);
            EXPECT_EQ(m1[i].col, m2[i].col);
            EXPECT_EQ(m1[i].dir, m2[i].dir);
            EXPECT_EQ(m1[i].word_len, m2[i].word_len);
            EXPECT_EQ(m1[i].score, m2[i].score);
            EXPECT_EQ(m1[i].tiles, m2[i].tiles);
        }
    }
}

TEST(SearchTest, TwoPlySearchAvoidsGivingUpWinningTripleWordCounterplay) {
    const auto model_path = find_model("value_mlp_int8.onnx");
    if (model_path.empty()) {
        GTEST_SKIP() << "models/value_mlp_int8.onnx not found";
    }

    // Tiny dictionary where opening a hook lets opponent crush a Triple Word square!
    // Board has "AT" at (1, 0)-(1, 1) (right below TW at (0, 0)!).
    // Opponent holds exact empty-bag rack "Z" (or "ZA" -> "ZAT" on TW = huge score & goes out!).
    Gaddag g;
    for (const char* w : {"AT", "ZAT", "ZA", "AA", "TA", "CAT", "SAT", "MAT", "PA", "AP"}) {
        g.insert(w);
    }
    MoveGenerator movegen(g);
    OnnxValueEvaluator leaf(model_path);

    GameState state(42);
    // Drain bag completely so opponent's rack is exact and observable!
    Rack sink;
    while (!state.bag.empty()) {
        sink = Rack{};
        state.bag.draw_into(sink, 7);
    }

    // Place "AT" at (1, 0) Down? Put "AT" at (1, 0)-(2, 0) Down so (0, 0) TW + "AT" = "ZAT" (36+ pts)!
    Move seed_word{};
    seed_word.row = 1;
    seed_word.col = 0;
    seed_word.dir = Direction::Down;
    seed_word.word_len = 2;
    seed_word.tiles_placed = 2;
    seed_word.tiles[0] = tile_from_char('A');
    seed_word.tiles[1] = tile_from_char('T');
    state.board.apply_move(seed_word);

    // Mover holds "CC" (can block (0, 0) with "CAT" for 36+ pts, OR play elsewhere leaving (0, 0) open!)
    // Opponent holds "Z" (can go out at (0, 0) with "ZAT" for 36+2*6=48 pts if unblocked!).
    state.racks[0] = Rack::from_string("CP");
    state.racks[1] = Rack::from_string("Z");
    state.scores = {300, 290};  // Mover leads by 10, so blocking (0,0) wins, leaving it open loses!

    std::vector<Move> moves;
    movegen.generate_moves(state.board, state.racks[0], moves);
    ASSERT_FALSE(moves.empty());

    SearchConfig cfg;
    cfg.top_m = 10;
    cfg.num_samples = 8;
    cfg.search_threads = 1;
    SearchEvaluator search(movegen, leaf, cfg);

    const auto analyzed = search.analyze_moves(state, moves);
    ASSERT_FALSE(analyzed.empty());

    // Best move must cover (0, 0) to block opponent's "ZAT" go-out win!
    const Move& best = analyzed[0].move;
    EXPECT_EQ(best.row, 0);
    EXPECT_EQ(best.col, 0);
    EXPECT_GT(analyzed[0].p_win_2ply, 0.5f);
}

TEST(SearchTest, ParallelThreadsProduceIdenticalResultsToSingleThread) {
    const auto model_path = find_model("value_mlp_int8.onnx");
    if (model_path.empty()) {
        GTEST_SKIP() << "models/value_mlp_int8.onnx not found";
    }

    Gaddag g;
    for (const char* w : {"CAT", "CATS", "AT", "TA", "SAT", "ART", "RAT", "TAR", "STAR", "CART", "CAR", "ARC", "SCAR"}) {
        g.insert(w);
    }
    MoveGenerator movegen(g);
    OnnxValueEvaluator leaf(model_path);

    GameState state(77);
    state.racks[0] = Rack::from_string("ACRST");

    std::vector<Move> moves;
    movegen.generate_moves(state.board, state.racks[0], moves);
    ASSERT_GT(moves.size(), 2u);

    SearchConfig cfg1;
    cfg1.top_m = 8;
    cfg1.num_samples = 12;
    cfg1.search_threads = 1;
    SearchEvaluator s1(movegen, leaf, cfg1);

    SearchConfig cfg4 = cfg1;
    cfg4.search_threads = 4;
    SearchEvaluator s4(movegen, leaf, cfg4);

    const auto r1 = s1.analyze_moves(state, moves);
    const auto r4 = s4.analyze_moves(state, moves);

    ASSERT_EQ(r1.size(), r4.size());
    for (size_t i = 0; i < r1.size(); ++i) {
        EXPECT_NEAR(r1[i].p_win_2ply, r4[i].p_win_2ply, 1e-5f);
        EXPECT_NEAR(r1[i].avg_opp_score, r4[i].avg_opp_score, 1e-5f);
    }
}

TEST(SearchTest, ThreeStagePreEndgameScreensAllMovesDeterministicallyWithForcedCandidates) {
    const auto model_path = find_model("value_mlp_int8.onnx");
    if (model_path.empty()) GTEST_SKIP() << "models/value_mlp_int8.onnx not found";

    Gaddag gaddag;
    for (const char* w : {"CAT", "CATS", "AT", "TA", "SAT", "ART", "RAT", "TAR", "STAR", "CART", "CAR", "ARC", "ACT", "SCAR"}) {
        gaddag.insert(w);
    }
    MoveGenerator movegen(gaddag);
    OnnxValueEvaluator leaf(model_path);

    GameState state(99);
    // Construct a bag=5 pre-endgame position with multiple legal moves
    std::array<uint8_t, kAlphabetSize + 1> bag_cnt{};
    bag_cnt['A' - 'A'] = 1;
    bag_cnt['E' - 'A'] = 1;
    bag_cnt['R' - 'A'] = 1;
    bag_cnt['S' - 'A'] = 1;
    bag_cnt['T' - 'A'] = 1;
    state.bag = TileBag::from_counts(bag_cnt, 99);
    state.racks[0] = Rack::from_string("ACRST");
    state.racks[1] = Rack::from_string("AEINRT");
    state.scores = {310, 300};

    std::vector<Move> moves;
    movegen.generate_all_moves(state.board, state.racks[0], state.bag.remaining(), moves);
    ASSERT_GT(moves.size(), 4u);

    SearchConfig cfg1;
    cfg1.top_m = 2;
    cfg1.num_samples = 8;
    cfg1.search_threads = 1;
    cfg1.pre_endgame_screen_all = true;
    cfg1.pre_endgame_stage0_max_m = 512;
    cfg1.pre_endgame_stage0_samples = 6;
    cfg1.pre_endgame_wide_m = 4;
    cfg1.pre_endgame_stage1_samples = 8;
    cfg1.pre_endgame_final_m = 2;
    cfg1.pre_endgame_stage2_samples = 12;
    cfg1.use_bayesian_inference = false;

    SearchConfig cfg4 = cfg1;
    cfg4.search_threads = 4;

    const std::array<Move, 1> forced = {moves.back()};
    const auto r1 = SearchEvaluator(movegen, leaf, cfg1).analyze_moves(state, moves, forced);
    const auto r4 = SearchEvaluator(movegen, leaf, cfg4).analyze_moves(state, moves, forced);

    ASSERT_EQ(r1.size(), r4.size());
    EXPECT_GE(r1.size(), 2u);
    bool found_forced = false;
    for (size_t i = 0; i < r1.size(); ++i) {
        EXPECT_NEAR(r1[i].p_win_2ply, r4[i].p_win_2ply, 1e-5f);
        EXPECT_NEAR(r1[i].avg_spread_2ply, r4[i].avg_spread_2ply, 1e-4f);
        if (r1[i].move.word_string() == forced[0].word_string() &&
            r1[i].move.row == forced[0].row && r1[i].move.col == forced[0].col &&
            r1[i].move.dir == forced[0].dir) {
            found_forced = true;
        }
    }
    EXPECT_TRUE(found_forced);
}

TEST(SearchTest, DirectAndCounterplayThreatsTrackOpponentRepliesDeterministically) {
    const auto model_path = find_model();
    if (model_path.empty()) {
        GTEST_SKIP() << "ONNX model not found";
    }

    Gaddag gaddag;
    for (const char* w : {
             "QI", "ZA", "CAT", "ACT", "CAR", "ARC", "ART", "RAT", "TAR", "AT", "TA",
             "CART", "STAR", "RATS", "TARS", "ARTS", "CARE", "RACE", "RATE", "TEAR", "TARE",
             "CRATE", "TRACE", "REACT", "CATER", "REACTS", "TRACES", "CRATES", "CARETS", "CASTER"}) {
        gaddag.insert(w);
    }
    MoveGenerator movegen(gaddag);
    OnnxValueEvaluator leaf(model_path);

    GameState state(77);
    // Place CAT across row 7 so opponent already has direct hooks on the board
    Move open{};
    open.row = 7;
    open.col = 7;
    open.dir = Direction::Across;
    open.word_len = 3;
    open.tiles_placed = 3;
    open.tiles[0] = tile_from_char('C');
    open.tiles[1] = tile_from_char('A');
    open.tiles[2] = tile_from_char('T');
    state.board.apply_move(open);

    state.racks[0] = Rack::from_string("AERS");
    state.racks[1] = Rack::from_string("CERST");
    state.scores = {120, 110};

    std::vector<Move> moves;
    movegen.generate_moves(state.board, state.racks[0], moves);
    ASSERT_FALSE(moves.empty());

    // 1. Midgame (bag > 0): verify 1T vs 4T deterministic Direct Threats + Counterplay Threats
    SearchConfig cfg1;
    cfg1.top_m = 4;
    cfg1.num_samples = 8;
    cfg1.plies = 2;
    cfg1.search_threads = 1;
    cfg1.use_bayesian_inference = false;

    SearchConfig cfg4 = cfg1;
    cfg4.search_threads = 4;

    const auto dt1 = SearchEvaluator(movegen, leaf, cfg1).analyze_direct_threats(state);
    const auto dt4 = SearchEvaluator(movegen, leaf, cfg4).analyze_direct_threats(state);
    EXPECT_EQ(dt1.worlds, 64);
    EXPECT_FALSE(dt1.exact);
    ASSERT_EQ(dt1.lanes.size(), dt4.lanes.size());
    EXPECT_FALSE(dt1.lanes.empty());
    EXPECT_NEAR(dt1.avg_opp_score, dt4.avg_opp_score, 1e-5f);
    for (size_t i = 0; i < dt1.lanes.size(); ++i) {
        EXPECT_EQ(dt1.lanes[i].dir, dt4.lanes[i].dir);
        EXPECT_EQ(dt1.lanes[i].line, dt4.lanes[i].line);
        EXPECT_NEAR(dt1.lanes[i].hit_prob, dt4.lanes[i].hit_prob, 1e-5f);
        EXPECT_FALSE(dt1.lanes[i].examples.empty());
    }

    const auto cp1 = SearchEvaluator(movegen, leaf, cfg1).analyze_moves(state, moves);
    ASSERT_FALSE(cp1.empty());
    EXPECT_EQ(cp1[0].threat_worlds, 8);
    EXPECT_FALSE(cp1[0].opp_threats.empty());

    // 2. Empty-bag exact mode: Direct Threats should report exact=true, worlds=1, hit_prob=1.0
    std::array<uint8_t, kAlphabetSize + 1> empty_bag{};
    state.bag = TileBag::from_counts(empty_bag, 1);
    const auto dt_exact = SearchEvaluator(movegen, leaf, cfg1).analyze_direct_threats(state);
    EXPECT_TRUE(dt_exact.exact);
    EXPECT_EQ(dt_exact.worlds, 1);
    ASSERT_FALSE(dt_exact.lanes.empty());
    EXPECT_FLOAT_EQ(dt_exact.lanes[0].hit_prob, 1.0f);
}

}  // namespace
}  // namespace scrabble
