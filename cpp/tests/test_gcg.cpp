#include <gtest/gtest.h>

#include <numeric>
#include <string>

#include "scrabble/gcg.hpp"

namespace scrabble {
namespace {

TEST(GcgTest, FormatsCoordinatesAndPlayThroughParentheses) {
    EXPECT_EQ(format_gcg_coord(7, 3, Direction::Across), "8D");
    EXPECT_EQ(format_gcg_coord(6, 3, Direction::Down), "D7");
    EXPECT_EQ(format_gcg_coord(0, 0, Direction::Across), "1A");
    EXPECT_EQ(format_gcg_coord(14, 14, Direction::Down), "O15");

    Board b;
    b.set(7, 7, tile_from_char('A'));

    Move m{};
    m.row = 7;
    m.col = 6;
    m.dir = Direction::Across;
    m.word_len = 3;
    m.tiles_placed = 2;
    m.tiles[0] = tile_from_char('C');
    m.tiles[1] = tile_from_char('A');
    m.tiles[2] = tile_from_char('t');  // played blank 't'
    EXPECT_EQ(format_gcg_word(b, m), "C.t");
}

TEST(GcgTest, ParsesStandardGcgWithPlaysBlanksExchangesAndPass) {
    const std::string sample = R"(
#character-encoding UTF-8
#player1 Alice Alice Smith
#player2 Bob Bob Jones
>Alice: AEHINNP 8D PINNAE +22 22
>Bob: HRRRTV? -HRRTV +0 0
>Alice: EEEIINN D8 (P)IE +10 32
>Bob: AEEIOR? 7G cAR +10 10
>Alice: EEINNQR - +0 32
)";

    const GcgGame g = parse_gcg(sample, 123);
    EXPECT_EQ(g.player_nicks[0], "Alice");
    EXPECT_EQ(g.player_names[0], "Alice Smith");
    EXPECT_EQ(g.player_nicks[1], "Bob");
    EXPECT_EQ(g.player_names[1], "Bob Jones");

    ASSERT_EQ(g.turns.size(), 5u);
    ASSERT_EQ(g.states.size(), 6u);

    // Turn 0: PINNAE at (7,3) Across
    EXPECT_EQ(g.turns[0].move.row, 7);
    EXPECT_EQ(g.turns[0].move.col, 3);
    EXPECT_EQ(g.turns[0].move.dir, Direction::Across);
    EXPECT_EQ(g.turns[0].move.word_string(), "PINNAE");
    EXPECT_EQ(g.states[1].scores[0], 22);

    // Turn 1: Exchange -HRRTV
    EXPECT_TRUE(g.turns[1].move.is_exchange);
    EXPECT_EQ(g.turns[1].move.exchange_tiles_string(), "HRRTV");
    EXPECT_EQ(g.states[2].scores[1], 0);

    // Turn 2: (P)IE Down at (6, 3) ->Wait D7 = row 6, col 3? Check row 6 col 3!
    // Wait: PINNAE is at row 7, cols 3..8, so (7,3) is 'P', D8 is (7,3)!
    EXPECT_EQ(g.turns[2].move.dir, Direction::Down);
    EXPECT_EQ(g.turns[2].move.word_string(), "PIE");

    // Turn 3: cAR with played blank 'c'
    EXPECT_TRUE(is_blank_tile(g.states[4].board.at(6, 6)));

    // Turn 4: Pass
    EXPECT_TRUE(g.turns[4].move.is_pass);

    // Verify 100-tile conservation at every reconstructed snapshot!
    for (size_t k = 0; k < g.states.size(); ++k) {
        const auto& st = g.states[k];
        const int total = static_cast<int>(st.board.tiles_played()) +
                          static_cast<int>(st.racks[0].total) +
                          static_cast<int>(st.racks[1].total) +
                          st.bag.remaining();
        EXPECT_EQ(total, 100) << "tile conservation mismatch at ply " << k;
    }
}

TEST(GcgTest, RoundTripExportAndReimportPreservesExactGame) {
    // Play a short game with word plays, hooks, and an exchange, export to GCG, then re-import!
    GameState st(77);
    std::vector<GcgTurnRecord> turns;

    // Move 0: P0 plays "CAT" at (7, 7) Across
    st.racks[0] = Rack::from_string("CATERS?");
    st.racks[1] = Rack::from_string("QVVWXYZ");
    const Board b0 = st.board;
    const Rack r0 = st.racks[0];
    Move m0{};
    m0.row = 7; m0.col = 7; m0.dir = Direction::Across; m0.word_len = 3; m0.tiles_placed = 3;
    m0.tiles[0] = tile_from_char('C'); m0.tiles[1] = tile_from_char('A'); m0.tiles[2] = tile_from_char('T');
    const int pts0 = st.step(m0);
    turns.push_back({0, 0, r0, m0, pts0, st.scores[0], b0});

    // Move 1: P1 exchanges QVVW
    const Board b1 = st.board;
    const Rack r1 = st.racks[1];
    const Move m1 = Move::exchange_from_string("QVVW");
    const int pts1 = st.step(m1);
    turns.push_back({1, 1, r1, m1, pts1, st.scores[1], b1});

    const std::string gcg = export_gcg({"P0", "P1"}, {"BotA", "BotB"}, turns, st);
    const GcgGame parsed = parse_gcg(gcg, 77);

    ASSERT_EQ(parsed.turns.size(), 2u);
    EXPECT_EQ(parsed.turns[0].move.word_string(), "CAT");
    EXPECT_TRUE(parsed.turns[1].move.is_exchange);
    EXPECT_EQ(parsed.turns[1].move.exchange_tiles_string(), "QVVW");
    EXPECT_EQ(parsed.states[0].racks[0].to_string(), r0.to_string());
    EXPECT_EQ(parsed.states[1].racks[1].to_string(), r1.to_string());
    EXPECT_EQ(parsed.states.back().board.cells(), st.board.cells());
    EXPECT_EQ(parsed.states.back().scores, st.scores);
}

TEST(GcgTest, ExportProducesMacondoCompliantHeaderAndNonDoubleCountedEndgameBonus) {
    GameState st(88);
    // Drain bag completely so P0's play empties rack and triggers +2x opp bonus
    Rack sink;
    while (!st.bag.empty()) {
        sink = Rack{};
        st.bag.draw_into(sink, 7);
    }
    st.racks[0] = Rack::from_string("CAT");
    st.racks[1] = Rack::from_string("QZ");  // 20 pts -> +40 bonus

    const Board b0 = st.board;
    const Rack r0 = st.racks[0];
    Move m0{};
    m0.row = 7; m0.col = 7; m0.dir = Direction::Across; m0.word_len = 3; m0.tiles_placed = 3;
    m0.tiles[0] = tile_from_char('C'); m0.tiles[1] = tile_from_char('A'); m0.tiles[2] = tile_from_char('T');
    const int pts0 = st.step(m0);  // CAT on center DW = +10; st.scores[0] = 10 + 40 = 50
    ASSERT_TRUE(st.game_over);
    ASSERT_EQ(pts0, 10);
    ASSERT_EQ(st.scores[0], 50);

    std::vector<GcgTurnRecord> turns = {{0, 0, r0, m0, pts0, st.scores[0], b0}};
    // Empty names should auto-fill to "Player 1" / "Player 2"
    const std::string gcg = export_gcg({"P0", "P1"}, {"", ""}, turns, st);

    EXPECT_NE(gcg.find("#player1 P0 Player 1\n"), std::string::npos);
    EXPECT_NE(gcg.find("#player2 P1 Player 2\n"), std::string::npos);
    EXPECT_NE(gcg.find("#lexicon NWL23\n"), std::string::npos);
    // Move line has +10 10 (NOT +10 50!), followed by separate endgame bonus line >P0: (QZ) +40 50
    EXPECT_NE(gcg.find(">P0: ACT 8H CAT +10 10\n"), std::string::npos);
    EXPECT_NE(gcg.find(">P0: (QZ) +40 50\n"), std::string::npos);

    // Round-trip re-import must reconstruct exact final score 50!
    const GcgGame reparsed = parse_gcg(gcg, 88);
    EXPECT_EQ(reparsed.states.back().scores[0], 50);
    EXPECT_TRUE(reparsed.states.back().game_over);
}

}  // namespace
}  // namespace scrabble
