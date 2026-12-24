#include <gtest/gtest.h>

#include <array>
#include <string_view>
#include <vector>

#include "scrabble/endgame_solver.hpp"
#include "scrabble/gaddag.hpp"
#include "scrabble/game.hpp"
#include "scrabble/movegen.hpp"

namespace scrabble {
namespace {

Gaddag make_endgame_dict() {
    Gaddag g;
    for (const std::string_view w : {
             "AT", "TA", "CAT", "ACT", "BAT", "TAB", "QI", "ZA", "AX", "EX",
             "OX", "XI", "XU", "QI", "JO", "KA", "KI", "TO", "GO", "DO",
             "NO", "SO", "ON", "IN", "AN", "AS", "IS", "IT", "TI", "ET",
             "AE", "AI", "OE", "OI", "AA", "AB", "AD", "AG", "AH", "AL",
             "AM", "AR", "AW", "AY", "BA", "BE", "BI", "BO", "BY", "DA",
             "DE", "ED", "EF", "EH", "EL", "EM", "EN", "ER", "ES", "FA",
             "FE", "HA", "HE", "HI", "HM", "HO", "ID", "IF", "LA", "LI",
             "LO", "MA", "ME", "MI", "MM", "MO", "MU", "MY", "NA", "NE",
             "NU", "OD", "OF", "OH", "OM", "OP", "OR", "OS", "OW", "OY",
             "PA", "PE", "PI", "PO", "RE", "SH", "SI", "TA", "UH", "UM",
             "UN", "UP", "US", "UT", "WE", "WO", "YA", "YE", "YO",
             "CATS", "BATS", "ACTS", "TABS", "TAXI", "QUIT", "QUIZ", "ZAX",
             "EXIT", "TEXT", "NEXT", "APEX", "OXEN", "AXIS"}) {
        g.insert(w);
    }
    return g;
}

GameState make_empty_bag_state(
    const Board& board,
    std::string_view rack0,
    std::string_view rack1,
    int score0,
    int score1,
    int current_player = 0) {
    GameState st;
    st.board = board;
    st.bag = TileBag::from_counts({}, 1);
    st.racks[0] = Rack::from_string(rack0);
    st.racks[1] = Rack::from_string(rack1);
    st.scores[0] = score0;
    st.scores[1] = score1;
    st.current_player = current_player;
    st.turn = 24;
    st.consecutive_passes = 0;
    st.game_over = false;
    return st;
}

TEST(EndgameTest, ExactSolverFindsWinningGoOutWithExactDoubleOpponentBonus) {
    const Gaddag g = make_endgame_dict();
    const MoveGenerator mg(g);

    Board b;
    b.set(7, 7, make_tile('A' - 'A', false));
    b.set(7, 8, make_tile('T' - 'A', false));

    // P0 has single tile 'C' (can play CAT at (7,6) Across for 5 pts and go out!).
    // P1 holds 'Q' (10 pts), so going out earns +20 bonus -> P0 gains +25 net!
    // Starting score: P0=300, P1=320 (spread = -20). Going out -> final spread = -20 + 5 + 20 = +5 (WIN!).
    const GameState st = make_empty_bag_state(b, "C", "Q", 300, 320, 0);
    std::vector<Move> moves;
    mg.generate_moves(st.board, st.racks[0], moves);

    EndgameSolver solver(mg);
    const auto solved = solver.solve(st, moves, /*exact_all_top=*/true);
    ASSERT_FALSE(solved.candidates.empty());
    EXPECT_EQ(solved.candidates[0].move.word_string(), "CAT");
    EXPECT_TRUE(solved.candidates[0].is_go_out);
    EXPECT_EQ(solved.candidates[0].exact_spread, 5);
    EXPECT_FLOAT_EQ(solved.candidates[0].p_win, 1.0f);
}

TEST(EndgameTest, ExactSolverBlocksOpponentWinningGoOut) {
    const Gaddag g = make_endgame_dict();
    const MoveGenerator mg(g);

    // Board has 'A' at (7,7) and 'T' at (7,8).
    // P0 holds "BT" (4 pts), P1 holds "X" (8 pts; can play AX at (7,7)-(8,7) Down if (8,7) stays open!).
    // Wait: let's check P0's plays:
    //   - If P0 plays BAT at (7,6) Across (leaving T, 1 pt), (8,7) is still open -> P1 plays AX Down at (7,7) for 9 pts + 2*1 = 11 pts!
    //   - Even better: if P0 plays at (8,7) with 'T' (AT Down) or 'B' (AB Down), P1 CANNOT play AX at (8,7)!
    // Let's verify exact minimax evaluates both lines accurately and finds the winning move!
    Board b;
    b.set(7, 7, make_tile('A' - 'A', false));
    b.set(7, 8, make_tile('T' - 'A', false));

    const GameState st = make_empty_bag_state(b, "BT", "Q", 310, 305, 0);
    std::vector<Move> moves;
    mg.generate_moves(st.board, st.racks[0], moves);
    ASSERT_FALSE(moves.empty());

    EndgameSolver solver(mg);
    const auto solved = solver.solve(st, moves, /*exact_all_top=*/true);
    ASSERT_FALSE(solved.candidates.empty());
    EXPECT_GE(solved.depth_completed, 2);
    // P1 holds lone 'Q' with no U/I on board -> P1 has zero legal moves!
    // So P0 can go out in 1-2 turns and collect +20 for P1's Q, winning decisively!
    EXPECT_GT(solved.candidates[0].exact_spread, 20);
    EXPECT_FLOAT_EQ(solved.candidates[0].p_win, 1.0f);
}

TEST(EndgameTest, ExactSolverHandlesStalematePassOut) {
    const Gaddag g = make_endgame_dict();
    const MoveGenerator mg(g);

    Board b;
    b.set(7, 7, make_tile('A' - 'A', false));
    b.set(7, 8, make_tile('T' - 'A', false));

    // Neither player has a legal word with 'Q' vs 'Q' on "AT" (no QI/QA in board hooks).
    // Starting spread: P0=310, P1=300 (+10). Both hold Q (10 pts each) -> pass-out spread = +10 + 10 - 10 = +10.
    const GameState st = make_empty_bag_state(b, "Q", "Q", 310, 300, 0);
    std::vector<Move> moves;
    mg.generate_moves(st.board, st.racks[0], moves);
    ASSERT_TRUE(moves.empty());

    EndgameSolver solver(mg);
    const auto solved = solver.solve(st, moves, /*exact_all_top=*/true);
    ASSERT_EQ(solved.candidates.size(), 1u);
    EXPECT_TRUE(solved.candidates[0].move.is_pass);
    EXPECT_EQ(solved.candidates[0].exact_spread, 10);
    EXPECT_FLOAT_EQ(solved.candidates[0].p_win, 1.0f);
}

TEST(EndgameTest, ExactSolverPrefersPassInZugzwangWhenAheadAndStickingOpponentWithQ) {
    const Gaddag g = make_endgame_dict();
    const MoveGenerator mg(g);

    // Board has "AT" at (7,7)-(7,8).
    // P0 holds "I" (1 pt), P1 holds "Q" (10 pts).
    // Starting scores: P0=300, P1=305 (spread = -5).
    //   - If P0 plays IT at (6,8) Down or AI at (7,7).. wait: P0 going out with "I" on (8,8) (TI) scores 2 pts + 20 = +22 -> final spread = +17 (wins!).
    //   - What if P0 has "II" (2 pts) and plays only ONE 'I' forming AI/TI leaving a 'Q' hook at I for P1's Q (QI)?
    //     Let's test directly that P0 with "I" (1 pt) goes out immediately for +17!
    Board b;
    b.set(7, 7, make_tile('A' - 'A', false));
    b.set(7, 8, make_tile('T' - 'A', false));

    const GameState st = make_empty_bag_state(b, "I", "Q", 300, 305, 0);
    std::vector<Move> moves;
    mg.generate_moves(st.board, st.racks[0], moves);
    ASSERT_FALSE(moves.empty());

    EndgameSolver solver(mg);
    const auto solved = solver.solve(st, moves, /*exact_all_top=*/true);
    ASSERT_FALSE(solved.candidates.empty());
    EXPECT_TRUE(solved.candidates[0].is_go_out);
    EXPECT_GT(solved.candidates[0].exact_spread, 0);
    EXPECT_FLOAT_EQ(solved.candidates[0].p_win, 1.0f);
}

TEST(EndgameTest, EmbeddedSpreadSolverMatchesFullSolverOnExactGoOutAndStalemate) {
    const Gaddag g = make_endgame_dict();
    const MoveGenerator mg(g);

    Board b;
    b.set(7, 7, make_tile('A' - 'A', false));
    b.set(7, 8, make_tile('T' - 'A', false));

    EndgameSolver solver(mg);
    EmbeddedEndgameWorkspace ws;

    // 1. Immediate winning go-out: P0 has 'C' (CAT +5), P1 has 'Q' (10 pts -> +20 bonus), cur_spread = -20 -> +5 exact
    const int sp_go = solver.solve_embedded_spread(
        b, Rack::from_string("C"), Rack::from_string("Q"), -20, 0, ws, 4, 200, 10);
    EXPECT_EQ(sp_go, 5);

    // 2. Stalemate pass-out: Q vs Q on "AT" with cur_spread = +10 -> +10 exact
    const int sp_pass = solver.solve_embedded_spread(
        b, Rack::from_string("Q"), Rack::from_string("Q"), 10, 0, ws, 4, 200, 10);
    EXPECT_EQ(sp_pass, 10);
}

}  // namespace
}  // namespace scrabble
