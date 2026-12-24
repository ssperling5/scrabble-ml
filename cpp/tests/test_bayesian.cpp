#include <gtest/gtest.h>

#include <array>
#include <string_view>
#include <vector>

#include "scrabble/bayesian_inference.hpp"
#include "scrabble/gaddag.hpp"
#include "scrabble/game.hpp"
#include "scrabble/movegen.hpp"

namespace scrabble {
namespace {

Gaddag make_bayes_dict() {
    Gaddag g;
    for (const std::string_view w : {
             "AT", "TA", "CAT", "ACT", "BAT", "TAB", "QI", "ZA", "AX", "EX",
             "OX", "XI", "XU", "JO", "KA", "KI", "TO", "GO", "DO", "NO",
             "SO", "ON", "IN", "AN", "AS", "IS", "IT", "TI", "ET", "AE",
             "AI", "OE", "OI", "AA", "AB", "AD", "AG", "AH", "AL", "AM",
             "AR", "AW", "AY", "BA", "BE", "BI", "BO", "BY", "DA", "DE",
             "ED", "EF", "EH", "EL", "EM", "EN", "ER", "ES", "FA", "FE",
             "HA", "HE", "HI", "HM", "HO", "ID", "IF", "LA", "LI", "LO",
             "MA", "ME", "MI", "MM", "MO", "MU", "MY", "NA", "NE", "NU",
             "OD", "OF", "OH", "OM", "OP", "OR", "OS", "OW", "OY", "PA",
             "PE", "PI", "PO", "RE", "SH", "SI", "UH", "UM", "UN", "UP",
             "US", "UT", "WE", "WO", "YA", "YE", "YO",
             "ZAX", "ZAP", "ZAG", "ZIP", "ZIT", "ZOO", "QUIZ", "QUIT",
             "TAX", "TAXI", "EXIT", "APEX", "OXEN", "AXIS", "CATS", "BATS",
             "QUARTZ", "QUARTS", "JAZZ", "FIZZ", "BUZZ"}) {
        g.insert(w);
    }
    return g;
}

TEST(BayesianTest, DownweightsHighScoringTileOpponentFailedToPlay) {
    const Gaddag g = make_bayes_dict();
    const MoveGenerator mg(g);

    // Setup: Board has "AX" at (7,7)-(7,8) and 'I' at (7,9)? Even simpler:
    // Board has 'A' at (7,7) and 'T' at (7,8) (so (7,6) is empty and (7,7) is 'A', (7,8) is 'T').
    // Place 'A' at (7,7), 'T' at (7,8), and 'X' at (7,9)? No, let's place 'A' at (7,7), 'T' at (7,8),
    // and have P0 play a tiny 2-point 1-tile move "AT" -> "TA" at (8,7) ('T' at (8,7) forming AT Down? Wait: (7,7)=A, (8,7)=T = AT Down, 2 pts!).
    // Meanwhile, (0,7) is TW? Even simpler: (7,14) is TW! Put 'A' at (7,13) so 'Z' at (7,14) forms "AZ"? No, "ZA" at (7,13)-(7,14) if (7,14)='A' and (7,13) empty, or (7,13)='A' and (7,12) empty -> 'Z' at (7,12) forms ZA (11 pts), and put 'X' on (7,14) TW: if (7,13)='A', 'Z' at (7,14) forms... wait: "AX" at (7,13)-(7,14) hits (7,14) TW for (1+8)*3 = 27 points!!
    Board b_before;
    b_before.set(7, 12, make_tile('T' - 'A', false));
    b_before.set(7, 13, make_tile('A' - 'A', false));

    // P0 plays 1 tile 'E' at (8,12) forming "TE" Down for 2 points (draws 1 tile).
    // If P0 had been holding 'X' (or 'Z' -> ZAX!), P0 could have played "AX" Across at (7,13)-(7,14)
    // hitting (7,14) Triple Word for (1+8)*3 = 27+ points instead of 2-pt "TE"!
    GameState st;
    st.board = b_before;
    st.racks[0] = Rack::from_string("EEIIOOU");  // Actual hidden rack (no X!)
    st.racks[1] = Rack::from_string("AEINRST");
    std::array<uint8_t, kAlphabetSize + 1> bcnt{};
    bcnt['X' - 'A'] = 1;
    bcnt['A' - 'A'] = 2;
    bcnt['E' - 'A'] = 2;
    bcnt['I' - 'A'] = 2;
    st.bag = TileBag::from_counts(bcnt, 42);
    st.scores = {200, 200};
    st.current_player = 0;
    st.turn = 10;

    // P0 plays TE at (7,12)-(8,12) Down (1 tile 'E' placed at (8,12))
    Move m_te{};
    m_te.row = 7;
    m_te.col = 12;
    m_te.dir = Direction::Down;
    m_te.word_len = 2;
    m_te.tiles_placed = 1;
    m_te.tiles[0] = make_tile('T' - 'A', false);
    m_te.tiles[1] = make_tile('E' - 'A', false);
    m_te.score = static_cast<int16_t>(st.board.score_move(m_te));
    st.step(m_te);

    // Now it's P1's turn! P1 observes unseen = {X:1, E:3, I:4, O:2, U:1, A:2} (13 tiles, 7 on P0 rack, 6 in bag).
    // Uniform prior P(X on P0's rack) = 7/13 = 53.8%.
    // Bayesian SIR should sharply DOWN-WEIGHT X being on P0's rack because P0 passed up 27-pt "AX" on TW!
    BayesianConfig bcfg;
    bcfg.temperature = 8.0f;
    bcfg.pool_multiplier = 8;
    bcfg.max_pool = 256;
    BayesianRackSampler sampler(mg, bcfg);
    const auto belief = sampler.sample_worlds(st, 32, 12345ULL);

    EXPECT_TRUE(belief.active);
    EXPECT_EQ(belief.worlds.size(), 32u);
    const float p_x_prior = belief.prior_opp_prob;
    const float p_x_post = belief.tile_on_opp_prob['X' - 'A'];
    EXPECT_LT(p_x_post, p_x_prior - 0.15f)
        << "Expected Bayesian SIR to down-weight X on opponent rack: prior=" << p_x_prior
        << " post=" << p_x_post;
}

TEST(BayesianTest, FallsBackCleanlyWhenOpponentEmptiedWholeRackOrBagIsEmpty) {
    const Gaddag g = make_bayes_dict();
    const MoveGenerator mg(g);

    GameState st(42);
    BayesianRackSampler sampler(mg);

    // Turn 0: no previous opponent move -> inactive uniform fallback
    const auto b0 = sampler.sample_worlds(st, 16, 100ULL);
    EXPECT_FALSE(b0.active);
    EXPECT_EQ(b0.worlds.size(), 16u);
    for (const auto& w : b0.worlds) {
        EXPECT_EQ(w.opp_rack.total, 7);
        EXPECT_EQ(w.bag_len, 86);
    }

    // Empty bag -> exact deterministic K=1 world
    st.bag = TileBag::from_counts({}, 1);
    const auto b_empty = sampler.sample_worlds(st, 16, 100ULL);
    EXPECT_FALSE(b_empty.active);
    ASSERT_EQ(b_empty.worlds.size(), 1u);
    EXPECT_EQ(b_empty.worlds[0].opp_rack.counts, st.racks[1].counts);
}

}  // namespace
}  // namespace scrabble
