#include <gtest/gtest.h>

#include <algorithm>
#include <set>
#include <tuple>
#include <vector>

#include "scrabble/board.hpp"
#include "scrabble/gaddag.hpp"
#include "scrabble/movegen.hpp"

using namespace scrabble;

namespace {

constexpr uint32_t bit(char ch) noexcept {
    return 1u << static_cast<uint32_t>(ch - 'A');
}

using MoveKey = std::tuple<uint8_t, uint8_t, uint8_t, std::string>;

MoveKey move_key(const Move& m) {
    return {m.row, m.col, static_cast<uint8_t>(m.dir), m.word_string()};
}

void assert_no_duplicates(const std::vector<Move>& moves) {
    std::set<MoveKey> seen;
    for (const auto& m : moves) {
        const auto key = move_key(m);
        EXPECT_TRUE(seen.insert(key).second)
            << "Duplicate move generated: " << m.word_string()
            << " at (" << int(m.row) << "," << int(m.col) << ")";
    }
}

}  // namespace

TEST(CrossCheckTest, EmptyBoardAllowsAllLettersEverywhere) {
    Gaddag g;
    g.insert("AT");
    Board b;
    MoveGenerator mg(g);

    const auto masks = mg.compute_cross_checks(b);
    for (size_t i = 0; i < kNumCells; ++i) {
        EXPECT_EQ(masks[i], kAllLettersMask);
    }
}

TEST(CrossCheckTest, VerticalNeighborRestrictsToValidTwoLetterWords) {
    Gaddag g;
    g.insert("AT");
    g.insert("AX");
    g.insert("AN");
    g.insert("CAT");

    Board b;
    b.set(7, 7, tile_from_char('A'));

    MoveGenerator mg(g);
    const auto masks = mg.compute_cross_checks(b);

    // Below 'A' at (8, 7): only T, X, N form valid vertical words (AT, AX, AN)
    EXPECT_EQ(masks[Board::index(8, 7)], bit('T') | bit('X') | bit('N'));

    // Above 'A' at (6, 7): no 2-letter word in this mini dict ends in 'A' -> 0 (blocked!)
    EXPECT_EQ(masks[Board::index(6, 7)], 0u);

    // Horizontally adjacent (7, 8) has NO vertical neighbors -> all letters still allowed
    EXPECT_EQ(masks[Board::index(7, 8)], kAllLettersMask);
}

TEST(CrossCheckTest, SandwichedBetweenPrefixAndSuffix) {
    Gaddag g;
    g.insert("CAT");
    g.insert("COT");
    g.insert("CUT");
    g.insert("CAR");

    Board b;
    b.set(6, 7, tile_from_char('C'));
    b.set(8, 7, tile_from_char('T'));

    MoveGenerator mg(g);
    const auto masks = mg.compute_cross_checks(b);

    // Cell (7, 7) bridges 'C' above and 'T' below -> only A, O, U
    EXPECT_EQ(masks[Board::index(7, 7)], bit('A') | bit('O') | bit('U'));
}

TEST(CrossCheckTest, PlayedBlankActsAsItsDesignatedLetter) {
    Gaddag g;
    g.insert("CAT");
    g.insert("COT");

    Board b;
    // Lowercase 'c' is a played blank representing 'C' (bit 7 set!)
    b.set(6, 7, tile_from_char('c'));
    b.set(8, 7, tile_from_char('T'));

    MoveGenerator mg(g);
    const auto masks = mg.compute_cross_checks(b);

    EXPECT_EQ(masks[Board::index(7, 7)], bit('A') | bit('O'));
}

TEST(CrossCheckTest, MultiLetterPrefixAndSuffix) {
    Gaddag g;
    g.insert("SCATS");
    g.insert("SCOTS");
    g.insert("SCUTS");

    Board b;
    b.set(5, 7, tile_from_char('S'));
    b.set(6, 7, tile_from_char('C'));
    b.set(8, 7, tile_from_char('T'));
    b.set(9, 7, tile_from_char('S'));

    MoveGenerator mg(g);
    const auto masks = mg.compute_cross_checks(b);

    EXPECT_EQ(masks[Board::index(7, 7)], bit('A') | bit('O') | bit('U'));
}

TEST(MoveGenTest, EmptyBoardGeneratesOpeningMovesCoveringCenter) {
    Gaddag g;
    g.insert("CAT");
    g.insert("ACT");
    g.insert("AT");

    Board b;
    MoveGenerator mg(g);
    std::vector<Move> moves;
    mg.generate_moves(b, Rack::from_string("CAT"), moves);

    assert_no_duplicates(moves);
    // CAT at cols 5,6,7 (3) + ACT at cols 5,6,7 (3) + AT at cols 6,7 (2) = 8 moves
    EXPECT_EQ(moves.size(), 8u);

    for (const auto& m : moves) {
        EXPECT_EQ(m.dir, Direction::Across);
        EXPECT_EQ(m.row, kCenterPos);
        EXPECT_LE(m.col, kCenterPos);
        EXPECT_GE(m.col + m.word_len - 1, kCenterPos);
        EXPECT_EQ(m.score, b.score_move(m));
    }
}

TEST(MoveGenTest, GeneratesAcrossAndDownHooksRespectingCrossChecks) {
    Gaddag g;
    for (const char* w : {"CAT", "CATS", "SAT", "AT", "AS", "TA"}) {
        g.insert(w);
    }

    Board b;
    b.set(7, 7, tile_from_char('C'));
    b.set(7, 8, tile_from_char('A'));
    b.set(7, 9, tile_from_char('T'));

    MoveGenerator mg(g);
    std::vector<Move> moves;
    mg.generate_moves(b, Rack::from_string("S"), moves);

    assert_no_duplicates(moves);
    // Only legal plays for rack "S":
    //   1. "CATS" at (7, 7) Across (score 6)
    //   2. "AS"   at (7, 8) Down   (places 'S' on (8, 8) DL -> score 3)
    ASSERT_EQ(moves.size(), 2u);

    std::set<MoveKey> keys;
    for (const auto& m : moves) {
        keys.insert(move_key(m));
        if (m.word_string() == "CATS") EXPECT_EQ(m.score, 6);
        if (m.word_string() == "AS") EXPECT_EQ(m.score, 3);
    }
    EXPECT_TRUE(keys.count({7, 7, static_cast<uint8_t>(Direction::Across), "CATS"}));
    EXPECT_TRUE(keys.count({7, 8, static_cast<uint8_t>(Direction::Down), "AS"}));
}

TEST(MoveGenTest, BlankTileMatchesAnyLetterWithZeroPoints) {
    Gaddag g;
    g.insert("QZ");
    g.insert("ZA");

    Board b;
    MoveGenerator mg(g);
    std::vector<Move> moves;
    mg.generate_moves(b, Rack::from_string("Q?"), moves);

    assert_no_duplicates(moves);
    ASSERT_EQ(moves.size(), 2u);  // "Qz" at (7, 6) and (7, 7)
    for (const auto& m : moves) {
        EXPECT_EQ(m.word_string(), "Qz");
        EXPECT_EQ(m.score, 20);  // Q(10) + blank(0), doubled on center DW
    }
}

TEST(MoveGenTest, FindsSevenTileBingoAndHitsDoubleLetter) {
    Gaddag g;
    for (const char* w : {"RETAINS", "RAT", "TAR", "SAT"}) {
        g.insert(w);
    }

    Board b;
    MoveGenerator mg(g);
    const Move best = mg.best_greedy_move(b, Rack::from_string("AEINRST"));

    EXPECT_FALSE(best.is_pass);
    EXPECT_EQ(best.word_string(), "RETAINS");
    EXPECT_EQ(best.tiles_placed, 7);
    // Starting at col 3 (DL) or ending at col 11 (DL): (7 + 1) * 2 (DW) + 50 (bingo) = 66
    EXPECT_EQ(best.score, 66);
}

TEST(MoveGenTest, NoDuplicateMovesAcrossMultipleAnchorsInSameRow) {
    Gaddag g;
    for (const char* w : {"TORT", "SORT", "ROTS", "AT", "AS", "AR", "AO", "ET", "ES", "ER", "EO"}) {
        g.insert(w);
    }

    Board b;
    // Two separate tiles above row 7 create two anchors on row 7: (7, 6) and (7, 9)
    b.set(6, 6, tile_from_char('A'));
    b.set(6, 9, tile_from_char('E'));

    MoveGenerator mg(g);
    std::vector<Move> moves;
    mg.generate_moves(b, Rack::from_string("TROS"), moves);

    assert_no_duplicates(moves);
    EXPECT_FALSE(moves.empty());
}
