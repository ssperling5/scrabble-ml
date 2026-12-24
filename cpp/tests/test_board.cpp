#include <gtest/gtest.h>

#include "scrabble/board.hpp"

using namespace scrabble;

namespace {

Move make_word_move(uint8_t row, uint8_t col, Direction dir, std::string_view word) {
    Move m;
    m.row = row;
    m.col = col;
    m.dir = dir;
    m.word_len = static_cast<uint8_t>(word.size());
    for (size_t i = 0; i < word.size(); ++i) {
        m.tiles[i] = tile_from_char(word[i]);
    }
    return m;
}

}  // namespace

TEST(BoardTest, OpeningMoveHitsCenterDoubleWord) {
    Board b;
    // "CARE" at (7, 7) Across: C(3) + A(1) + R(1) + E(1) = 6, center star DW -> 12
    const Move m = make_word_move(7, 7, Direction::Across, "CARE");
    EXPECT_EQ(b.score_move(m), 12);
    EXPECT_EQ(b.apply_move(m), 12);
    EXPECT_EQ(b.tiles_played(), 4);
}

TEST(BoardTest, PlayedBlankScoresZeroPoints) {
    Board b;
    // Lowercase 'c' denotes a played blank tile (0 pts): c(0) + A(1) + R(1) + E(1) = 3, DW -> 6
    const Move m = make_word_move(7, 7, Direction::Across, "cARE");
    EXPECT_EQ(b.score_move(m), 6);
}

TEST(BoardTest, SevenTileBingoAddsFiftyAfterWordMultiplier) {
    Board b;
    // "RETAINS" at (7, 4) Across: R(1)+E(1)+T(1)+A(1)+I(1)+N(1)+S(1) = 7
    // (7, 7) is DW -> 7 * 2 = 14, plus 50 bingo bonus = 64
    const Move m = make_word_move(7, 4, Direction::Across, "RETAINS");
    EXPECT_EQ(b.score_move(m), 64);
}

TEST(BoardTest, CrossWordAndMultipliersScoreAccurately) {
    Board b;
    // First play "CAT" at (7, 7) Across: C at (7,7), A at (7,8), T at (7,9)
    b.apply_move(make_word_move(7, 7, Direction::Across, "CAT"));

    // Play "AT" at (6, 8) Across -> places 'A' at (6,8) DL? Wait: (6,8) is DL! (6,9) is None!
    // Check bonus layout: (6,6) is DL -> mirrored to (6,8) = DL!
    // Main word "AT": A(1)*2 [at (6,8) DL] + T(1) [at (6,9)] = 3
    // Cross-word 1 at col 8: A(1)*2 [at (6,8) DL] + A(1) [existing (7,8)] = 3
    // Cross-word 2 at col 9: T(1) [at (6,9)] + T(1) [existing (7,9)] = 2
    // Total = 3 + 3 + 2 = 8
    const Move parallel = make_word_move(6, 8, Direction::Across, "AT");
    EXPECT_EQ(b.score_move(parallel), 8);
}

TEST(BoardTest, BonusSquaresDoNotRetriggerOnceOccupied) {
    Board b;
    b.apply_move(make_word_move(7, 7, Direction::Across, "CARE"));
    // Extend vertically through existing 'C' at (7, 7) (center DW already consumed!)
    // "CO" at (7, 7) Down: existing C(3) + new O(1) at (8, 7) = 4 (NOT doubled!)
    const Move ext = make_word_move(7, 7, Direction::Down, "CO");
    EXPECT_EQ(b.score_move(ext), 4);
}

TEST(BoardTest, TransposeSwapsRowsAndCols) {
    Board b;
    b.apply_move(make_word_move(7, 7, Direction::Across, "CARE"));
    const Board t = b.transposed();
    EXPECT_EQ(tile_to_char(t.at(7, 7)), 'C');
    EXPECT_EQ(tile_to_char(t.at(8, 7)), 'A');
    EXPECT_EQ(tile_to_char(t.at(9, 7)), 'R');
    EXPECT_EQ(tile_to_char(t.at(10, 7)), 'E');
    EXPECT_EQ(t.tiles_played(), 4);
}
