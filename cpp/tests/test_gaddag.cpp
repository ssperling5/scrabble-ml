#include <gtest/gtest.h>

#include "scrabble/gaddag.hpp"

using namespace scrabble;

TEST(GaddagTest, InsertAndContainsWorksCaseInsensitively) {
    Gaddag g;
    g.insert("CARE");
    g.insert("CAR");
    g.insert("ARE");
    g.insert("QI");

    EXPECT_EQ(g.num_words(), 4u);
    EXPECT_TRUE(g.contains("CARE"));
    EXPECT_TRUE(g.contains("care"));
    EXPECT_TRUE(g.contains("CAR"));
    EXPECT_TRUE(g.contains("ARE"));
    EXPECT_TRUE(g.contains("QI"));

    EXPECT_FALSE(g.contains("CA"));
    EXPECT_FALSE(g.contains("CARES"));
    EXPECT_FALSE(g.contains("A"));
}

TEST(GaddagTest, StoresReversedPrefixRotationsForAnchorTraversal) {
    Gaddag g;
    g.insert("CARE");

    // Verify rotation "AC+RE" (anchor on 'A', walk left to 'C', cross '+', walk right to 'R', terminal 'E')
    uint32_t n = g.next(g.root(), 'A' - 'A');
    ASSERT_NE(n, Gaddag::kInvalidNode);
    n = g.next(n, 'C' - 'A');
    ASSERT_NE(n, Gaddag::kInvalidNode);
    n = g.next(n, Gaddag::kSeparator);
    ASSERT_NE(n, Gaddag::kInvalidNode);
    n = g.next(n, 'R' - 'A');
    ASSERT_NE(n, Gaddag::kInvalidNode);
    EXPECT_TRUE(g.is_terminal(n, 'E' - 'A'));
}
