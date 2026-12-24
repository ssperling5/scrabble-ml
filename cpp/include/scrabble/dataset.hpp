#pragma once

#include <array>
#include <cstdint>
#include <type_traits>

#include "scrabble/types.hpp"

namespace scrabble {

// Fixed-size, trivially-copyable binary record for PyTorch `np.memmap` loading.
// Represents the exact post-move observable state from the moving player's perspective,
// paired with the final game outcome labels (filled once the game finishes).
//
// Matching Python NumPy structured dtype:
//   np.dtype([
//       ("board",         np.uint8,   (225,)),
//       ("leave_counts",  np.uint8,   (27,)),
//       ("unseen_counts", np.uint8,   (27,)),
//       ("bag_remaining", np.uint8),
//       ("turn",          np.uint8),
//       ("won",           np.uint8),     # 2 = win, 1 = tie, 0 = loss
//       ("score_diff",    np.int16),     # my_score - opp_score right after move
//       ("final_spread",  np.int16),     # my_final_score - opp_final_score
//   ], align=False)
#pragma pack(push, 1)
struct PositionRecord {
    std::array<uint8_t, kNumCells> board{};          // 225 bytes
    std::array<uint8_t, kAlphabetSize + 1> leave{};  //  27 bytes
    std::array<uint8_t, kAlphabetSize + 1> unseen{}; //  27 bytes
    uint8_t bag_remaining{0};                        //   1 byte
    uint8_t turn{0};                                 //   1 byte
    uint8_t won{0};                                  //   1 byte  (2=win, 1=tie, 0=loss)
    int16_t score_diff{0};                           //   2 bytes
    int16_t final_spread{0};                         //   2 bytes
};
#pragma pack(pop)

static_assert(sizeof(PositionRecord) == 286, "PositionRecord must stay packed at exactly 286 bytes");
static_assert(std::is_trivially_copyable_v<PositionRecord>, "PositionRecord must be memcpy-safe");

}  // namespace scrabble
