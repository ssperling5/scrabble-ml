#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "scrabble/board.hpp"
#include "scrabble/dataset.hpp"
#include "scrabble/game.hpp"
#include "scrabble/types.hpp"

namespace scrabble {

inline constexpr size_t kLegacyScalarFeatureDim = 62;
inline constexpr size_t kScalarFeatureDim = 74;
inline constexpr size_t kBoardFeatureChannels = 7;

// Flat row-major indices of the 8 Triple Word squares on the 15x15 board:
// (0,0), (0,7), (0,14), (7,0), (7,14), (14,0), (14,7), (14,14).
inline constexpr std::array<size_t, 8> kTripleWordCells = {
    0, 7, 14, 105, 119, 210, 217, 224
};

// Flat row-major indices of the 17 Double Word squares (incl. center star (7,7)).
inline constexpr std::array<size_t, 17> kDoubleWordCells = {
    16, 28, 32, 42, 48, 56, 64, 70, 112, 154, 160, 168, 176, 182, 192, 196, 208
};

// Flat row-major indices of the 12 Triple Letter squares.
inline constexpr std::array<size_t, 12> kTripleLetterCells = {
    20, 24, 76, 80, 84, 88, 136, 140, 144, 148, 200, 204
};

// Precomputed per-turn invariants shared across all M candidate moves on a single turn.
// Avoids recomputing bag/unseen/TW/DW/TL counts or copying the 225-byte Board per candidate move.
struct TurnFeatureContext {
    std::array<float, kAlphabetSize + 1> unseen_norm{};  // unseen_before[i] / kInitialTileCounts[i]
    std::array<uint8_t, kAlphabetSize + 1> unseen_raw{};
    int unseen_total{0};
    int unseen_vowels{0};
    int unseen_nonblanks{0};
    int bag_before{0};
    int base_score_diff{0};            // my_score - opp_score BEFORE the candidate move
    int turn_clamped{0};               // min(state.turn, 255)
    int base_open_tw{0};               // count of empty TW squares BEFORE the candidate move
    int base_open_dw{0};               // count of empty DW squares BEFORE the candidate move
    int base_open_tl{0};               // count of empty TL squares BEFORE the candidate move
    int base_occupied{0};              // total occupied board cells BEFORE the candidate move
    int opp_rack_pts_if_bag_empty{0};  // exact opp rack face pts when bag is empty (from unseen)
};

// Exact scalar feature extraction from a recorded `PositionRecord`.
// Bit-for-bit aligned with `python/scrabble_ml/features.py::extract_scalar_features`.
// Writes `kScalarFeatureDim` (74) float32 values into `out` (prefix [0..61] is legacy v2/v3).
void extract_scalar_features(const PositionRecord& rec, float* out) noexcept;

// Compute per-turn shared feature context from strictly observable information for `mover`.
[[nodiscard]] TurnFeatureContext make_turn_feature_context(
    const GameState& state,
    int mover) noexcept;

// Fast zero-allocation scalar feature extraction for a candidate `move` with post-move `leave`.
// Writes `kScalarFeatureDim` (74) float32 values into `out`.
void extract_candidate_scalar_features(
    const Board& board,
    const TurnFeatureContext& ctx,
    const Move& move,
    const Rack& leave,
    float* out) noexcept;

// Shared helper for 2-ply/3-ply search leaf feature construction: fills extended features
// [61..73] (open/hot TW/DW, open TL, occupancy, leave structure, unseen vowel ratio, phase)
// directly from post-move board (plus optional unapplied `extra_move`), leave, unseen, and bag.
void write_extended_leaf_features(
    const Board& board,
    const Move* extra_move,
    const Rack& leave,
    const std::array<uint8_t, kAlphabetSize + 1>& unseen,
    int bag_after,
    float* out) noexcept;

}  // namespace scrabble
