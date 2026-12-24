#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace scrabble {

inline constexpr int kBoardSize = 15;
inline constexpr int kNumCells = kBoardSize * kBoardSize;  // 225
inline constexpr int kCenterPos = 7;
inline constexpr int kRackCapacity = 7;
inline constexpr int kAlphabetSize = 26;
inline constexpr int kBlankIndex = 26;  // Rack/bag index for unplayed blank '?'
inline constexpr int kBingoBonus = 50;

// Compact 1-byte board tile encoding:
//   0                -> empty cell
//   1..26            -> normal letter 'A'..'Z'
//   0x80 | (1..26)   -> played blank tile designated as 'A'..'Z' (scores 0 pts)
using Tile = uint8_t;

inline constexpr Tile kEmptyTile = 0;
inline constexpr uint8_t kBlankMask = 0x80;
inline constexpr uint8_t kLetterMask = 0x1F;

// Official English Scrabble letter points (A..Z)
inline constexpr std::array<int, kAlphabetSize> kLetterPoints = {
    1, 3, 3, 2, 1, 4, 2, 4, 1, 8,  // A-J
    5, 1, 3, 1, 1, 3, 10, 1, 1, 1, // K-T
    1, 4, 4, 8, 4, 10              // U-Z
};

// Official English Scrabble 100-tile bag distribution (A..Z, then '?')
inline constexpr std::array<uint8_t, kAlphabetSize + 1> kInitialTileCounts = {
    9, 2, 2, 4, 12, 2, 3, 2, 9, 1, // A-J
    1, 4, 2, 6, 8,  2, 1, 6, 4, 6, // K-T
    4, 2, 2, 1, 2,  1, 2           // U-Z, Blank(?)
};

[[nodiscard]] constexpr bool is_empty(Tile t) noexcept { return t == kEmptyTile; }
[[nodiscard]] constexpr bool is_blank_tile(Tile t) noexcept { return (t & kBlankMask) != 0; }

// Returns 0..25 for a non-empty tile
[[nodiscard]] constexpr int tile_letter_idx(Tile t) noexcept {
    return static_cast<int>((t & kLetterMask) - 1);
}

[[nodiscard]] constexpr Tile make_tile(int letter_idx, bool is_blank = false) noexcept {
    const auto base = static_cast<Tile>(letter_idx + 1);
    return is_blank ? static_cast<Tile>(base | kBlankMask) : base;
}

[[nodiscard]] constexpr Tile tile_from_char(char c) noexcept {
    if (c >= 'A' && c <= 'Z') return make_tile(c - 'A', false);
    if (c >= 'a' && c <= 'z') return make_tile(c - 'a', true);  // lowercase denotes played blank
    return kEmptyTile;
}

[[nodiscard]] constexpr char tile_to_char(Tile t) noexcept {
    if (is_empty(t)) return '.';
    const int idx = tile_letter_idx(t);
    return static_cast<char>((is_blank_tile(t) ? 'a' : 'A') + idx);
}

[[nodiscard]] constexpr int tile_points(Tile t) noexcept {
    if (is_empty(t) || is_blank_tile(t)) return 0;
    return kLetterPoints[static_cast<size_t>(tile_letter_idx(t))];
}

enum class Bonus : uint8_t {
    None = 0,
    DL,  // Double Letter
    TL,  // Triple Letter
    DW,  // Double Word (includes center star)
    TW   // Triple Word
};

// Standard 15x15 Scrabble bonus square layout
inline constexpr std::array<std::array<Bonus, kBoardSize>, kBoardSize> kBonusGrid = []() {
    using B = Bonus;
    std::array<std::array<B, kBoardSize>, kBoardSize> g{};
    const auto mirror = [&](int r, int c, B b) {
        g[r][c] = b;
        g[r][kBoardSize - 1 - c] = b;
        g[kBoardSize - 1 - r][c] = b;
        g[kBoardSize - 1 - r][kBoardSize - 1 - c] = b;
    };

    // Triple Word
    mirror(0, 0, B::TW);
    mirror(0, 7, B::TW);
    mirror(7, 0, B::TW);

    // Double Word (diagonals + center star)
    for (int i = 1; i <= 4; ++i) mirror(i, i, B::DW);
    g[kCenterPos][kCenterPos] = B::DW;

    // Triple Letter
    mirror(1, 5, B::TL);
    mirror(5, 1, B::TL);
    mirror(5, 5, B::TL);

    // Double Letter
    mirror(0, 3, B::DL);
    mirror(3, 0, B::DL);
    mirror(2, 6, B::DL);
    mirror(6, 2, B::DL);
    mirror(3, 7, B::DL);
    mirror(7, 3, B::DL);
    mirror(6, 6, B::DL);

    return g;
}();

enum class Direction : uint8_t {
    Across = 0,
    Down = 1
};

// Fixed-size, zero-allocation rack representation (counts for A..Z + blank)
struct Rack {
    std::array<uint8_t, kAlphabetSize + 1> counts{};
    uint8_t total{0};

    void add(int idx) noexcept {
        ++counts[static_cast<size_t>(idx)];
        ++total;
    }

    bool remove(int idx) noexcept {
        if (counts[static_cast<size_t>(idx)] == 0) return false;
        --counts[static_cast<size_t>(idx)];
        --total;
        return true;
    }

    [[nodiscard]] bool empty() const noexcept { return total == 0; }

    [[nodiscard]] static Rack from_string(std::string_view s) noexcept {
        Rack r;
        for (char c : s) {
            if (c == '?' || c == '_') {
                r.add(kBlankIndex);
            } else if (c >= 'A' && c <= 'Z') {
                r.add(c - 'A');
            } else if (c >= 'a' && c <= 'z') {
                r.add(c - 'a');
            }
        }
        return r;
    }

    [[nodiscard]] std::string to_string() const {
        std::string out;
        out.reserve(total);
        for (int i = 0; i < kAlphabetSize; ++i) {
            out.append(counts[static_cast<size_t>(i)], static_cast<char>('A' + i));
        }
        out.append(counts[kBlankIndex], '?');
        return out;
    }
};

// Compact, cache-friendly move struct (zero heap allocations inside move generation!)
// - Normal word play: `tiles[0..word_len-1]` holds the full word played along `dir`
//   starting at (row, col); positions already occupied match the existing board tile.
// - Tile exchange (`is_exchange == true`): `tiles[0..word_len-1]` holds the sorted rack
//   tile indices (0..25 = A..Z, 26 = blank '?') returned to the bag (requires bag >= 7).
struct Move {
    uint8_t row{0};
    uint8_t col{0};
    Direction dir{Direction::Across};
    uint8_t word_len{0};
    uint8_t tiles_placed{0};
    int16_t score{0};
    bool is_pass{false};
    bool is_exchange{false};
    std::array<Tile, kBoardSize> tiles{};

    [[nodiscard]] std::string exchange_tiles_string() const {
        if (!is_exchange) return {};
        std::string s;
        s.reserve(word_len);
        for (uint8_t i = 0; i < word_len; ++i) {
            const uint8_t idx = tiles[i];
            s.push_back(idx == kBlankIndex ? '?' : static_cast<char>('A' + idx));
        }
        return s;
    }

    [[nodiscard]] std::string word_string() const {
        if (is_pass) return "(PASS)";
        if (is_exchange) return "(EXCH " + exchange_tiles_string() + ")";
        std::string s;
        s.reserve(word_len);
        for (uint8_t i = 0; i < word_len; ++i) {
            s.push_back(tile_to_char(tiles[i]));
        }
        return s;
    }

    [[nodiscard]] static Move pass() noexcept {
        Move m;
        m.is_pass = true;
        return m;
    }

    [[nodiscard]] static Move exchange(std::span<const uint8_t> tile_indices) noexcept {
        Move m;
        m.is_exchange = true;
        const size_t n = std::min<size_t>(tile_indices.size(), static_cast<size_t>(kRackCapacity));
        m.word_len = static_cast<uint8_t>(n);
        m.tiles_placed = static_cast<uint8_t>(n);
        for (size_t i = 0; i < n; ++i) {
            m.tiles[i] = tile_indices[i];
        }
        std::sort(m.tiles.begin(), m.tiles.begin() + static_cast<ptrdiff_t>(n));
        return m;
    }

    [[nodiscard]] static Move exchange_from_string(std::string_view letters) noexcept {
        std::array<uint8_t, kRackCapacity> buf{};
        size_t n = 0;
        for (char c : letters) {
            if (n >= static_cast<size_t>(kRackCapacity)) break;
            if (c == '?' || c == '_') buf[n++] = static_cast<uint8_t>(kBlankIndex);
            else if (c >= 'A' && c <= 'Z') buf[n++] = static_cast<uint8_t>(c - 'A');
            else if (c >= 'a' && c <= 'z') buf[n++] = static_cast<uint8_t>(c - 'a');
        }
        return exchange(std::span<const uint8_t>(buf.data(), n));
    }
};

}  // namespace scrabble
