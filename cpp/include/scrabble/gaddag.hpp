#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string_view>
#include <vector>

#include "scrabble/types.hpp"

namespace scrabble {

// GADDAG (Gordon, 1994): A specialized trie storing every rotated prefix+suffix
// form of every word in the dictionary using a separator symbol '+'.
//
// Example for "CARE":
//   C+ARE
//   AC+RE
//   RAC+E
//   ERAC+
//
// Why this is magic for Scrabble:
//   Starting from ANY anchor square on the board, you walk LEFT (building the
//   reversed prefix), cross the separator '+', and then walk RIGHT (building the
//   suffix) — avoiding nondeterministic backtracking and making move generation
//   dramatically faster than a standard prefix trie or DAWG!
class Gaddag {
public:
    // Symbol indices in GADDAG transitions: 0..25 = 'A'..'Z', 26 = separator '+'
    static constexpr int kSeparator = kAlphabetSize;
    static constexpr int kNumSymbols = kAlphabetSize + 1;
    static constexpr uint32_t kInvalidNode = 0;

    struct Node {
        // Child node index per symbol (0 = no edge). Contiguous flat array for cache speed.
        std::array<uint32_t, kNumSymbols> children{};
        // 26-bit mask of letters that form a complete valid word immediately from this node.
        uint32_t terminal_mask{0};
    };

    Gaddag();

    // Insert a single uppercase word (length 2..15) into the GADDAG.
    void insert(std::string_view word);

    // Load a newline-delimited word list (e.g. data/enable1.txt). Returns words loaded.
    size_t load_file(const std::filesystem::path& path);

    // Check if an exact word exists in the dictionary.
    [[nodiscard]] bool contains(std::string_view word) const noexcept;

    [[nodiscard]] uint32_t root() const noexcept { return 1; }
    [[nodiscard]] uint32_t next(uint32_t node_id, int symbol) const noexcept {
        return nodes_[node_id].children[static_cast<size_t>(symbol)];
    }
    [[nodiscard]] bool is_terminal(uint32_t node_id, int letter_idx) const noexcept {
        return (nodes_[node_id].terminal_mask & (1u << letter_idx)) != 0;
    }
    [[nodiscard]] uint32_t terminal_mask(uint32_t node_id) const noexcept {
        return nodes_[node_id].terminal_mask;
    }

    [[nodiscard]] size_t num_nodes() const noexcept { return nodes_.size(); }
    [[nodiscard]] size_t num_words() const noexcept { return num_words_; }

private:
    void insert_path(std::string_view symbols, int final_letter_idx);

    // Index 0 is reserved as kInvalidNode; root is always index 1.
    std::vector<Node> nodes_;
    size_t num_words_{0};
};

}  // namespace scrabble
