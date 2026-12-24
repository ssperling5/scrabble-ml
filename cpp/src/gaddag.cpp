#include "scrabble/gaddag.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <stdexcept>
#include <string>

namespace scrabble {

Gaddag::Gaddag() {
    // Index 0 = kInvalidNode, Index 1 = root
    nodes_.reserve(250'000);
    nodes_.emplace_back();
    nodes_.emplace_back();
}

void Gaddag::insert_path(std::string_view symbols, int final_letter_idx) {
    uint32_t curr = root();
    for (char ch : symbols) {
        const int sym = (ch == '+') ? kSeparator : (ch - 'A');
        uint32_t next_id = nodes_[curr].children[static_cast<size_t>(sym)];
        if (next_id == kInvalidNode) {
            next_id = static_cast<uint32_t>(nodes_.size());
            nodes_[curr].children[static_cast<size_t>(sym)] = next_id;
            nodes_.emplace_back();
        }
        curr = next_id;
    }
    nodes_[curr].terminal_mask |= (1u << final_letter_idx);
}

void Gaddag::insert(std::string_view raw_word) {
    std::string word;
    word.reserve(raw_word.size());
    for (unsigned char c : raw_word) {
        if (std::isalpha(c)) {
            word.push_back(static_cast<char>(std::toupper(c)));
        }
    }
    if (word.size() < 2 || word.size() > static_cast<size_t>(kBoardSize)) return;

    // Insert every Gordon (1994) GADDAG rotation for `word`:
    //   For word = "CARE" (len 4):
    //     split=1: prefix="C",   suffix="ARE" -> path "C+AR"  with terminal 'E'
    //     split=2: prefix="AC",  suffix="RE"  -> path "AC+R"  with terminal 'E'
    //     split=3: prefix="RAC", suffix="E"   -> path "RAC+"  with terminal 'E'
    //     split=4: prefix="ERAC",suffix=""    -> path "ERA"   with terminal 'C' (pure left walk)
    const size_t n = word.size();
    std::string buf;
    buf.reserve(n + 1);

    // Rotations with non-empty suffix (crosses '+' into right walk)
    for (size_t split = 1; split < n; ++split) {
        buf.clear();
        for (size_t i = split; i > 0; --i) {
            buf.push_back(word[i - 1]);
        }
        buf.push_back('+');
        for (size_t i = split; i + 1 < n; ++i) {
            buf.push_back(word[i]);
        }
        insert_path(buf, word[n - 1] - 'A');
    }

    // Pure reversed word (when anchor is the final letter of the word — no right suffix needed)
    buf.clear();
    for (size_t i = n; i > 1; --i) {
        buf.push_back(word[i - 1]);
    }
    insert_path(buf, word[0] - 'A');

    ++num_words_;
}

size_t Gaddag::load_file(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Failed to open dictionary file: " + path.string());
    }
    const size_t before = num_words_;
    std::string line;
    while (std::getline(in, line)) {
        // Support both plain word-per-line files (enable1.txt) and NASPA lexicon files
        // with inline definitions ("AA rough, cindery lava [n AAS]") by taking the first token.
        size_t start = 0;
        while (start < line.size() && std::isspace(static_cast<unsigned char>(line[start]))) {
            ++start;
        }
        if (start >= line.size() || line[start] == '#') continue;
        size_t end = start;
        while (end < line.size() && !std::isspace(static_cast<unsigned char>(line[end]))) {
            ++end;
        }
        insert(std::string_view(line).substr(start, end - start));
    }
    return num_words_ - before;
}

bool Gaddag::contains(std::string_view raw_word) const noexcept {
    if (raw_word.size() < 2 || raw_word.size() > static_cast<size_t>(kBoardSize)) return false;

    // Look up via the split=1 form: word[0] + '+' + word[1..n-2], terminal word[n-1]
    auto to_idx = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a';
        return -1;
    };

    const int first = to_idx(raw_word[0]);
    if (first < 0) return false;
    uint32_t curr = next(root(), first);
    if (curr == kInvalidNode) return false;

    curr = next(curr, kSeparator);
    if (curr == kInvalidNode) return false;

    for (size_t i = 1; i + 1 < raw_word.size(); ++i) {
        const int idx = to_idx(raw_word[i]);
        if (idx < 0) return false;
        curr = next(curr, idx);
        if (curr == kInvalidNode) return false;
    }

    const int last = to_idx(raw_word.back());
    return last >= 0 && is_terminal(curr, last);
}

}  // namespace scrabble
