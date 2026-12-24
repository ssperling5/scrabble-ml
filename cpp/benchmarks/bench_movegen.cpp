#include <chrono>
#include <filesystem>
#include <iostream>
#include <vector>

#include "scrabble/board.hpp"
#include "scrabble/gaddag.hpp"
#include "scrabble/movegen.hpp"

int main(int argc, char** argv) {
    using namespace scrabble;

    const std::filesystem::path dict_path =
        (argc > 1) ? std::filesystem::path(argv[1]) : std::filesystem::path("../data/enable1.txt");

    const auto t0 = std::chrono::steady_clock::now();
    Gaddag gaddag;
    const size_t n_words = gaddag.load_file(dict_path);
    const auto t1 = std::chrono::steady_clock::now();

    const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "Loaded " << n_words << " words into GADDAG ("
              << gaddag.num_nodes() << " nodes) in " << load_ms << " ms\n";

    Board board;
    MoveGenerator movegen(gaddag);
    const Rack rack = Rack::from_string("AEINRST");

    std::vector<Move> moves;
    moves.reserve(1024);

    constexpr int kIters = 1000;
    const auto b0 = std::chrono::steady_clock::now();
    size_t total_moves = 0;
    for (int i = 0; i < kIters; ++i) {
        movegen.generate_moves(board, rack, moves);
        total_moves += moves.size();
    }
    const auto b1 = std::chrono::steady_clock::now();
    const double bench_ms = std::chrono::duration<double, std::milli>(b1 - b0).count();

    std::cout << "Generated " << (total_moves / kIters) << " moves/call across "
              << kIters << " calls in " << bench_ms << " ms ("
              << (bench_ms * 1000.0 / kIters) << " us/call)\n";
    return 0;
}
