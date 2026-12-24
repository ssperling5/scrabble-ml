#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "scrabble/evaluator.hpp"
#include "scrabble/gaddag.hpp"
#include "scrabble/game.hpp"
#include "scrabble/movegen.hpp"
#include "scrabble/onnx_evaluator.hpp"
#include "scrabble/search_evaluator.hpp"

namespace {

using namespace scrabble;

struct TurnSnapshot {
    GameState state;
    std::vector<Move> moves;
};

std::vector<TurnSnapshot> collect_real_turns(const MoveGenerator& movegen, size_t target_turns) {
    StaticLeaveEvaluator guide;
    std::vector<TurnSnapshot> turns;
    turns.reserve(target_turns);

    uint64_t seed = 888000ULL;
    std::vector<Move> move_buf;
    move_buf.reserve(1024);

    while (turns.size() < target_turns) {
        GameState state(seed++);
        while (!state.game_over && turns.size() < target_turns) {
            movegen.generate_all_moves(
                state.board, state.racks[static_cast<size_t>(state.current_player)], state.bag.remaining(), move_buf);
            if (!move_buf.empty()) {
                turns.push_back({state, move_buf});
            }
            const Move chosen = move_buf.empty() ? Move::pass() : guide.select_move(state, move_buf);
            state.step(chosen);
        }
    }
    return turns;
}

void measure_config(
    const MoveGenerator& movegen,
    const OnnxValueEvaluator& leaf,
    const std::vector<TurnSnapshot>& turns,
    int plies,
    int top_m,
    int num_samples,
    int search_threads) {
    SearchConfig cfg;
    cfg.plies = plies;
    cfg.top_m = top_m;
    cfg.num_samples = num_samples;
    cfg.search_threads = search_threads;
    SearchEvaluator search(movegen, leaf, cfg);

    // Warmup
    for (size_t i = 0; i < std::min<size_t>(5, turns.size()); ++i) {
        (void)search.select_move(turns[i].state, turns[i].moves);
    }

    std::vector<double> samples_ms;
    samples_ms.reserve(turns.size());

    for (const auto& snap : turns) {
        const auto t0 = std::chrono::steady_clock::now();
        (void)search.select_move(snap.state, snap.moves);
        const auto t1 = std::chrono::steady_clock::now();
        samples_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    std::sort(samples_ms.begin(), samples_ms.end());
    const size_t n = samples_ms.size();
    auto pct = [&](double p) {
        return samples_ms[std::min(n - 1, static_cast<size_t>(std::floor(p * static_cast<double>(n - 1))))];
    };
    const double mean_ms = std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0) / static_cast<double>(n);

    std::cout << std::fixed << std::setprecision(2)
              << "  " << plies << "ply M=" << std::setw(2) << top_m
              << " K=" << std::setw(2) << num_samples
              << " (" << std::setw(2) << search_threads << "T)"
              << " | mean=" << std::setw(6) << mean_ms << " ms"
              << " | p50=" << std::setw(6) << pct(0.50) << " ms"
              << " | p95=" << std::setw(6) << pct(0.95) << " ms"
              << " | p99=" << std::setw(6) << pct(0.99) << " ms\n";
}

void inspect_game_turns(
    const MoveGenerator& movegen,
    const OnnxValueEvaluator& leaf,
    uint64_t seed,
    int plies,
    int top_m,
    int num_samples,
    int max_turns) {
    StaticLeaveEvaluator static_eval;
    SearchConfig cfg;
    cfg.plies = plies;
    cfg.top_m = top_m;
    cfg.num_samples = num_samples;
    cfg.search_threads = 8;
    SearchEvaluator search(movegen, leaf, cfg);

    GameState state(seed);
    std::vector<Move> moves;
    moves.reserve(1024);

    std::cout << "\n=== Inspecting Game Seed " << seed << " (" << plies << "-ply M=" << top_m
              << " K=" << num_samples << ") ===\n";

    for (int t = 0; t < max_turns && !state.game_over; ++t) {
        const int mover = state.current_player;
        const Rack rack = state.racks[static_cast<size_t>(mover)];
        movegen.generate_all_moves(state.board, rack, state.bag.remaining(), moves);
        if (moves.empty()) {
            state.step(Move::pass());
            continue;
        }

        const Move m_static = static_eval.select_move(state, moves);
        const Rack lv_static = state.leave_after_move(mover, m_static);
        const auto analyzed = search.analyze_moves(state, moves);

        std::cout << "Turn " << t << " P" << mover << " rack=" << rack.to_string()
                  << " score=" << state.scores[0] << "-" << state.scores[1]
                  << " bag=" << state.bag.remaining() << " (" << moves.size() << " legal)\n";
        std::cout << "  StaticLeave: " << m_static.word_string() << " (" << m_static.score
                  << " pts, leave=" << lv_static.to_string() << ")\n";
        for (size_t i = 0; i < std::min<size_t>(3, analyzed.size()); ++i) {
            const auto& r = analyzed[i];
            const Rack lv = state.leave_after_move(mover, r.move);
            std::cout << std::fixed << std::setprecision(1)
                      << "  Search #" << (i + 1) << ":   " << r.move.word_string()
                      << " (" << r.move.score << " pts, leave=" << lv.to_string()
                      << ") | P1=" << (r.p_win_1ply * 100.0f) << "% -> P" << plies << "="
                      << (r.p_win_2ply * 100.0f) << "% | avgOpp=" << r.avg_opp_score << "\n";
        }
        state.step(analyzed[0].move);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path model_path = "models/value_mlp_int8.onnx";
    std::filesystem::path dict_path = "data/enable1.txt";
    size_t num_turns = 120;
    int plies = 3;
    int search_threads = static_cast<int>(std::min<unsigned>(8u, std::max(1u, std::thread::hardware_concurrency())));
    uint64_t inspect_seed = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "--dict" && i + 1 < argc) dict_path = argv[++i];
        else if (arg == "--turns" && i + 1 < argc) num_turns = static_cast<size_t>(std::max(10, std::stoi(argv[++i])));
        else if (arg == "--plies" && i + 1 < argc) plies = std::max(2, std::stoi(argv[++i]));
        else if (arg == "--search-threads" && i + 1 < argc) search_threads = std::max(1, std::stoi(argv[++i]));
        else if (arg == "--inspect-seed" && i + 1 < argc) inspect_seed = std::stoull(argv[++i]);
    }

    Gaddag gaddag;
    gaddag.load_file(dict_path);
    MoveGenerator movegen(gaddag);

    OnnxEvaluatorConfig ocfg;
    ocfg.intra_op_threads = 4;  // Fast batched 1-ply + rollout ONNX eval in live single-turn play
    OnnxValueEvaluator leaf(model_path, ocfg);

    if (inspect_seed > 0) {
        inspect_game_turns(movegen, leaf, inspect_seed, plies, 12, 16, 12);
        return 0;
    }

    const auto turns = collect_real_turns(movegen, num_turns);
    std::cout << "=== Phase 5: " << plies << "-Ply Determinized Search Latency Sweep (" << turns.size()
              << " real ENABLE1 turns, model=" << model_path.filename() << ") ===\n";

    // Measure 1-ply baseline first
    {
        std::vector<double> base_ms;
        base_ms.reserve(turns.size());
        for (size_t i = 0; i < std::min<size_t>(10, turns.size()); ++i) {
            (void)leaf.select_move(turns[i].state, turns[i].moves);
        }
        for (const auto& snap : turns) {
            const auto t0 = std::chrono::steady_clock::now();
            (void)leaf.select_move(snap.state, snap.moves);
            const auto t1 = std::chrono::steady_clock::now();
            base_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(base_ms.begin(), base_ms.end());
        const size_t n = base_ms.size();
        const double mean_ms = std::accumulate(base_ms.begin(), base_ms.end(), 0.0) / static_cast<double>(n);
        std::cout << std::fixed << std::setprecision(2)
                  << "  1-ply ONNX (4T)      "
                  << " | mean=" << std::setw(6) << mean_ms << " ms"
                  << " | p50=" << std::setw(6) << base_ms[n / 2] << " ms"
                  << " | p95=" << std::setw(6) << base_ms[static_cast<size_t>(0.95 * (n - 1))] << " ms"
                  << " | p99=" << std::setw(6) << base_ms[static_cast<size_t>(0.99 * (n - 1))] << " ms\n";
    }

    const std::vector<std::pair<int, int>> configs = {
        {6, 4},
        {8, 8},
        {8, 16},
        {10, 10},
        {12, 12},
        {12, 16},
    };
    for (const auto& [m, k] : configs) {
        measure_config(movegen, leaf, turns, plies, m, k, search_threads);
    }
    return 0;
}
