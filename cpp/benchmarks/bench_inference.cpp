#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "scrabble/dataset.hpp"
#include "scrabble/evaluator.hpp"
#include "scrabble/features.hpp"
#include "scrabble/gaddag.hpp"
#include "scrabble/game.hpp"
#include "scrabble/movegen.hpp"
#include "scrabble/onnx_evaluator.hpp"

namespace {

using namespace scrabble;

struct LatencyStats {
    double mean_us{0.0};
    double p50_us{0.0};
    double p95_us{0.0};
    double p99_us{0.0};
};

LatencyStats compute_stats(std::vector<double>& samples_us) {
    std::sort(samples_us.begin(), samples_us.end());
    const size_t n = samples_us.size();
    auto pct = [&](double p) {
        const size_t idx = std::min(n - 1, static_cast<size_t>(std::floor(p * static_cast<double>(n - 1))));
        return samples_us[idx];
    };
    const double sum = std::accumulate(samples_us.begin(), samples_us.end(), 0.0);
    return {sum / static_cast<double>(n), pct(0.50), pct(0.95), pct(0.99)};
}

// Read current process VmRSS (resident memory) in MB on Linux.
double read_rss_mb() {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0;
            iss >> kb;
            return kb / 1024.0;
        }
    }
    return 0.0;
}

struct TurnSnapshot {
    GameState state;
    std::vector<Move> moves;
};

// Collect realistic Scrabble turns with their full legal move lists.
std::vector<TurnSnapshot> collect_real_turns(
    const MoveGenerator& movegen,
    size_t target_turns) {
    StaticLeaveEvaluator guide;
    std::vector<TurnSnapshot> turns;
    turns.reserve(target_turns);

    uint64_t seed = 777000ULL;
    std::vector<Move> move_buf;
    move_buf.reserve(1024);

    while (turns.size() < target_turns) {
        GameState state(seed++);
        while (!state.game_over && turns.size() < target_turns) {
            movegen.generate_moves(state.board, state.racks[static_cast<size_t>(state.current_player)], move_buf);
            if (!move_buf.empty()) {
                turns.push_back({state, move_buf});
            }
            const Move chosen = move_buf.empty() ? Move::pass() : guide.select_move(state, move_buf);
            state.step(chosen);
        }
    }
    return turns;
}

void bench_fixed_batches(const OnnxValueEvaluator& eval, int iters) {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    const std::vector<size_t> batch_sizes = {1, 64, 256, 512, 1024};
    std::vector<ValuePrediction> out;

    std::cout << "\n--- Fixed-Batch Pure ONNX Forward Pass (" << iters << " iters/size) ---\n";
    std::cout << std::left << std::setw(10) << "Batch"
              << std::right << std::setw(12) << "p50 (us)"
              << std::setw(12) << "p95 (us)"
              << std::setw(12) << "p99 (us)"
              << std::setw(14) << "us/move"
              << std::setw(16) << "moves/sec" << "\n";

    for (const size_t bs : batch_sizes) {
        std::vector<float> feats(bs * kScalarFeatureDim);
        for (float& v : feats) v = dist(rng);

        // Warmup
        for (int w = 0; w < 15; ++w) eval.infer_batch(feats, bs, out);

        std::vector<double> samples_us;
        samples_us.reserve(static_cast<size_t>(iters));
        for (int i = 0; i < iters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            eval.infer_batch(feats, bs, out);
            const auto t1 = std::chrono::steady_clock::now();
            samples_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }

        const LatencyStats st = compute_stats(samples_us);
        const double us_per_move = st.mean_us / static_cast<double>(bs);
        const double moves_per_sec = (static_cast<double>(bs) * 1e6) / st.mean_us;

        std::cout << std::fixed << std::setprecision(2)
                  << std::left << std::setw(10) << bs
                  << std::right << std::setw(12) << st.p50_us
                  << std::setw(12) << st.p95_us
                  << std::setw(12) << st.p99_us
                  << std::setw(14) << us_per_move
                  << std::setw(16) << std::setprecision(0) << moves_per_sec << "\n";
    }
}

void bench_real_turns(
    const OnnxValueEvaluator& eval,
    const std::vector<TurnSnapshot>& turns) {
    std::vector<float> scores;
    scores.reserve(2048);

    // Warmup
    for (size_t i = 0; i < std::min<size_t>(20, turns.size()); ++i) {
        eval.evaluate_moves(turns[i].state, turns[i].moves, scores);
    }

    std::vector<double> turn_latencies_us;
    turn_latencies_us.reserve(turns.size());
    size_t total_moves = 0;

    const auto wall_t0 = std::chrono::steady_clock::now();
    for (const auto& snap : turns) {
        const auto t0 = std::chrono::steady_clock::now();
        eval.evaluate_moves(snap.state, snap.moves, scores);
        const auto t1 = std::chrono::steady_clock::now();
        turn_latencies_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        total_moves += snap.moves.size();
    }
    const auto wall_t1 = std::chrono::steady_clock::now();

    const LatencyStats st = compute_stats(turn_latencies_us);
    const double total_secs = std::chrono::duration<double>(wall_t1 - wall_t0).count();
    const double avg_moves = static_cast<double>(total_moves) / static_cast<double>(turns.size());

    std::cout << "\n--- Real-Turn End-to-End Selection (Feature Extract + Batched ONNX) ---\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Turns sampled:   " << turns.size() << "  (avg " << avg_moves
              << " legal moves/turn, " << total_moves << " total moves)\n";
    std::cout << "  Turn latency:    mean=" << st.mean_us << " us | p50=" << st.p50_us
              << " us | p95=" << st.p95_us << " us | p99=" << st.p99_us << " us\n";
    std::cout << "  Throughput:      " << std::setprecision(0) << (static_cast<double>(total_moves) / total_secs)
              << " scored moves/sec  (" << std::setprecision(2)
              << (static_cast<double>(turns.size()) / total_secs) << " turns/sec)\n";
    std::cout << "  Process VmRSS:   " << read_rss_mb() << " MB\n";
}

void dump_parity_vectors(
    const OnnxValueEvaluator& eval,
    const std::filesystem::path& data_path,
    size_t count,
    const std::filesystem::path& out_feats_path,
    const std::filesystem::path& out_preds_path) {
    std::ifstream in(data_path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open PositionRecord file: " + data_path.string());
    }

    std::vector<PositionRecord> recs(count);
    in.read(
        reinterpret_cast<char*>(recs.data()),
        static_cast<std::streamsize>(count * sizeof(PositionRecord)));
    const size_t read_count = static_cast<size_t>(in.gcount()) / sizeof(PositionRecord);
    recs.resize(read_count);

    std::vector<float> feats(read_count * kScalarFeatureDim);
    for (size_t i = 0; i < read_count; ++i) {
        extract_scalar_features(recs[i], feats.data() + i * kScalarFeatureDim);
    }

    std::vector<ValuePrediction> preds;
    eval.infer_batch(feats, read_count, preds);

    std::vector<float> flat_preds(read_count * 2);
    for (size_t i = 0; i < read_count; ++i) {
        flat_preds[2 * i] = preds[i].win_logit;
        flat_preds[2 * i + 1] = preds[i].spread_pred;
    }

    std::ofstream f_out(out_feats_path, std::ios::binary | std::ios::trunc);
    f_out.write(
        reinterpret_cast<const char*>(feats.data()),
        static_cast<std::streamsize>(feats.size() * sizeof(float)));

    std::ofstream p_out(out_preds_path, std::ios::binary | std::ios::trunc);
    p_out.write(
        reinterpret_cast<const char*>(flat_preds.data()),
        static_cast<std::streamsize>(flat_preds.size() * sizeof(float)));

    std::cout << "Dumped parity outputs for " << read_count << " records -> "
              << out_feats_path << ", " << out_preds_path << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path model_path = "models/value_mlp.onnx";
    std::filesystem::path dict_path = "data/enable1.txt";
    std::filesystem::path parity_data_path;
    std::filesystem::path parity_feats_path;
    std::filesystem::path parity_preds_path;
    size_t parity_count = 0;
    int ort_threads = 1;
    int iters = 300;
    size_t real_turns = 500;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "--dict" && i + 1 < argc) dict_path = argv[++i];
        else if (arg == "--ort-threads" && i + 1 < argc) ort_threads = std::max(1, std::stoi(argv[++i]));
        else if (arg == "--iters" && i + 1 < argc) iters = std::max(10, std::stoi(argv[++i]));
        else if (arg == "--turns" && i + 1 < argc) real_turns = static_cast<size_t>(std::max(10, std::stoi(argv[++i])));
        else if (arg == "--dump-parity" && i + 4 < argc) {
            parity_data_path = argv[++i];
            parity_count = static_cast<size_t>(std::stoul(argv[++i]));
            parity_feats_path = argv[++i];
            parity_preds_path = argv[++i];
        }
    }

    OnnxEvaluatorConfig cfg;
    cfg.name = model_path.stem().string();
    cfg.intra_op_threads = ort_threads;
    OnnxValueEvaluator eval(model_path, cfg);

    if (parity_count > 0) {
        dump_parity_vectors(eval, parity_data_path, parity_count, parity_feats_path, parity_preds_path);
        return 0;
    }

    const auto model_bytes = std::filesystem::file_size(model_path);
    std::cout << "=== C++ ONNX Runtime Inference Benchmark ===\n";
    std::cout << "  Model:        " << model_path << " (" << (model_bytes / 1024.0) << " KB)\n";
    std::cout << "  ORT threads:  " << ort_threads << "\n";

    bench_fixed_batches(eval, iters);

    Gaddag gaddag;
    gaddag.load_file(dict_path);
    MoveGenerator movegen(gaddag);
    const auto turns = collect_real_turns(movegen, real_turns);
    bench_real_turns(eval, turns);

    return 0;
}
