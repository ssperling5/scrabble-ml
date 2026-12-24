#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "scrabble/dataset.hpp"
#include "scrabble/evaluator.hpp"
#include "scrabble/gaddag.hpp"
#include "scrabble/game.hpp"
#include "scrabble/movegen.hpp"
#ifdef SCRABBLE_WITH_ONNXRUNTIME
#include "scrabble/onnx_evaluator.hpp"
#include "scrabble/search_evaluator.hpp"
#endif

namespace {

using namespace scrabble;

std::atomic<bool> g_stop_requested{false};

void handle_stop_signal(int /*sig*/) noexcept {
    g_stop_requested.store(true, std::memory_order_relaxed);
}

struct GameResult {
    int score0{0};
    int score1{0};
    int turns{0};
};

// Owns an evaluator plus any backing OnnxValueEvaluator (e.g. for SearchEvaluator).
struct EvaluatorBundle {
    std::unique_ptr<OnnxValueEvaluator> backing_onnx;
    std::unique_ptr<MoveEvaluator> evaluator;
};

EvaluatorBundle make_evaluator(
    std::string_view spec,
    const MoveGenerator& movegen,
    int ort_threads,
    float spread_weight,
    int default_top_m,
    int default_samples,
    int plies,
    int search_threads,
    float opp_reply_weight,
    float opp_leave_weight) {
    EvaluatorBundle bundle;
    if (spec == "greedy") {
        bundle.evaluator = std::make_unique<GreedyEvaluator>();
        return bundle;
    }
    if (spec == "leave") {
        bundle.evaluator = std::make_unique<StaticLeaveEvaluator>();
        return bundle;
    }
    if (spec == "synergy") {
        bundle.evaluator = std::make_unique<SynergyLeaveEvaluator>();
        return bundle;
    }
    if (spec == "leavemlp") {
        bundle.evaluator = std::make_unique<LeaveMLPEvaluator>();
        return bundle;
    }
#ifdef SCRABBLE_WITH_ONNXRUNTIME
    constexpr std::string_view kOnnxPrefix = "onnx:";
    if (spec.starts_with(kOnnxPrefix)) {
        const std::filesystem::path model_path(spec.substr(kOnnxPrefix.size()));
        OnnxEvaluatorConfig cfg;
        cfg.name = "ONNX(" + model_path.stem().string() + ")";
        cfg.intra_op_threads = ort_threads;
        cfg.inter_op_threads = 1;
        cfg.spread_weight = spread_weight;
        bundle.evaluator = std::make_unique<OnnxValueEvaluator>(model_path, std::move(cfg));
        return bundle;
    }

    // Syntax: search:<model.onnx>[:M:K] (Phase 7.5+8: 2-stage PEG + Endgame + Bayesian SIR)
    //     OR  search_nobayes:<model.onnx>[:M:K] (Phase 7.5 uniform sampling, for Phase 8 A/B ablation)
    //     OR  search_raw:<model.onnx>[:M:K] (pure 2/3-ply without Phase 7/8, for baseline A/B ablation)
    constexpr std::string_view kSearchPrefix = "search:";
    constexpr std::string_view kSearchNoBayesPrefix = "search_nobayes:";
    constexpr std::string_view kSearchRawPrefix = "search_raw:";
    if (spec.starts_with(kSearchPrefix) || spec.starts_with(kSearchNoBayesPrefix) || spec.starts_with(kSearchRawPrefix)) {
        const bool is_raw = spec.starts_with(kSearchRawPrefix);
        const bool is_nobayes = spec.starts_with(kSearchNoBayesPrefix);
        const size_t pfx_len = is_raw ? kSearchRawPrefix.size()
                                      : (is_nobayes ? kSearchNoBayesPrefix.size() : kSearchPrefix.size());
        std::string rest(spec.substr(pfx_len));
        int top_m = default_top_m;
        int samples = default_samples;

        // Parse optional trailing :M:K
        const size_t c1 = rest.find(':');
        std::string model_str = rest;
        if (c1 != std::string::npos) {
            model_str = rest.substr(0, c1);
            const size_t c2 = rest.find(':', c1 + 1);
            if (c2 != std::string::npos) {
                top_m = std::stoi(rest.substr(c1 + 1, c2 - c1 - 1));
                samples = std::stoi(rest.substr(c2 + 1));
            } else {
                top_m = std::stoi(rest.substr(c1 + 1));
            }
        }

        const std::filesystem::path model_path(model_str);
        OnnxEvaluatorConfig ocfg;
        ocfg.name = "ONNX(" + model_path.stem().string() + ")";
        ocfg.intra_op_threads = ort_threads;
        ocfg.inter_op_threads = 1;
        ocfg.spread_weight = spread_weight;
        bundle.backing_onnx = std::make_unique<OnnxValueEvaluator>(model_path, std::move(ocfg));

        SearchConfig scfg;
        const std::string tag = is_raw ? "SearchRaw(" : (is_nobayes ? "SearchV4Uniform(" : "SearchV4Bayes(");
        scfg.name = tag + model_path.stem().string() + "," +
                    std::to_string(plies) + "ply,M=" + std::to_string(top_m) + ",K=" + std::to_string(samples) + ")";
        scfg.top_m = top_m;
        scfg.num_samples = samples;
        scfg.plies = plies;
        scfg.search_threads = search_threads;
        scfg.opp_reply_weight = opp_reply_weight;
        scfg.opp_leave_weight = opp_leave_weight;
        scfg.use_endgame_solver = !is_raw;
        scfg.use_pre_endgame = !is_raw;
        scfg.use_bayesian_inference = (!is_raw && !is_nobayes);
        bundle.evaluator = std::make_unique<SearchEvaluator>(movegen, *bundle.backing_onnx, std::move(scfg));
        return bundle;
    }
#else
    (void)movegen;
    (void)ort_threads;
    (void)spread_weight;
    (void)default_top_m;
    (void)default_samples;
    (void)plies;
    (void)search_threads;
    (void)opp_reply_weight;
    (void)opp_leave_weight;
#endif
    throw std::invalid_argument(
        "Unknown evaluator spec '" + std::string(spec) +
        "'. Expected 'greedy', 'leave', 'onnx:<model.onnx>', or 'search:<model.onnx>[:M:K]'.");
}

GameResult play_single_game(
    const MoveGenerator& movegen,
    const MoveEvaluator& p0,
    const MoveEvaluator& p1,
    uint64_t seed,
    std::vector<Move>& move_buf,
    std::vector<float>& score_buf,
    std::vector<PositionRecord>* record_out = nullptr,
    double explore_eps = 0.0) {
    GameState state(seed);
    std::mt19937_64 rng(seed ^ 0x9E3779B97F4A7C15ULL);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    std::vector<std::pair<int, PositionRecord>> pending;
    if (record_out) pending.reserve(32);

    while (!state.game_over) {
        const int mover = state.current_player;
        const MoveEvaluator& eval = (mover == 0) ? p0 : p1;

        movegen.generate_all_moves(
            state.board, state.racks[static_cast<size_t>(mover)], state.bag.remaining(), move_buf);

        Move chosen = Move::pass();
        if (!move_buf.empty()) {
            // Skip random exploration when bag == 0 so alpha-beta endgame labels stay exact!
            if (!state.bag.empty() && explore_eps > 0.0 && uni(rng) < explore_eps) {
                // Mild exploration: pick randomly among top-3 moves using batched evaluation
                eval.evaluate_moves(state, move_buf, score_buf);
                struct Scored {
                    float val;
                    size_t idx;
                };
                std::vector<Scored> scored;
                scored.reserve(move_buf.size());
                for (size_t i = 0; i < move_buf.size(); ++i) {
                    scored.push_back({score_buf[i], i});
                }
                const size_t k = std::min<size_t>(3, scored.size());
                std::partial_sort(
                    scored.begin(), scored.begin() + static_cast<ptrdiff_t>(k), scored.end(),
                    [](const Scored& a, const Scored& b) { return a.val > b.val; });
                std::uniform_int_distribution<size_t> pick(0, k - 1);
                chosen = move_buf[scored[pick(rng)].idx];
            } else {
                chosen = eval.select_move(state, move_buf);
            }
        }

        // Capture post-move leave AND pre-draw observable unseen counts BEFORE rack refill!
        // Why pre-draw `unseen`? Calling `unseen_counts(mover)` AFTER `state.step()` leaks
        // which tiles `mover` just drew from the bag, causing train/inference skew (and
        // over-rewarding exchanges that return bad tiles to `unseen`). Capturing pre-draw
        // unseen counts matches live inference bit-for-bit with zero hidden-bag leakage!
        const Rack leave = state.leave_after_move(mover, chosen);
        auto unseen_obs = state.unseen_counts(mover);
        if (chosen.is_exchange && chosen.word_len > 0) {
            for (uint8_t i = 0; i < chosen.word_len; ++i) {
                if (chosen.tiles[i] <= kBlankIndex) ++unseen_obs[chosen.tiles[i]];
            }
        }
        const int turn_before = state.turn;
        state.step(chosen);

        if (record_out && !state.game_over) {
            PositionRecord rec{};
            rec.board = state.board.cells();
            rec.leave = leave.counts;
            rec.unseen = unseen_obs;
            rec.bag_remaining = static_cast<uint8_t>(state.bag.remaining());
            rec.turn = static_cast<uint8_t>(std::min(turn_before, 255));
            rec.score_diff = static_cast<int16_t>(
                state.scores[static_cast<size_t>(mover)] -
                state.scores[static_cast<size_t>(1 - mover)]);
            pending.emplace_back(mover, rec);
        }
    }

    if (record_out) {
        for (auto& [mover, rec] : pending) {
            const int spread =
                state.scores[static_cast<size_t>(mover)] -
                state.scores[static_cast<size_t>(1 - mover)];
            rec.final_spread = static_cast<int16_t>(std::clamp(spread, -30000, 30000));
            rec.won = (spread > 0) ? 2 : (spread == 0 ? 1 : 0);
            record_out->push_back(rec);
        }
    }

    return {state.scores[0], state.scores[1], state.turn};
}

void run_tournament(
    const MoveGenerator& movegen,
    const MoveEvaluator& bot_a,
    const MoveEvaluator& bot_b,
    int num_pairs,
    int num_threads) {
    std::atomic<int> next_pair{0};
    std::mutex stats_mu;

    int a_wins = 0;
    int b_wins = 0;
    int ties = 0;
    int64_t total_spread = 0;
    int64_t total_a_score = 0;
    int64_t total_b_score = 0;

    const auto t0 = std::chrono::steady_clock::now();

    auto worker = [&]() {
        std::vector<Move> move_buf;
        move_buf.reserve(1024);
        std::vector<float> score_buf;
        score_buf.reserve(1024);

        int loc_aw = 0, loc_bw = 0, loc_ties = 0;
        int64_t loc_spread = 0, loc_as = 0, loc_bs = 0;

        while (true) {
            const int pair_id = next_pair.fetch_add(1, std::memory_order_relaxed);
            if (pair_id >= num_pairs) break;

            const uint64_t seed = 100000ULL + static_cast<uint64_t>(pair_id);

            // Paired Duplicate Scrabble: play the exact same tile bag twice, swapping who goes first!
            const GameResult g1 = play_single_game(movegen, bot_a, bot_b, seed, move_buf, score_buf);
            const int s1 = g1.score0 - g1.score1;
            loc_as += g1.score0;
            loc_bs += g1.score1;
            loc_spread += s1;
            if (s1 > 0) ++loc_aw;
            else if (s1 < 0) ++loc_bw;
            else ++loc_ties;

            const GameResult g2 = play_single_game(movegen, bot_b, bot_a, seed, move_buf, score_buf);
            const int s2 = g2.score1 - g2.score0;
            loc_as += g2.score1;
            loc_bs += g2.score0;
            loc_spread += s2;
            if (s2 > 0) ++loc_aw;
            else if (s2 < 0) ++loc_bw;
            else ++loc_ties;
        }

        std::lock_guard<std::mutex> lock(stats_mu);
        a_wins += loc_aw;
        b_wins += loc_bw;
        ties += loc_ties;
        total_spread += loc_spread;
        total_a_score += loc_as;
        total_b_score += loc_bs;
    };

    std::vector<std::thread> threads;
    for (int i = 0; i < num_threads; ++i) threads.emplace_back(worker);
    for (auto& th : threads) th.join();

    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    const int total_games = num_pairs * 2;
    const double win_rate = (static_cast<double>(a_wins) + 0.5 * ties) / total_games;
    const double avg_spread = static_cast<double>(total_spread) / total_games;
    const double clamped_wr = std::clamp(win_rate, 0.001, 0.999);
    const double elo_diff = -400.0 * std::log10(1.0 / clamped_wr - 1.0);

    std::cout << "\n=== Paired Duplicate Tournament (" << total_games << " games, "
              << num_threads << " threads) ===\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  " << bot_a.name() << " vs " << bot_b.name() << "\n";
    std::cout << "  Record:       " << a_wins << " W - " << b_wins << " L - " << ties << " T\n";
    std::cout << "  Win rate:     " << (win_rate * 100.0) << "%  (est. Elo: "
              << (elo_diff >= 0 ? "+" : "") << elo_diff << ")\n";
    std::cout << "  Avg score:    " << (static_cast<double>(total_a_score) / total_games)
              << " vs " << (static_cast<double>(total_b_score) / total_games)
              << "  (avg spread: " << (avg_spread >= 0 ? "+" : "") << avg_spread << ")\n";
    std::cout << "  Throughput:   " << (total_games / secs) << " games/sec  (" << secs << " s total)\n";
}

void run_generate(
    const MoveGenerator& movegen,
    const MoveEvaluator& bot,
    int num_games,
    const std::filesystem::path& out_path,
    int num_threads,
    double explore_eps,
    uint64_t seed_offset) {
    if (out_path.has_parent_path()) {
        std::filesystem::create_directories(out_path.parent_path());
    }

    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Failed to open output dataset file: " + out_path.string());
    }

    g_stop_requested.store(false, std::memory_order_relaxed);
    std::signal(SIGINT, handle_stop_signal);
    std::signal(SIGTERM, handle_stop_signal);

    std::atomic<int> next_game{0};
    std::atomic<int> completed_games{0};
    std::atomic<size_t> total_records{0};
    std::mutex io_mu;

    const auto t0 = std::chrono::steady_clock::now();
    const int log_interval = (num_games >= 2000) ? 500 : std::max(1, num_games / 4);

    auto worker = [&]() {
        std::vector<Move> move_buf;
        move_buf.reserve(1024);
        std::vector<float> score_buf;
        score_buf.reserve(1024);
        std::vector<PositionRecord> local_buf;
        local_buf.reserve(4096);

        auto flush = [&](bool force_disk_flush) {
            if (local_buf.empty() && !force_disk_flush) return;
            std::lock_guard<std::mutex> lock(io_mu);
            if (!local_buf.empty()) {
                out.write(
                    reinterpret_cast<const char*>(local_buf.data()),
                    static_cast<std::streamsize>(local_buf.size() * sizeof(PositionRecord)));
                total_records.fetch_add(local_buf.size(), std::memory_order_relaxed);
                local_buf.clear();
            }
            if (force_disk_flush) out.flush();
        };

        while (!g_stop_requested.load(std::memory_order_relaxed)) {
            const int game_id = next_game.fetch_add(1, std::memory_order_relaxed);
            if (game_id >= num_games) break;

            const uint64_t seed = seed_offset + static_cast<uint64_t>(game_id);
            play_single_game(movegen, bot, bot, seed, move_buf, score_buf, &local_buf, explore_eps);

            const int done = completed_games.fetch_add(1, std::memory_order_relaxed) + 1;
            const bool report = (done % log_interval == 0);
            if (local_buf.size() >= 2048 || report) flush(report);

            if (report) {
                std::lock_guard<std::mutex> lock(io_mu);
                const auto now = std::chrono::steady_clock::now();
                const double elapsed = std::chrono::duration<double>(now - t0).count();
                const double gps = (elapsed > 0.0) ? (static_cast<double>(done) / elapsed) : 0.0;
                const double rem_hr = (gps > 0.0) ? (static_cast<double>(num_games - done) / gps / 3600.0) : 0.0;
                const double mb_now = static_cast<double>(total_records.load(std::memory_order_relaxed) * sizeof(PositionRecord)) / (1024.0 * 1024.0);
                std::cout << std::fixed << std::setprecision(2)
                          << "  [progress] " << done << "/" << num_games << " games ("
                          << (100.0 * static_cast<double>(done) / static_cast<double>(num_games)) << "%) | "
                          << gps << " g/s | " << mb_now << " MB | ETA " << rem_hr << "h" << std::endl;
            }
        }
        flush(true);
    };

    std::vector<std::thread> threads;
    for (int i = 0; i < num_threads; ++i) threads.emplace_back(worker);
    for (auto& th : threads) th.join();
    out.flush();

    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    const int done_final = completed_games.load();
    const size_t n_rec = total_records.load();
    const double mb = static_cast<double>(n_rec * sizeof(PositionRecord)) / (1024.0 * 1024.0);

    std::cout << "\n=== Self-Play Dataset Generation "
              << (g_stop_requested.load() ? "Stopped Cleanly (" : "Complete (") << bot.name() << ") ===\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Games:        " << done_final << " (" << (done_final / std::max(1e-6, secs)) << " games/sec)\n";
    std::cout << "  Positions:    " << n_rec << " (" << sizeof(PositionRecord) << " bytes/rec)\n";
    std::cout << "  Output file:  " << out_path << " (" << mb << " MB)\n";
    std::cout << "  Elapsed:      " << secs << " s (" << num_threads << " threads)\n";
}

void print_usage() {
    std::cout << "Usage:\n"
              << "  scrabble_sim --dict <enable1.txt> --tournament <pairs>\n"
              << "               [--p0 greedy|leave|onnx:<m.onnx>|search:<m.onnx>[:M:K]]\n"
              << "               [--p1 greedy|leave|onnx:<m.onnx>|search:<m.onnx>[:M:K]]\n"
              << "               [--threads <N>] [--ort-threads <N>] [--spread-weight <W>]\n"
              << "               [--top-m <M>] [--samples <K>] [--search-threads <T>] [--opp-leave-weight <W>]\n"
              << "  scrabble_sim --dict <enable1.txt> --generate <games> --out <file.bin>\n"
              << "               [--p0 greedy|leave|onnx:<m.onnx>] [--threads <N>] [--eps 0.08]\n";
}

}  // namespace

int main(int argc, char** argv) {
    using namespace scrabble;

    std::filesystem::path dict_path = "data/enable1.txt";
    std::filesystem::path out_path = "data/selfplay_v1.bin";
    std::string p0_spec = "leave";
    std::string p1_spec = "greedy";
    int tournament_pairs = 0;
    int generate_games = 0;
    int num_threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    int ort_threads = 1;
    float spread_weight = 0.0f;
    int top_m = 12;
    int samples = 16;
    int plies = 2;
    int search_threads = 1;
    float opp_reply_weight = 0.65f;
    float opp_leave_weight = 0.0f;
    double explore_eps = 0.08;
    uint64_t seed_offset = 500000ULL;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--dict" && i + 1 < argc) dict_path = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--p0" && i + 1 < argc) p0_spec = argv[++i];
        else if (arg == "--p1" && i + 1 < argc) p1_spec = argv[++i];
        else if (arg == "--tournament" && i + 1 < argc) tournament_pairs = std::stoi(argv[++i]);
        else if (arg == "--generate" && i + 1 < argc) generate_games = std::stoi(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) num_threads = std::max(1, std::stoi(argv[++i]));
        else if (arg == "--ort-threads" && i + 1 < argc) ort_threads = std::max(1, std::stoi(argv[++i]));
        else if (arg == "--spread-weight" && i + 1 < argc) spread_weight = std::stof(argv[++i]);
        else if (arg == "--top-m" && i + 1 < argc) top_m = std::max(1, std::stoi(argv[++i]));
        else if (arg == "--samples" && i + 1 < argc) samples = std::max(1, std::stoi(argv[++i]));
        else if (arg == "--plies" && i + 1 < argc) plies = std::max(2, std::stoi(argv[++i]));
        else if (arg == "--search-threads" && i + 1 < argc) search_threads = std::max(1, std::stoi(argv[++i]));
        else if (arg == "--opp-reply-weight" && i + 1 < argc) opp_reply_weight = std::stof(argv[++i]);
        else if (arg == "--opp-leave-weight" && i + 1 < argc) opp_leave_weight = std::stof(argv[++i]);
        else if (arg == "--eps" && i + 1 < argc) explore_eps = std::stod(argv[++i]);
        else if (arg == "--seed-offset" && i + 1 < argc) seed_offset = std::stoull(argv[++i]);
        else {
            print_usage();
            return 1;
        }
    }

    if (tournament_pairs <= 0 && generate_games <= 0) {
        print_usage();
        return 1;
    }

    const auto t0 = std::chrono::steady_clock::now();
    Gaddag gaddag;
    const size_t n_words = gaddag.load_file(dict_path);
    const auto t1 = std::chrono::steady_clock::now();
    std::cout << "Loaded " << n_words << " words (" << gaddag.num_nodes() << " GADDAG nodes) in "
              << std::chrono::duration<double, std::milli>(t1 - t0).count() << " ms\n";

    MoveGenerator movegen(gaddag);

    if (tournament_pairs > 0) {
        auto bot_a = make_evaluator(
            p0_spec, movegen, ort_threads, spread_weight, top_m, samples, plies, search_threads,
            opp_reply_weight, opp_leave_weight);
        auto bot_b = make_evaluator(
            p1_spec, movegen, ort_threads, spread_weight, top_m, samples, plies, search_threads,
            opp_reply_weight, opp_leave_weight);
        run_tournament(movegen, *bot_a.evaluator, *bot_b.evaluator, tournament_pairs, num_threads);
    }
    if (generate_games > 0) {
        auto bot = make_evaluator(
            p0_spec, movegen, ort_threads, spread_weight, top_m, samples, plies, search_threads,
            opp_reply_weight, opp_leave_weight);
        run_generate(movegen, *bot.evaluator, generate_games, out_path, num_threads, explore_eps, seed_offset);
    }
    return 0;
}
