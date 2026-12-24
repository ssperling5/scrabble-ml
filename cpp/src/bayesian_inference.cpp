#include "scrabble/bayesian_inference.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <random>
#include <thread>

#include "scrabble/evaluator.hpp"

namespace scrabble {

namespace {

[[nodiscard]] Rack remove_move_tiles(const Board& board, const Rack& rack, const Move& move) noexcept {
    Rack leave = rack;
    if (move.is_pass || move.is_exchange || move.word_len == 0) return leave;
    const int dr = (move.dir == Direction::Down) ? 1 : 0;
    const int dc = (move.dir == Direction::Across) ? 1 : 0;
    for (uint8_t i = 0; i < move.word_len; ++i) {
        const int r = static_cast<int>(move.row) + static_cast<int>(i) * dr;
        const int c = static_cast<int>(move.col) + static_cast<int>(i) * dc;
        if (is_empty(board.at(r, c))) {
            const Tile placed = move.tiles[i];
            leave.remove(is_blank_tile(placed) ? kBlankIndex : tile_letter_idx(placed));
        }
    }
    return leave;
}

// Extract the exact rack tile indices (0..26) placed onto empty squares by `move` on `board_before`.
[[nodiscard]] std::vector<uint8_t> extract_placed_rack_tiles(const Board& board_before, const Move& move) {
    std::vector<uint8_t> placed;
    if (move.is_pass || move.is_exchange || move.word_len == 0) return placed;
    placed.reserve(7);
    const int dr = (move.dir == Direction::Down) ? 1 : 0;
    const int dc = (move.dir == Direction::Across) ? 1 : 0;
    for (uint8_t i = 0; i < move.word_len; ++i) {
        const int r = static_cast<int>(move.row) + static_cast<int>(i) * dr;
        const int c = static_cast<int>(move.col) + static_cast<int>(i) * dc;
        if (is_empty(board_before.at(r, c))) {
            const Tile t = move.tiles[i];
            placed.push_back(is_blank_tile(t) ? kBlankIndex : tile_letter_idx(t));
        }
    }
    return placed;
}

// Fast heuristic evaluation of a candidate move from opponent's perspective on `board_before`.
[[nodiscard]] float score_opp_option(
    const Move& m,
    const Rack& leave,
    int bag_before,
    int score_diff_before) noexcept {
    if (bag_before == 0) {
        if (!m.is_pass && !m.is_exchange && leave.empty()) {
            return static_cast<float>(m.score) + 20.0f;
        }
        return static_cast<float>(m.score) - 0.5f * static_cast<float>(rack_point_sum(leave));
    }
    float lv = LeaveMLPEvaluator::rack_leave_value(leave);
    if (score_diff_before <= -25 && bag_before <= 5 && leave.total >= 4 && leave.total <= 6) {
        lv *= 1.4f;
    }
    return static_cast<float>(m.score) + lv;
}

}  // namespace

BayesianBeliefSummary BayesianRackSampler::sample_worlds(
    const GameState& state,
    int num_worlds,
    uint64_t rng_seed) const {
    BayesianBeliefSummary out;
    const int mover = state.current_player;
    const int opp = 1 - mover;
    const int k_out = std::max(1, num_worlds);

    const auto unseen = state.unseen_counts(mover);
    const int bag_now = state.bag.remaining();
    const int opp_rack_len = static_cast<int>(state.racks[static_cast<size_t>(opp)].total);

    std::vector<uint8_t> tile_pool;
    tile_pool.reserve(100);
    for (int idx = 0; idx <= kBlankIndex; ++idx) {
        for (uint8_t c = 0; c < unseen[static_cast<size_t>(idx)]; ++c) {
            tile_pool.push_back(static_cast<uint8_t>(idx));
        }
    }
    const int unseen_total = static_cast<int>(tile_pool.size());
    const int draw_opp_n = std::min(opp_rack_len, unseen_total);
    const int sim_bag_len = std::min(86, std::max(0, unseen_total - draw_opp_n));

    out.prior_opp_prob = (unseen_total > 0) ? (static_cast<float>(draw_opp_n) / static_cast<float>(unseen_total)) : 0.0f;
    for (int idx = 0; idx <= kBlankIndex; ++idx) {
        out.tile_on_opp_prob[static_cast<size_t>(idx)] =
            (unseen[static_cast<size_t>(idx)] > 0) ? out.prior_opp_prob : 0.0f;
    }

    // Exact empty-bag case: opponent's rack is 100% deterministic!
    if (bag_now == 0 || draw_opp_n >= unseen_total) {
        SampledWorld w;
        for (uint8_t t : tile_pool) w.opp_rack.add(t);
        w.bag_len = 0;
        out.worlds.assign(1, w);
        out.effective_sample_size = 1.0f;
        for (int idx = 0; idx <= kBlankIndex; ++idx) {
            out.tile_on_opp_prob[static_cast<size_t>(idx)] =
                (unseen[static_cast<size_t>(idx)] > 0) ? 1.0f : 0.0f;
        }
        return out;
    }

    const ObservableMoveRecord& obs = state.last_move_by[static_cast<size_t>(opp)];
    const int kept_len = draw_opp_n - std::max(0, obs.tiles_drawn);
    const bool can_infer =
        obs.valid &&
        !obs.move.is_exchange &&
        kept_len >= config_.min_kept_tiles &&
        kept_len <= draw_opp_n;

    // Fallback: uniform random sampling (identical to classic CRN determinization)
    if (!can_infer) {
        out.worlds.resize(static_cast<size_t>(k_out));
        out.effective_sample_size = static_cast<float>(k_out);
        std::mt19937_64 rng(rng_seed);
        std::vector<uint8_t> scratch = tile_pool;
        for (int k = 0; k < k_out; ++k) {
            std::shuffle(scratch.begin(), scratch.end(), rng);
            SampledWorld& w = out.worlds[static_cast<size_t>(k)];
            for (int i = 0; i < draw_opp_n; ++i) w.opp_rack.add(scratch[static_cast<size_t>(i)]);
            w.bag_len = sim_bag_len;
            for (int i = 0; i < sim_bag_len; ++i) {
                w.bag[static_cast<size_t>(i)] = scratch[static_cast<size_t>(draw_opp_n + i)];
            }
        }
        return out;
    }

    // --- Bayesian Sampling-Importance-Resampling (SIR) ---
    const int pool_n = std::clamp(k_out * std::max(2, config_.pool_multiplier), 32, std::max(k_out, config_.max_pool));
    const std::vector<uint8_t> played_tiles = extract_placed_rack_tiles(obs.board_before, obs.move);

    // Sanity guard: reconstructed prior rack must not exceed 7 tiles
    if (kept_len + static_cast<int>(played_tiles.size()) > kRackCapacity) {
        out.worlds.resize(static_cast<size_t>(k_out));
        out.effective_sample_size = static_cast<float>(k_out);
        std::mt19937_64 rng(rng_seed);
        std::vector<uint8_t> scratch = tile_pool;
        for (int k = 0; k < k_out; ++k) {
            std::shuffle(scratch.begin(), scratch.end(), rng);
            SampledWorld& w = out.worlds[static_cast<size_t>(k)];
            for (int i = 0; i < draw_opp_n; ++i) w.opp_rack.add(scratch[static_cast<size_t>(i)]);
            w.bag_len = sim_bag_len;
            for (int i = 0; i < sim_bag_len; ++i) {
                w.bag[static_cast<size_t>(i)] = scratch[static_cast<size_t>(draw_opp_n + i)];
            }
        }
        return out;
    }

    // Generate `pool_n` candidate partitions: [0..kept_len-1] = L_kept, [kept_len..draw_opp_n-1] = drawn_d, rest = sim_bag
    struct Particle {
        SampledWorld world{};
        Rack kept_leave{};
        float weight{1.0f};
    };
    std::vector<Particle> particles(static_cast<size_t>(pool_n));
    {
        std::mt19937_64 rng(rng_seed);
        std::vector<uint8_t> scratch = tile_pool;
        for (int p = 0; p < pool_n; ++p) {
            std::shuffle(scratch.begin(), scratch.end(), rng);
            Particle& pt = particles[static_cast<size_t>(p)];
            for (int i = 0; i < kept_len; ++i) {
                pt.kept_leave.add(scratch[static_cast<size_t>(i)]);
                pt.world.opp_rack.add(scratch[static_cast<size_t>(i)]);
            }
            for (int i = kept_len; i < draw_opp_n; ++i) {
                pt.world.opp_rack.add(scratch[static_cast<size_t>(i)]);
            }
            pt.world.bag_len = sim_bag_len;
            for (int i = 0; i < sim_bag_len; ++i) {
                pt.world.bag[static_cast<size_t>(i)] = scratch[static_cast<size_t>(draw_opp_n + i)];
            }
        }
    }

    // Precompute PreparedBoard(board_before) ONCE for all `pool_n` particles!
    const PreparedBoard prev_prep = movegen_.prepare_board(obs.board_before);
    const float inv_temp = 1.0f / std::max(1.0f, config_.temperature);
    const float min_w = std::clamp(config_.min_weight, 1e-4f, 1.0f);

    auto score_particle = [&](int p, std::vector<Move>& move_buf) {
        Particle& pt = particles[static_cast<size_t>(p)];
        Rack r_prev = pt.kept_leave;
        for (uint8_t t : played_tiles) r_prev.add(t);

        const float played_val = score_opp_option(obs.move, pt.kept_leave, obs.bag_before, obs.score_diff_before);

        movegen_.generate_moves_prepared(prev_prep, r_prev, move_buf);
        float best_val = played_val;
        for (const Move& m : move_buf) {
            const Rack lv = remove_move_tiles(obs.board_before, r_prev, m);
            const float val = score_opp_option(m, lv, obs.bag_before, obs.score_diff_before);
            if (val > best_val) best_val = val;
        }

        const float regret = std::max(0.0f, best_val - played_val);
        pt.weight = std::max(min_w, std::exp(-regret * inv_temp));
    };

    const int n_threads = std::min<int>(std::max(1, config_.threads), pool_n);
    if (n_threads <= 1) {
        thread_local std::vector<Move> local_buf;
        if (local_buf.capacity() < 1024) local_buf.reserve(1024);
        for (int p = 0; p < pool_n; ++p) score_particle(p, local_buf);
    } else {
        std::atomic<int> next_p{0};
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(n_threads));
        for (int t = 0; t < n_threads; ++t) {
            workers.emplace_back([&]() {
                std::vector<Move> local_buf;
                local_buf.reserve(1024);
                while (true) {
                    const int p = next_p.fetch_add(1, std::memory_order_relaxed);
                    if (p >= pool_n) break;
                    score_particle(p, local_buf);
                }
            });
        }
        for (auto& w : workers) w.join();
    }

    // Normalize importance weights & compute ESS + per-tile posterior marginals
    double weight_sum = 0.0;
    for (const auto& pt : particles) weight_sum += static_cast<double>(pt.weight);
    const double inv_sum = (weight_sum > 0.0) ? (1.0 / weight_sum) : (1.0 / static_cast<double>(pool_n));

    double sum_w2 = 0.0;
    std::array<double, kAlphabetSize + 1> exp_opp_count{};
    std::vector<double> cdf(static_cast<size_t>(pool_n), 0.0);
    double acc = 0.0;

    for (int p = 0; p < pool_n; ++p) {
        const double wn = static_cast<double>(particles[static_cast<size_t>(p)].weight) * inv_sum;
        sum_w2 += wn * wn;
        acc += wn;
        cdf[static_cast<size_t>(p)] = acc;

        const Rack& orack = particles[static_cast<size_t>(p)].world.opp_rack;
        for (int idx = 0; idx <= kBlankIndex; ++idx) {
            if (orack.counts[static_cast<size_t>(idx)] > 0) {
                exp_opp_count[static_cast<size_t>(idx)] +=
                    wn * static_cast<double>(orack.counts[static_cast<size_t>(idx)]);
            }
        }
    }
    cdf.back() = 1.0;

    out.active = true;
    out.pool_size = pool_n;
    out.kept_tiles = kept_len;
    out.effective_sample_size = (sum_w2 > 0.0) ? static_cast<float>(1.0 / sum_w2) : static_cast<float>(pool_n);
    for (int idx = 0; idx <= kBlankIndex; ++idx) {
        if (unseen[static_cast<size_t>(idx)] > 0) {
            out.tile_on_opp_prob[static_cast<size_t>(idx)] = static_cast<float>(
                std::clamp(exp_opp_count[static_cast<size_t>(idx)] / static_cast<double>(unseen[static_cast<size_t>(idx)]),
                           0.0, 1.0));
        } else {
            out.tile_on_opp_prob[static_cast<size_t>(idx)] = 0.0f;
        }
    }

    // Systematic Resampling (low-variance draw of K posterior worlds)
    out.worlds.resize(static_cast<size_t>(k_out));
    std::mt19937_64 resample_rng(rng_seed ^ 0x517CC1B727220A95ULL);
    std::uniform_real_distribution<double> u_dist(0.0, 1.0 / static_cast<double>(k_out));
    const double u0 = u_dist(resample_rng);
    int idx_p = 0;
    for (int k = 0; k < k_out; ++k) {
        const double target = u0 + static_cast<double>(k) / static_cast<double>(k_out);
        while (idx_p + 1 < pool_n && cdf[static_cast<size_t>(idx_p)] < target) {
            ++idx_p;
        }
        out.worlds[static_cast<size_t>(k)] = particles[static_cast<size_t>(idx_p)].world;
    }

    return out;
}

}  // namespace scrabble
