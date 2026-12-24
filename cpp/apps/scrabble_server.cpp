#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "scrabble/bayesian_inference.hpp"
#include "scrabble/evaluator.hpp"
#include "scrabble/features.hpp"
#include "scrabble/gaddag.hpp"
#include "scrabble/game.hpp"
#include "scrabble/gcg.hpp"
#include "scrabble/movegen.hpp"
#include "scrabble/onnx_evaluator.hpp"
#include "scrabble/search_evaluator.hpp"

namespace {

using namespace scrabble;

std::atomic<bool> g_running{true};

void handle_signal(int) {
    g_running.store(false, std::memory_order_relaxed);
}

[[nodiscard]] float fast_sigmoid(float x) noexcept {
    if (x >= 20.0f) return 1.0f;
    if (x <= -20.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

[[nodiscard]] uint64_t read_rss_bytes() {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            uint64_t kb = 0;
            iss >> kb;
            return kb * 1024ULL;
        }
    }
    return 0;
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

// Lightweight JSON field extractors for simple flat API payloads (zero external deps).
std::optional<std::string> json_get_string(std::string_view body, std::string_view key) {
    const std::string pat = "\"" + std::string(key) + "\"";
    const size_t pos = body.find(pat);
    if (pos == std::string_view::npos) return std::nullopt;
    size_t colon = body.find(':', pos + pat.size());
    if (colon == std::string_view::npos) return std::nullopt;
    size_t q1 = body.find('"', colon + 1);
    if (q1 == std::string_view::npos) return std::nullopt;
    size_t q2 = body.find('"', q1 + 1);
    if (q2 == std::string_view::npos) return std::nullopt;
    return std::string(body.substr(q1 + 1, q2 - q1 - 1));
}

std::optional<int64_t> json_get_int(std::string_view body, std::string_view key) {
    const std::string pat = "\"" + std::string(key) + "\"";
    const size_t pos = body.find(pat);
    if (pos == std::string_view::npos) return std::nullopt;
    size_t colon = body.find(':', pos + pat.size());
    if (colon == std::string_view::npos) return std::nullopt;
    size_t p = colon + 1;
    while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) ++p;
    if (p >= body.size()) return std::nullopt;
    size_t end = p;
    if (body[end] == '-') ++end;
    while (end < body.size() && std::isdigit(static_cast<unsigned char>(body[end]))) ++end;
    if (end == p || (end == p + 1 && body[p] == '-')) return std::nullopt;
    return std::stoll(std::string(body.substr(p, end - p)));
}

std::optional<bool> json_get_bool(std::string_view body, std::string_view key) {
    const std::string pat = "\"" + std::string(key) + "\"";
    const size_t pos = body.find(pat);
    if (pos == std::string_view::npos) return std::nullopt;
    size_t colon = body.find(':', pos + pat.size());
    if (colon == std::string_view::npos) return std::nullopt;
    size_t p = colon + 1;
    while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) ++p;
    if (body.substr(p, 4) == "true") return true;
    if (body.substr(p, 5) == "false") return false;
    return std::nullopt;
}

std::vector<uint8_t> parse_tile_indices(std::string_view s) {
    std::vector<uint8_t> out;
    out.reserve(s.size());
    for (char raw : s) {
        if (std::isspace(static_cast<unsigned char>(raw)) || raw == ',') continue;
        if (raw == '?' || raw == '_') {
            out.push_back(kBlankIndex);
        } else if (std::isalpha(static_cast<unsigned char>(raw))) {
            const char up = static_cast<char>(std::toupper(static_cast<unsigned char>(raw)));
            out.push_back(static_cast<uint8_t>(up - 'A'));
        } else {
            throw std::invalid_argument(std::string("Invalid tile character in force_draw: '") + raw + "'");
        }
    }
    return out;
}

bool validate_force_draw(
    const TileBag& bag,
    const std::vector<uint8_t>& desired,
    std::string& error_out) {
    const auto avail = bag.remaining_counts();
    std::array<uint8_t, kAlphabetSize + 1> needed{};
    for (uint8_t idx : desired) {
        if (idx > kBlankIndex) {
            error_out = "Invalid tile index in force_draw.";
            return false;
        }
        ++needed[idx];
        if (needed[idx] > avail[idx]) {
            const char ch = (idx == kBlankIndex) ? '?' : static_cast<char>('A' + idx);
            error_out = std::string("Cannot force draw '") + ch + "': requested " +
                        std::to_string(needed[idx]) + ", only " + std::to_string(avail[idx]) +
                        " left in the bag.";
            return false;
        }
    }
    return true;
}

struct Snapshot {
    GameState state;
    std::string last_move_cells_json{"[]"};
};

// Bounded concurrency limiter for CPU-intensive 2/3-ply search requests.
class SearchLimiter {
public:
    explicit SearchLimiter(int max_concurrent)
        : max_concurrent_(std::max(1, max_concurrent)) {}

    class Guard {
    public:
        Guard() = default;
        explicit Guard(SearchLimiter* lim) : lim_(lim) {}
        ~Guard() { release(); }
        Guard(const Guard&) = delete;
        Guard& operator=(const Guard&) = delete;
        Guard(Guard&& o) noexcept : lim_(o.lim_) { o.lim_ = nullptr; }
        Guard& operator=(Guard&& o) noexcept {
            if (this != &o) {
                release();
                lim_ = o.lim_;
                o.lim_ = nullptr;
            }
            return *this;
        }
        [[nodiscard]] bool acquired() const noexcept { return lim_ != nullptr; }
        void release() {
            if (lim_) {
                lim_->release_one();
                lim_ = nullptr;
            }
        }

    private:
        SearchLimiter* lim_{nullptr};
    };

    Guard try_acquire(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lk(mu_);
        const bool ok = cv_.wait_for(lk, timeout, [&] {
            return active_ < max_concurrent_ || !g_running.load(std::memory_order_relaxed);
        });
        if (!ok || !g_running.load(std::memory_order_relaxed)) {
            rejected_total_.fetch_add(1, std::memory_order_relaxed);
            return Guard{};
        }
        ++active_;
        active_gauge_.store(active_, std::memory_order_relaxed);
        return Guard{this};
    }

    [[nodiscard]] int active() const noexcept {
        return active_gauge_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] uint64_t rejected_total() const noexcept {
        return rejected_total_.load(std::memory_order_relaxed);
    }

private:
    void release_one() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (active_ > 0) --active_;
            active_gauge_.store(active_, std::memory_order_relaxed);
        }
        cv_.notify_one();
    }

    int max_concurrent_{2};
    std::mutex mu_;
    std::condition_variable cv_;
    int active_{0};
    std::atomic<int> active_gauge_{0};
    std::atomic<uint64_t> rejected_total_{0};
};

// Extract a safe [A-Za-z0-9_-]{1,64} session key from X-Session-Id header or ?sid= query param.
std::string sanitize_session_id(std::string_view raw) {
    std::string out;
    out.reserve(std::min<size_t>(raw.size(), 64));
    for (char ch : raw) {
        if (std::isalnum(static_cast<unsigned char>(ch)) || ch == '-' || ch == '_') {
            out.push_back(ch);
            if (out.size() >= 64) break;
        }
    }
    return out.empty() ? std::string("default") : out;
}

std::string extract_session_id(std::string_view headers, std::string_view query_string) {
    // 1. Prefer X-Session-Id header (case-insensitive)
    size_t pos = 0;
    while (pos < headers.size()) {
        const size_t eol = headers.find("\r\n", pos);
        const std::string_view line =
            (eol == std::string_view::npos) ? headers.substr(pos) : headers.substr(pos, eol - pos);
        const size_t colon = line.find(':');
        if (colon != std::string_view::npos) {
            std::string key(line.substr(0, colon));
            for (char& ch : key) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (key == "x-session-id") {
                std::string_view val = line.substr(colon + 1);
                while (!val.empty() && std::isspace(static_cast<unsigned char>(val.front()))) val.remove_prefix(1);
                while (!val.empty() && std::isspace(static_cast<unsigned char>(val.back()))) val.remove_suffix(1);
                if (!val.empty()) return sanitize_session_id(val);
            }
        }
        if (eol == std::string_view::npos) break;
        pos = eol + 2;
    }

    // 2. Fallback to ?sid=... query parameter
    if (!query_string.empty()) {
        size_t q = 0;
        while (q < query_string.size()) {
            const size_t amp = query_string.find('&', q);
            const std::string_view part =
                (amp == std::string_view::npos) ? query_string.substr(q) : query_string.substr(q, amp - q);
            if (part.rfind("sid=", 0) == 0 && part.size() > 4) {
                return sanitize_session_id(part.substr(4));
            }
            if (amp == std::string_view::npos) break;
            q = amp + 1;
        }
    }
    return "default";
}

struct MoveHistoryEntry {
    int turn{0};
    int player{0};
    std::string actor;
    std::string word;
    int row{0};
    int col{0};
    char dir{'A'};
    int score{0};
    float p_win_p0{0.5f};
    double movegen_us{0.0};
    double eval_us{0.0};
    size_t legal_count{0};
};

struct RankedCandidate {
    Move move{};
    std::string leave_str;
    float p_win_1ply{0.5f};
    float p_win_final{0.5f};
    float avg_opp_score{0.0f};
    float avg_spread{0.0f};
    int rank{0};
    bool is_played{false};
    bool is_pinned{false};
    float opp_bingo_prob{0.0f};
    float opp_high_score_prob{0.0f};
    int threat_worlds{0};
    std::vector<ThreatLane> opp_threats;
};

[[nodiscard]] inline bool same_move_srv(const Move& a, const Move& b) noexcept {
    if (a.is_pass && b.is_pass) return true;
    if (a.is_exchange != b.is_exchange || a.is_pass != b.is_pass) return false;
    if (a.is_exchange) {
        return a.word_len == b.word_len && a.exchange_tiles_string() == b.exchange_tiles_string();
    }
    return a.row == b.row && a.col == b.col && a.dir == b.dir &&
           a.word_len == b.word_len && a.tiles == b.tiles;
}

std::string serialize_move_cells(const Board& board, const Move& m) {
    std::ostringstream oss;
    oss << "[";
    if (!m.is_pass && !m.is_exchange && m.word_len > 0) {
        const int dr = (m.dir == Direction::Down) ? 1 : 0;
        const int dc = (m.dir == Direction::Across) ? 1 : 0;
        for (uint8_t i = 0; i < m.word_len; ++i) {
            if (i > 0) oss << ",";
            const int r = static_cast<int>(m.row) + static_cast<int>(i) * dr;
            const int c = static_cast<int>(m.col) + static_cast<int>(i) * dc;
            const bool is_new = is_empty(board.at(r, c));
            const char ch = tile_to_char(m.tiles[i]);
            oss << "[" << r << "," << c << ",\"" << ch << "\"," << (is_new ? "true" : "false") << "]";
        }
    }
    oss << "]";
    return oss.str();
}

std::string serialize_threat_lane(const Board& board_ref, const ThreatLane& tl) {
    std::ostringstream oss;
    oss << std::fixed;
    oss << "{"
        << "\"dir\":\"" << (tl.dir == Direction::Down ? "D" : "A") << "\","
        << "\"line\":" << tl.line << ","
        << "\"hit_prob\":" << std::setprecision(4) << tl.hit_prob << ","
        << "\"avg_score\":" << std::setprecision(1) << tl.avg_score << ","
        << "\"max_score\":" << tl.max_score << ","
        << "\"hits_tw\":" << (tl.hits_tw ? "true" : "false") << ","
        << "\"has_bingo\":" << (tl.has_bingo ? "true" : "false") << ","
        << "\"examples\":[";
    for (size_t i = 0; i < tl.examples.size(); ++i) {
        const auto& ex = tl.examples[i];
        if (i > 0) oss << ",";
        oss << "{"
            << "\"word\":\"" << json_escape(ex.move.word_string()) << "\","
            << "\"row\":" << static_cast<int>(ex.move.row) << ","
            << "\"col\":" << static_cast<int>(ex.move.col) << ","
            << "\"dir\":\"" << (ex.move.dir == Direction::Down ? "D" : "A") << "\","
            << "\"score\":" << static_cast<int>(ex.move.score) << ","
            << "\"hit_prob\":" << std::setprecision(4) << ex.hit_prob << ","
            << "\"is_bingo\":" << (ex.is_bingo ? "true" : "false") << ","
            << "\"cells\":" << serialize_move_cells(board_ref, ex.move)
            << "}";
    }
    oss << "]}";
    return oss.str();
}

std::string serialize_candidate(const Board& board, const RankedCandidate& rc) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{"
        << "\"word\":\"" << json_escape(rc.move.word_string()) << "\","
        << "\"row\":" << static_cast<int>(rc.move.row) << ","
        << "\"col\":" << static_cast<int>(rc.move.col) << ","
        << "\"dir\":\"" << (rc.move.dir == Direction::Down ? "D" : "A") << "\","
        << "\"score\":" << static_cast<int>(rc.move.score) << ","
        << "\"tiles_placed\":" << static_cast<int>(rc.move.tiles_placed) << ","
        << "\"is_pass\":" << (rc.move.is_pass ? "true" : "false") << ","
        << "\"is_exchange\":" << (rc.move.is_exchange ? "true" : "false") << ","
        << "\"exchange_tiles\":\"" << json_escape(rc.move.exchange_tiles_string()) << "\","
        << "\"leave\":\"" << json_escape(rc.leave_str) << "\","
        << "\"p_win_1ply\":" << rc.p_win_1ply << ","
        << "\"p_win_2ply\":" << rc.p_win_final << ","
        << "\"avg_opp_score\":" << std::setprecision(2) << rc.avg_opp_score << ","
        << "\"avg_spread\":" << std::setprecision(1) << rc.avg_spread << ","
        << "\"rank\":" << rc.rank << ","
        << "\"is_played\":" << (rc.is_played ? "true" : "false") << ","
        << "\"is_pinned\":" << (rc.is_pinned ? "true" : "false") << ","
        << "\"opp_bingo_prob\":" << std::setprecision(4) << rc.opp_bingo_prob << ","
        << "\"opp_high_score_prob\":" << rc.opp_high_score_prob << ","
        << "\"threat_worlds\":" << rc.threat_worlds << ","
        << "\"cells\":" << serialize_move_cells(board, rc.move) << ","
        << "\"opp_threats\":[";
    if (!rc.opp_threats.empty()) {
        Board board_after = board;
        if (!rc.move.is_pass && !rc.move.is_exchange && rc.move.word_len > 0) {
            board_after.apply_move(rc.move);
        }
        for (size_t i = 0; i < rc.opp_threats.size(); ++i) {
            if (i > 0) oss << ",";
            oss << serialize_threat_lane(board_after, rc.opp_threats[i]);
        }
    }
    oss << "]}";
    return oss.str();
}

struct GameSession {
    mutable std::mutex mu;
    std::chrono::steady_clock::time_point last_access{std::chrono::steady_clock::now()};
    uint64_t seed{42};
    GameState state{42};
    std::optional<Move> last_move;
    std::string last_move_cells_json{"[]"};
    std::array<std::string, 2> player_nicks{"P0", "P1"};
    std::array<std::string, 2> player_names{"Player 1", "Player 2"};
    std::vector<GcgTurnRecord> gcg_turns;
    std::vector<MoveHistoryEntry> history;
    std::vector<Snapshot> snapshots;
    size_t cursor{0};

    // Immutable backup of imported .gcg mainline (enables lossless branching & reset to fork!)
    bool has_mainline{false};
    bool in_variation{false};
    size_t fork_ply{0};
    std::vector<GcgTurnRecord> mainline_gcg_turns;
    std::vector<MoveHistoryEntry> mainline_history;
    std::vector<Snapshot> mainline_snapshots;

    void reset_game(uint64_t new_seed) {
        seed = new_seed;
        state = GameState(new_seed);
        player_nicks = {"P0", "P1"};
        player_names = {"Player 1", "Player 2"};
        last_move = std::nullopt;
        last_move_cells_json = "[]";
        history.clear();
        gcg_turns.clear();
        snapshots.clear();
        snapshots.push_back({state, "[]"});
        cursor = 0;
        has_mainline = false;
        in_variation = false;
        fork_ply = 0;
        mainline_snapshots.clear();
        mainline_history.clear();
        mainline_gcg_turns.clear();
    }

    void reshuffle_bag() {
        std::random_device rd;
        const uint64_t fresh_seed =
            (static_cast<uint64_t>(rd()) << 16) ^
            static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        state.bag = TileBag::from_counts(state.bag.remaining_counts(), fresh_seed);
    }

    // If user rewound to an earlier ply and now plays a new move, branch from `cursor`.
    // When an imported GCG mainline exists, the immutable `mainline_*` stays untouched so
    // the user can always return cleanly to the exact fork point or full original game!
    void truncate_future_if_branched(bool reshuffle) {
        const bool is_rewound = (cursor + 1 < snapshots.size());
        if (is_rewound) {
            if (has_mainline && !in_variation) {
                in_variation = true;
                fork_ply = cursor;
            } else if (has_mainline && in_variation && cursor < fork_ply) {
                fork_ply = cursor;
            }
            snapshots.resize(cursor + 1);
            history.resize(cursor);
            gcg_turns.resize(cursor);
            if (reshuffle) reshuffle_bag();
        } else if (has_mainline && !in_variation) {
            in_variation = true;
            fork_ply = cursor;
            if (reshuffle) reshuffle_bag();
        }
    }
};

class ScrabbleServer {
public:
    ScrabbleServer(
        const std::filesystem::path& dict_path,
        const std::filesystem::path& model_path,
        const std::filesystem::path& web_path,
        int search_threads,
        size_t max_sessions = 64,
        int max_concurrent_searches = 2)
        : web_path_(web_path),
          model_name_(model_path.filename().string()),
          search_threads_(search_threads),
          max_sessions_(std::max<size_t>(1, max_sessions)),
          search_limiter_(max_concurrent_searches) {
        const auto t0 = std::chrono::steady_clock::now();
        word_count_ = gaddag_.load_file(dict_path);
        const auto t1 = std::chrono::steady_clock::now();
        std::cout << "Loaded " << word_count_ << " words (" << gaddag_.num_nodes()
                  << " GADDAG nodes) in "
                  << std::chrono::duration<double, std::milli>(t1 - t0).count() << " ms\n";

        movegen_ = std::make_unique<MoveGenerator>(gaddag_);

        OnnxEvaluatorConfig ocfg;
        ocfg.name = "ValueMLP(" + model_path.stem().string() + ")";
        // Keep ORT intra-op single-threaded: SearchEvaluator already parallelizes across (ci, k),
        // avoiding search_threads x intra_op_threads oversubscription on shared cloud vCPUs.
        ocfg.intra_op_threads = 1;
        onnx_eval_ = std::make_unique<OnnxValueEvaluator>(model_path, std::move(ocfg));

        // Pre-initialize the default session for single-client/CLI callers
        (void)get_or_create_session("default");
    }

    std::string handle_http_request(const std::string& raw_req) {
        requests_total_.fetch_add(1, std::memory_order_relaxed);

        // Parse request line
        const size_t line_end = raw_req.find("\r\n");
        if (line_end == std::string::npos) {
            return make_response(400, "application/json", "{\"error\":\"Malformed HTTP request\"}");
        }
        std::istringstream rl(raw_req.substr(0, line_end));
        std::string method, raw_path;
        rl >> method >> raw_path;

        // Split path and query string
        std::string path = raw_path;
        std::string query_string;
        const size_t qpos = raw_path.find('?');
        if (qpos != std::string::npos) {
            path = raw_path.substr(0, qpos);
            query_string = raw_path.substr(qpos + 1);
        }

        const size_t body_pos = raw_req.find("\r\n\r\n");
        const std::string_view headers_view =
            (body_pos != std::string::npos)
                ? std::string_view(raw_req).substr(line_end + 2, body_pos - (line_end + 2))
                : std::string_view(raw_req).substr(line_end + 2);
        const std::string body = (body_pos != std::string::npos) ? raw_req.substr(body_pos + 4) : "";

        if (method == "OPTIONS") {
            return make_response(204, "text/plain", "");
        }

        if (method == "GET" && (path == "/" || path == "/index.html")) {
            std::ifstream f(web_path_);
            if (!f) {
                return make_response(404, "text/plain", "web/index.html not found at " + web_path_.string());
            }
            std::ostringstream ss;
            ss << f.rdbuf();
            return make_response(200, "text/html; charset=utf-8", ss.str());
        }

        if (method == "GET" && path == "/healthz") {
            std::ostringstream oss;
            oss << "{\"status\":\"ok\",\"words\":" << word_count_
                << ",\"model\":\"" << json_escape(model_name_) << "\""
                << ",\"active_sessions\":" << active_session_count()
                << ",\"active_searches\":" << search_limiter_.active() << "}";
            return make_response(200, "application/json", oss.str());
        }

        if (method == "GET" && path == "/metrics") {
            std::ostringstream oss;
            oss << "# HELP scrabble_requests_total Total HTTP requests handled\n"
                << "# TYPE scrabble_requests_total counter\n"
                << "scrabble_requests_total " << requests_total_.load() << "\n"
                << "# HELP scrabble_ai_moves_total Total AI moves evaluated and played\n"
                << "# TYPE scrabble_ai_moves_total counter\n"
                << "scrabble_ai_moves_total " << ai_moves_total_.load() << "\n"
                << "# HELP scrabble_moves_evaluated_total Total legal moves scored by evaluators\n"
                << "# TYPE scrabble_moves_evaluated_total counter\n"
                << "scrabble_moves_evaluated_total " << moves_evaluated_total_.load() << "\n"
                << "# HELP scrabble_ai_latency_us_sum Cumulative AI move evaluation time in microseconds\n"
                << "# TYPE scrabble_ai_latency_us_sum counter\n"
                << "scrabble_ai_latency_us_sum " << ai_latency_us_sum_.load() << "\n"
                << "# HELP scrabble_active_sessions Number of live visitor game sessions\n"
                << "# TYPE scrabble_active_sessions gauge\n"
                << "scrabble_active_sessions " << active_session_count() << "\n"
                << "# HELP scrabble_active_searches Concurrent 2/3-ply search evaluations running now\n"
                << "# TYPE scrabble_active_searches gauge\n"
                << "scrabble_active_searches " << search_limiter_.active() << "\n"
                << "# HELP scrabble_rejected_busy_total Requests rejected due to search concurrency limit\n"
                << "# TYPE scrabble_rejected_busy_total counter\n"
                << "scrabble_rejected_busy_total " << search_limiter_.rejected_total() << "\n"
                << "# HELP scrabble_process_rss_bytes Current resident memory footprint in bytes\n"
                << "# TYPE scrabble_process_rss_bytes gauge\n"
                << "scrabble_process_rss_bytes " << read_rss_bytes() << "\n";
            return make_response(200, "text/plain; version=0.0.4", oss.str());
        }

        const std::string sid = extract_session_id(headers_view, query_string);
        auto sess = get_or_create_session(sid);

        try {
            if (method == "GET" && path == "/api/state") {
                std::lock_guard<std::mutex> lk(sess->mu);
                return make_response(200, "application/json", serialize_state_locked(*sess));
            }
            if (method == "POST" && path == "/api/new_game") {
                uint64_t seed = generate_random_seed();
                if (auto s = json_get_int(body, "seed"); s && *s > 0) {
                    seed = static_cast<uint64_t>(*s);
                }
                std::lock_guard<std::mutex> lk(sess->mu);
                sess->reset_game(seed);
                return make_response(200, "application/json", serialize_state_locked(*sess));
            }
            if (method == "POST" && path == "/api/analyze") {
                return handle_analyze(*sess, body);
            }
            if (method == "POST" && path == "/api/ai_move") {
                return handle_ai_move(*sess, body);
            }
            if (method == "POST" && path == "/api/play_move") {
                return handle_play_move(*sess, body);
            }
            if (method == "POST" && path == "/api/legal_moves") {
                return handle_legal_moves(*sess, body);
            }
            if (method == "POST" && path == "/api/goto_turn") {
                return handle_goto_turn(*sess, body);
            }
            if (method == "GET" && path == "/api/export_gcg") {
                std::lock_guard<std::mutex> lk(sess->mu);
                const GameState& final_st = sess->snapshots.empty() ? sess->state : sess->snapshots.back().state;
                const std::string gcg = export_gcg(sess->player_nicks, sess->player_names, sess->gcg_turns, final_st);
                return make_response(200, "text/plain; charset=utf-8", gcg);
            }
            if (method == "POST" && path == "/api/import_gcg") {
                return handle_import_gcg(*sess, body);
            }
            if (method == "POST" && path == "/api/reshuffle_bag") {
                std::lock_guard<std::mutex> lk(sess->mu);
                sess->reshuffle_bag();
                return make_response(200, "application/json", "{\"state\":" + serialize_state_locked(*sess) + "}");
            }
            if (method == "POST" && path == "/api/return_to_mainline") {
                return handle_return_to_mainline(*sess, body);
            }
            if (method == "POST" && path == "/api/set_rack") {
                return handle_set_rack(*sess, body);
            }
        } catch (const std::invalid_argument& e) {
            return make_response(400, "application/json",
                                 "{\"error\":\"" + json_escape(e.what()) + "\"}");
        } catch (const std::exception& e) {
            return make_response(500, "application/json",
                                 "{\"error\":\"" + json_escape(e.what()) + "\"}");
        }

        return make_response(404, "application/json", "{\"error\":\"Endpoint not found\"}");
    }

    static std::string make_response(int status, std::string_view content_type, const std::string& body) {
        std::string_view reason = "OK";
        if (status == 204) reason = "No Content";
        else if (status == 400) reason = "Bad Request";
        else if (status == 404) reason = "Not Found";
        else if (status == 413) reason = "Payload Too Large";
        else if (status == 500) reason = "Internal Server Error";
        else if (status == 503) reason = "Service Unavailable";

        std::ostringstream oss;
        oss << "HTTP/1.1 " << status << " " << reason << "\r\n"
            << "Content-Type: " << content_type << "\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Access-Control-Allow-Origin: *\r\n"
            << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            << "Access-Control-Allow-Headers: Content-Type, X-Session-Id\r\n"
            << "Connection: close\r\n\r\n"
            << body;
        return oss.str();
    }

private:
    static uint64_t generate_random_seed() {
        std::random_device rd;
        const uint64_t raw =
            (static_cast<uint64_t>(rd()) << 16) ^
            static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        return (raw % 900000ULL) + 1000ULL;
    }

    size_t active_session_count() const {
        std::lock_guard<std::mutex> lk(sessions_mu_);
        return sessions_.size();
    }

    std::shared_ptr<GameSession> get_or_create_session(const std::string& sid) {
        constexpr auto kSessionTtl = std::chrono::hours(2);
        const auto now = std::chrono::steady_clock::now();

        std::lock_guard<std::mutex> lk(sessions_mu_);
        auto it = sessions_.find(sid);
        if (it != sessions_.end()) {
            it->second->last_access = now;
            return it->second;
        }

        // Sweep idle sessions first
        for (auto sit = sessions_.begin(); sit != sessions_.end();) {
            if (now - sit->second->last_access > kSessionTtl) {
                sit = sessions_.erase(sit);
            } else {
                ++sit;
            }
        }

        // Enforce hard LRU cap so memory stays bounded under public traffic
        while (sessions_.size() >= max_sessions_) {
            auto oldest = sessions_.end();
            for (auto sit = sessions_.begin(); sit != sessions_.end(); ++sit) {
                if (oldest == sessions_.end() || sit->second->last_access < oldest->second->last_access) {
                    oldest = sit;
                }
            }
            if (oldest == sessions_.end()) break;
            sessions_.erase(oldest);
        }

        auto sess = std::make_shared<GameSession>();
        sess->last_access = now;
        sess->reset_game(generate_random_seed());
        sessions_.emplace(sid, sess);
        return sess;
    }

    std::string handle_set_rack(GameSession& sess, const std::string& body) {
        std::lock_guard<std::mutex> lk(sess.mu);
        const int64_t p_raw = json_get_int(body, "player").value_or(sess.state.current_player);
        if (p_raw != 0 && p_raw != 1) {
            return make_response(400, "application/json", "{\"error\":\"player must be 0 or 1\"}");
        }
        const int player = static_cast<int>(p_raw);
        const int opp = 1 - player;

        const auto rack_opt = json_get_string(body, "rack");
        if (!rack_opt) {
            return make_response(400, "application/json", "{\"error\":\"Missing 'rack' string\"}");
        }

        std::vector<uint8_t> req_tiles;
        req_tiles.reserve(kRackCapacity);
        for (char ch : *rack_opt) {
            if (std::isspace(static_cast<unsigned char>(ch))) continue;
            if (ch == '?') {
                req_tiles.push_back(static_cast<uint8_t>(kBlankIndex));
            } else if (std::isalpha(static_cast<unsigned char>(ch))) {
                const char up = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
                req_tiles.push_back(static_cast<uint8_t>(up - 'A'));
            } else {
                return make_response(
                    400,
                    "application/json",
                    "{\"error\":\"Invalid tile character in rack (use A-Z and ? for blanks)\"}");
            }
        }
        if (req_tiles.size() > static_cast<size_t>(kRackCapacity)) {
            return make_response(
                400,
                "application/json",
                "{\"error\":\"Rack cannot hold more than 7 tiles\"}");
        }

        // Strict 100-tile conservation:
        //   1. Return `player`'s old rack into `pool` alongside the remaining bag.
        //   2. Draw requested tiles from `pool` first; if needed, swap from `opp`'s rack
        //      and refill `opp`'s rack from `pool` so hidden deals never block valid edits!
        auto pool = sess.state.bag.remaining_counts();
        for (size_t i = 0; i <= kBlankIndex; ++i) {
            pool[i] = static_cast<uint8_t>(pool[i] + sess.state.racks[static_cast<size_t>(player)].counts[i]);
        }

        Rack opp_rack = sess.state.racks[static_cast<size_t>(opp)];
        const uint8_t opp_target_len = opp_rack.total;
        Rack new_rack{};

        for (uint8_t t : req_tiles) {
            if (pool[t] > 0) {
                --pool[t];
                new_rack.add(t);
            } else if (opp_rack.counts[t] > 0) {
                opp_rack.remove(t);
                new_rack.add(t);
            } else {
                const char ch = (t == kBlankIndex) ? '?' : static_cast<char>('A' + t);
                return make_response(
                    400,
                    "application/json",
                    "{\"error\":\"Not enough '" + std::string(1, ch) +
                        "' tiles available off the board (already played on board)\"}");
            }
        }

        std::random_device rd;
        const uint64_t fresh_seed =
            (static_cast<uint64_t>(rd()) << 16) ^
            static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        TileBag new_bag = TileBag::from_counts(pool, fresh_seed);

        if (opp_rack.total < opp_target_len) {
            new_bag.draw_into(opp_rack, static_cast<int>(opp_target_len - opp_rack.total));
        }

        sess.truncate_future_if_branched(/*reshuffle=*/false);
        sess.state.racks[static_cast<size_t>(player)] = new_rack;
        sess.state.racks[static_cast<size_t>(opp)] = opp_rack;
        sess.state.bag = new_bag;
        if (sess.cursor < sess.snapshots.size()) {
            sess.snapshots[sess.cursor].state = sess.state;
        }

        return make_response(200, "application/json", "{\"state\":" + serialize_state_locked(sess) + "}");
    }

    std::string handle_return_to_mainline(GameSession& sess, const std::string& body) {
        std::lock_guard<std::mutex> lk(sess.mu);
        if (!sess.has_mainline || sess.mainline_snapshots.empty()) {
            return make_response(400, "application/json", "{\"error\":\"No imported GCG mainline available\"}");
        }
        const int64_t default_ply = sess.in_variation ? static_cast<int64_t>(sess.fork_ply)
                                                      : static_cast<int64_t>(sess.mainline_snapshots.size() - 1);
        const int64_t req = json_get_int(body, "ply").value_or(default_ply);
        const size_t max_ply = sess.mainline_snapshots.size() - 1;
        const size_t target = static_cast<size_t>(std::clamp<int64_t>(req, 0, static_cast<int64_t>(max_ply)));

        sess.snapshots = sess.mainline_snapshots;
        sess.history = sess.mainline_history;
        sess.gcg_turns = sess.mainline_gcg_turns;
        sess.in_variation = false;
        sess.cursor = target;
        sess.state = sess.snapshots[sess.cursor].state;
        sess.last_move_cells_json = sess.snapshots[sess.cursor].last_move_cells_json;
        return make_response(200, "application/json", "{\"state\":" + serialize_state_locked(sess) + "}");
    }

    std::string handle_import_gcg(GameSession& sess, const std::string& body) {
        if (body.empty()) {
            return make_response(400, "application/json", "{\"error\":\"Empty GCG payload\"}");
        }
        std::random_device rd;
        const uint64_t import_seed =
            (static_cast<uint64_t>(rd()) << 16) ^
            static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        const GcgGame parsed = parse_gcg(body, import_seed);

        std::lock_guard<std::mutex> lk(sess.mu);
        sess.seed = 0;
        sess.player_nicks = parsed.player_nicks;
        sess.player_names = parsed.player_names;
        sess.gcg_turns = parsed.turns;
        sess.history.clear();
        sess.snapshots.clear();
        sess.snapshots.reserve(parsed.states.size());
        sess.history.reserve(parsed.turns.size());

        // Ply 0 snapshot
        sess.snapshots.push_back({parsed.states[0], "[]"});

        // Populate every ply snapshot and evaluate ValueMLP P(P0 wins) for the full timeline!
        for (size_t i = 0; i < parsed.turns.size(); ++i) {
            const auto& t = parsed.turns[i];
            const GameState& st_before = parsed.states[i];
            const GameState& st_after = parsed.states[i + 1];
            const std::string cells_json = serialize_move_cells(t.board_before, t.move);

            // Compute exact leave & pre-draw unseen for calibrated P(win) timeline
            const Rack leave = st_before.leave_after_move(t.player, t.move);
            auto unseen_obs = st_before.unseen_counts(t.player);
            if (t.move.is_exchange && t.move.word_len > 0) {
                for (uint8_t k = 0; k < t.move.word_len; ++k) {
                    if (t.move.tiles[k] <= kBlankIndex) ++unseen_obs[t.move.tiles[k]];
                }
            }

            sess.state = st_after;
            const float p0_win = estimate_p0_win_after_move_locked(sess, t.player, t.move, leave, unseen_obs);

            sess.history.push_back({
                t.turn,
                t.player,
                parsed.player_names[static_cast<size_t>(t.player)],
                t.move.word_string(),
                static_cast<int>(t.move.row),
                static_cast<int>(t.move.col),
                t.move.dir == Direction::Down ? 'D' : 'A',
                t.points,
                p0_win,
                0.0,
                0.0,
                0,
            });
            sess.snapshots.push_back({st_after, cells_json});
        }

        // Save immutable mainline copy so branching never corrupts the imported GCG!
        sess.mainline_snapshots = sess.snapshots;
        sess.mainline_history = sess.history;
        sess.mainline_gcg_turns = sess.gcg_turns;
        sess.has_mainline = true;
        sess.in_variation = false;
        sess.fork_ply = 0;

        sess.cursor = sess.snapshots.size() - 1;
        sess.state = sess.snapshots[sess.cursor].state;
        sess.last_move_cells_json = sess.snapshots[sess.cursor].last_move_cells_json;
        return make_response(200, "application/json", "{\"state\":" + serialize_state_locked(sess) + "}");
    }

    std::string handle_goto_turn(GameSession& sess, const std::string& body) {
        std::lock_guard<std::mutex> lk(sess.mu);
        const int64_t req = json_get_int(body, "ply").value_or(static_cast<int64_t>(sess.cursor));
        const size_t max_ply = sess.snapshots.empty() ? 0 : (sess.snapshots.size() - 1);
        sess.cursor = static_cast<size_t>(std::clamp<int64_t>(req, 0, static_cast<int64_t>(max_ply)));
        sess.state = sess.snapshots[sess.cursor].state;
        sess.last_move_cells_json = sess.snapshots[sess.cursor].last_move_cells_json;
        return make_response(200, "application/json", "{\"state\":" + serialize_state_locked(sess) + "}");
    }

    // Evaluate P(P0 wins) for the win-probability timeline right after `mover` plays `chosen`.
    float estimate_p0_win_after_move_locked(
        const GameSession& sess,
        int mover,
        const Move& chosen,
        const Rack& leave_before_step,
        const std::array<uint8_t, kAlphabetSize + 1>& unseen_pre_draw) {
        if (sess.state.game_over) {
            if (sess.state.scores[0] > sess.state.scores[1]) return 1.0f;
            if (sess.state.scores[0] < sess.state.scores[1]) return 0.0f;
            return 0.5f;
        }
        PositionRecord rec{};
        rec.board = sess.state.board.cells();
        rec.leave = leave_before_step.counts;
        rec.unseen = unseen_pre_draw;
        rec.bag_remaining = static_cast<uint8_t>(sess.state.bag.remaining());
        rec.turn = static_cast<uint8_t>(std::min(std::max(0, sess.state.turn - 1), 255));
        rec.score_diff = static_cast<int16_t>(
            sess.state.scores[static_cast<size_t>(mover)] - sess.state.scores[static_cast<size_t>(1 - mover)]);
        std::array<float, kScalarFeatureDim> feat{};
        extract_scalar_features(rec, feat.data());
        const auto preds = onnx_eval_->infer_batch(feat, 1);
        const float p_mover = fast_sigmoid(preds[0].win_logit);
        (void)chosen;
        return (mover == 0) ? p_mover : (1.0f - p_mover);
    }

    struct EvalOutput {
        std::string bot_name;
        double movegen_us{0.0};
        double eval_us{0.0};
        size_t legal_count{0};
        std::vector<RankedCandidate> ranked;
        std::vector<RankedCandidate> extra_moves;
        std::string pin_error;
    };

    EvalOutput run_evaluation_locked(
        const GameSession& sess,
        const std::string& bot,
        int top_m,
        int samples,
        int plies,
        size_t limit,
        bool use_bayesian = true,
        const std::optional<Move>& played_move = std::nullopt,
        const std::string& pin_query = "",
        const std::optional<Move>& exact_pin = std::nullopt) {
        EvalOutput out;
        const GameState& st = sess.state;
        const int mover = st.current_player;
        const Rack& rack = st.racks[static_cast<size_t>(mover)];

        const auto tg0 = std::chrono::steady_clock::now();
        std::vector<Move> moves;
        moves.reserve(1024);
        movegen_->generate_all_moves(st.board, rack, st.bag.remaining(), moves);
        const auto tg1 = std::chrono::steady_clock::now();
        out.movegen_us = std::chrono::duration<double, std::micro>(tg1 - tg0).count();
        out.legal_count = moves.size();

        if (moves.empty()) {
            out.bot_name = bot;
            return out;
        }

        // Resolve user-pinned move(s) and GCG played move against legal `moves`
        std::vector<Move> pinned_moves;
        if (exact_pin.has_value()) {
            for (const Move& m : moves) {
                if (same_move_srv(m, *exact_pin)) {
                    pinned_moves.push_back(m);
                    break;
                }
            }
            if (pinned_moves.empty() && exact_pin->is_pass) {
                pinned_moves.push_back(Move::pass());
            }
        } else if (!pin_query.empty()) {
            std::string q = pin_query;
            while (!q.empty() && std::isspace(static_cast<unsigned char>(q.front()))) q.erase(q.begin());
            while (!q.empty() && std::isspace(static_cast<unsigned char>(q.back()))) q.pop_back();
            std::string q_up = q;
            for (char& ch : q_up) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));

            if (q_up == "PASS" || q_up == "-") {
                pinned_moves.push_back(Move::pass());
            } else if (!q_up.empty() && (q_up[0] == '-' || q_up.rfind("EXCH ", 0) == 0)) {
                const std::string tiles_str = (q_up[0] == '-') ? q_up.substr(1) : q_up.substr(5);
                const Move req_exch = Move::exchange_from_string(tiles_str);
                if (!st.bag.can_exchange()) {
                    out.pin_error = "Tile exchange requires at least 7 tiles in the bag.";
                } else if (req_exch.word_len == 0) {
                    out.pin_error = "Invalid exchange tiles '" + pin_query + "'.";
                } else {
                    for (const Move& m : moves) {
                        if (same_move_srv(m, req_exch)) {
                            pinned_moves.push_back(m);
                            break;
                        }
                    }
                    if (pinned_moves.empty()) {
                        out.pin_error = "Cannot exchange '" + tiles_str + "' from active rack.";
                    }
                }
            } else if (!q_up.empty()) {
                std::vector<const Move*> matches;
                for (const Move& m : moves) {
                    if (m.is_exchange || m.is_pass) continue;
                    std::string ws = m.word_string();
                    for (char& ch : ws) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
                    if (ws == q_up) matches.push_back(&m);
                }
                std::sort(matches.begin(), matches.end(), [](const Move* a, const Move* b) {
                    return a->score > b->score;
                });
                for (size_t i = 0; i < std::min<size_t>(3, matches.size()); ++i) {
                    pinned_moves.push_back(*matches[i]);
                }
                if (pinned_moves.empty()) {
                    out.pin_error = "No legal placement of '" + q_up + "' from the active rack.";
                }
            }
        }

        // Build `forced_candidates` = played_move + pinned_moves (ensuring Pass is in `moves` if forced)
        std::vector<Move> forced_candidates;
        auto add_forced = [&](const Move& m) {
            for (const Move& existing : forced_candidates) {
                if (same_move_srv(existing, m)) return;
            }
            bool in_moves = false;
            for (const Move& lm : moves) {
                if (same_move_srv(lm, m)) {
                    forced_candidates.push_back(lm);
                    in_moves = true;
                    break;
                }
            }
            if (!in_moves && m.is_pass) {
                moves.push_back(Move::pass());
                forced_candidates.push_back(Move::pass());
            }
        };
        if (played_move.has_value()) add_forced(*played_move);
        for (const Move& pm : pinned_moves) add_forced(pm);

        auto is_played_fn = [&](const Move& m) {
            return played_move.has_value() && same_move_srv(m, *played_move);
        };
        auto is_pinned_fn = [&](const Move& m) {
            for (const Move& pm : pinned_moves) {
                if (same_move_srv(m, pm)) return true;
            }
            return false;
        };

        const auto te0 = std::chrono::steady_clock::now();

        if (bot == "search") {
            SearchConfig scfg;
            scfg.top_m = std::clamp(top_m, 2, 16);
            scfg.num_samples = std::clamp(samples, 1, 32);
            scfg.plies = std::clamp(plies, 2, 3);
            scfg.search_threads = search_threads_;
            scfg.pre_endgame_screen_all = true;
            scfg.pre_endgame_stage0_max_m = 512;
            scfg.pre_endgame_stage0_samples = 8;
            scfg.pre_endgame_wide_m = std::clamp(std::max(scfg.top_m * 3, 44), 24, 48);
            scfg.pre_endgame_stage1_samples = 24;
            scfg.pre_endgame_final_m = std::clamp(std::max(scfg.top_m, 14), 10, 18);
            scfg.pre_endgame_stage2_samples = std::clamp(std::max(scfg.num_samples * 2, 128), 64, 128);
            scfg.pre_endgame_embedded_ab = true;
            scfg.pre_endgame_ab_nodes = 48;
            scfg.endgame.max_nodes = 12000;
            scfg.use_bayesian_inference = use_bayesian;
            const std::string btag = use_bayesian ? "+Bayes" : "";
            if (st.bag.empty()) {
                scfg.name = "EndgameSolver(αβ,bag=0)";
            } else if (st.bag.remaining() <= scfg.pre_endgame_bag) {
                const size_t s0_n = std::min<size_t>(moves.size(), static_cast<size_t>(scfg.pre_endgame_stage0_max_m));
                scfg.name = "PreEndgame(halving," + std::to_string(s0_n) + "->120->" +
                            std::to_string(scfg.pre_endgame_wide_m) + "->" +
                            std::to_string(scfg.pre_endgame_final_m) + ",K=" +
                            std::to_string(scfg.pre_endgame_stage2_samples) + "+αβ" + btag + ")";
            } else {
                scfg.name = "Search_v4(" + std::to_string(scfg.plies) + "ply,M=" +
                            std::to_string(scfg.top_m) + ",K=" + std::to_string(scfg.num_samples) + btag + ")";
            }
            out.bot_name = scfg.name;

            SearchEvaluator search(*movegen_, *onnx_eval_, scfg);
            const auto analyzed = search.analyze_moves(st, moves, forced_candidates);
            const size_t take = std::min(limit, analyzed.size());
            out.ranked.reserve(take);
            for (size_t i = 0; i < analyzed.size(); ++i) {
                const auto& r = analyzed[i];
                const bool is_pl = is_played_fn(r.move);
                const bool is_pn = is_pinned_fn(r.move);
                if (i < take) {
                    const Rack lv = st.leave_after_move(mover, r.move);
                    out.ranked.push_back({
                        r.move, lv.to_string(), r.p_win_1ply, r.p_win_2ply,
                        r.avg_opp_score, r.avg_spread_2ply,
                        static_cast<int>(i + 1), is_pl, is_pn,
                        r.opp_bingo_prob, r.opp_high_score_prob, r.threat_worlds, r.opp_threats
                    });
                } else if (is_pl || is_pn) {
                    const Rack lv = st.leave_after_move(mover, r.move);
                    out.extra_moves.push_back({
                        r.move, lv.to_string(), r.p_win_1ply, r.p_win_2ply,
                        r.avg_opp_score, r.avg_spread_2ply,
                        static_cast<int>(i + 1), is_pl, is_pn,
                        r.opp_bingo_prob, r.opp_high_score_prob, r.threat_worlds, r.opp_threats
                    });
                }
            }
        } else {
            std::vector<float> scores;
            if (bot == "greedy") {
                out.bot_name = "Greedy_v0";
                greedy_eval_.evaluate_moves(st, moves, scores);
            } else if (bot == "leave") {
                out.bot_name = "StaticLeave_v1";
                static_eval_.evaluate_moves(st, moves, scores);
            } else if (bot == "synergy") {
                out.bot_name = "SynergyLeave_v2";
                synergy_eval_.evaluate_moves(st, moves, scores);
            } else if (bot == "leavemlp") {
                out.bot_name = "LeaveMLP_v3";
                leave_mlp_eval_.evaluate_moves(st, moves, scores);
            } else {
                out.bot_name = "ValueMLP(" + model_name_ + ")";
                onnx_eval_->evaluate_moves(st, moves, scores);
            }

            std::vector<size_t> order(moves.size());
            for (size_t i = 0; i < moves.size(); ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return scores[a] > scores[b]; });

            const size_t take = std::min(limit, moves.size());
            std::vector<Move> eval_subset;
            std::vector<size_t> subset_ranks;
            eval_subset.reserve(take + forced_candidates.size());
            subset_ranks.reserve(take + forced_candidates.size());
            for (size_t i = 0; i < order.size(); ++i) {
                const Move& m = moves[order[i]];
                if (i < take || is_played_fn(m) || is_pinned_fn(m)) {
                    eval_subset.push_back(m);
                    subset_ranks.push_back(i + 1);
                }
            }

            std::vector<float> nn_logits;
            onnx_eval_->evaluate_moves(st, eval_subset, nn_logits);

            out.ranked.reserve(take);
            for (size_t j = 0; j < eval_subset.size(); ++j) {
                const Move& m = eval_subset[j];
                const Rack lv = st.leave_after_move(mover, m);
                const float p1 = fast_sigmoid(nn_logits[j]);
                const int rk = static_cast<int>(subset_ranks[j]);
                RankedCandidate rc{m, lv.to_string(), p1, p1, 0.0f, 0.0f, rk, is_played_fn(m), is_pinned_fn(m)};
                if (subset_ranks[j] <= take) out.ranked.push_back(std::move(rc));
                else out.extra_moves.push_back(std::move(rc));
            }
        }

        const auto te1 = std::chrono::steady_clock::now();
        out.eval_us = std::chrono::duration<double, std::micro>(te1 - te0).count();
        moves_evaluated_total_.fetch_add(moves.size(), std::memory_order_relaxed);
        return out;
    }

    std::string handle_analyze(GameSession& sess, const std::string& body) {
        const std::string bot = json_get_string(body, "bot").value_or("search");
        const int top_m = static_cast<int>(json_get_int(body, "top_m").value_or(8));
        const int samples = static_cast<int>(json_get_int(body, "samples").value_or(8));
        const int plies = static_cast<int>(json_get_int(body, "plies").value_or(2));
        const bool use_bayesian = json_get_bool(body, "bayesian").value_or(true);
        const std::string pin_query = json_get_string(body, "pin_query").value_or("");
        const size_t limit = static_cast<size_t>(std::clamp<int64_t>(json_get_int(body, "limit").value_or(10), 1, 20));

        // Enforce strict lock order (SearchLimiter -> sess.mu) to cap public CPU load cleanly
        SearchLimiter::Guard search_guard;
        if (bot == "search") {
            search_guard = search_limiter_.try_acquire(std::chrono::seconds(15));
            if (!search_guard.acquired()) {
                return make_response(
                    503,
                    "application/json",
                    "{\"error\":\"Server is busy running other AI analyses; please retry in a moment.\"}");
            }
        }

        std::lock_guard<std::mutex> lk(sess.mu);
        if (sess.state.game_over) {
            return make_response(200, "application/json",
                                 "{\"game_over\":true,\"legal_count\":0,\"movegen_us\":0,\"eval_us\":0,\"top_moves\":[],\"extra_moves\":[]}");
        }

        // Detect actual played move at current ply (if viewing a GCG / historical ply!)
        std::optional<Move> played_move;
        if (sess.cursor < sess.gcg_turns.size() &&
            sess.gcg_turns[sess.cursor].player == sess.state.current_player) {
            played_move = sess.gcg_turns[sess.cursor].move;
        }

        // Optional exact pinned placement (e.g. clicking "Eval" on a specific row in Legal Moves Explorer)
        std::optional<Move> exact_pin;
        if (auto pw = json_get_string(body, "pin_word"); pw && !pw->empty()) {
            const auto pr = json_get_int(body, "pin_row");
            const auto pc = json_get_int(body, "pin_col");
            const auto pd = json_get_string(body, "pin_dir");
            if (pr && pc && pd) {
                const Direction dir = (!pd->empty() && ((*pd)[0] == 'D' || (*pd)[0] == 'd'))
                                          ? Direction::Down
                                          : Direction::Across;
                std::vector<Move> tmp;
                movegen_->generate_moves(
                    sess.state.board,
                    sess.state.racks[static_cast<size_t>(sess.state.current_player)],
                    tmp);
                for (const Move& m : tmp) {
                    if (m.row == *pr && m.col == *pc && m.dir == dir && m.word_string() == *pw) {
                        exact_pin = m;
                        break;
                    }
                }
            }
        }

        const EvalOutput ev = run_evaluation_locked(
            sess, bot, top_m, samples, plies, limit, use_bayesian, played_move, pin_query, exact_pin);

        // Compute live Bayesian opponent belief marginals for UI display (~1 ms on 8T)
        BayesianBeliefSummary belief{};
        const int opp = 1 - sess.state.current_player;
        const auto& opp_obs = sess.state.last_move_by[static_cast<size_t>(opp)];
        std::string skip_reason;
        if (!use_bayesian) {
            skip_reason = "Bayesian Read disabled";
        } else if (sess.state.bag.empty()) {
            skip_reason = "Bag empty — opponent rack is 100% exact";
        } else if (!opp_obs.valid) {
            skip_reason = "No prior opponent move yet";
        } else if (opp_obs.move.is_exchange) {
            skip_reason = "Opponent exchanged " + std::to_string(opp_obs.tiles_drawn) +
                          " tile" + (opp_obs.tiles_drawn == 1 ? "" : "s") + " (hidden dump)";
        } else {
            const int opp_len = static_cast<int>(sess.state.racks[static_cast<size_t>(opp)].total);
            const int kept = opp_len - std::max(0, opp_obs.tiles_drawn);
            if (kept < 2) {
                skip_reason = "Opponent played " + opp_obs.move.word_string() + " (drew " +
                              std::to_string(opp_obs.tiles_drawn) + ", only " + std::to_string(std::max(0, kept)) +
                              " kept)";
            } else {
                BayesianConfig bcfg;
                bcfg.threads = search_threads_;
                bcfg.pool_multiplier = 4;
                bcfg.max_pool = 320;
                belief = BayesianRackSampler(*movegen_, bcfg).sample_worlds(
                    sess.state, 64, 1337ULL ^ static_cast<uint64_t>(sess.state.turn * 2654435761ULL));
                if (!belief.active) {
                    skip_reason = "Uniform fallback (insufficient kept tiles)";
                }
            }
        }

        // Compute direct opponent threats on current board (~3-5 ms, reusing Bayesian worlds!)
        SearchConfig threat_cfg;
        threat_cfg.search_threads = search_threads_;
        const DirectThreatReport direct_threats =
            SearchEvaluator(*movegen_, *onnx_eval_, threat_cfg)
                .analyze_direct_threats(sess.state, belief.worlds, belief.active);

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1);
        oss << "{"
            << "\"bot_name\":\"" << json_escape(ev.bot_name) << "\","
            << "\"legal_count\":" << ev.legal_count << ","
            << "\"movegen_us\":" << ev.movegen_us << ","
            << "\"eval_us\":" << ev.eval_us << ","
            << "\"total_us\":" << (ev.movegen_us + ev.eval_us) << ","
            << "\"bayesian\":{"
            << "\"active\":" << (belief.active ? "true" : "false") << ","
            << "\"skip_reason\":\"" << json_escape(skip_reason) << "\","
            << "\"kept_tiles\":" << belief.kept_tiles << ","
            << "\"pool_size\":" << belief.pool_size << ","
            << "\"ess\":" << belief.effective_sample_size << ","
            << "\"prior_opp_prob\":" << std::setprecision(3) << belief.prior_opp_prob << ","
            << "\"opp_last_word\":\"" << json_escape(opp_obs.valid ? opp_obs.move.word_string() : "") << "\","
            << "\"opp_last_score\":" << (opp_obs.valid ? static_cast<int>(opp_obs.move.score) : 0) << ","
            << "\"tile_opp_prob\":[";
        for (size_t i = 0; i < kAlphabetSize + 1; ++i) {
            if (i > 0) oss << ",";
            oss << belief.tile_on_opp_prob[i];
        }
        oss << "]},\"direct_threats\":{"
            << "\"worlds\":" << direct_threats.worlds << ","
            << "\"exact\":" << (direct_threats.exact ? "true" : "false") << ","
            << "\"bayesian_active\":" << (direct_threats.bayesian_active ? "true" : "false") << ","
            << "\"avg_opp_score\":" << std::setprecision(1) << direct_threats.avg_opp_score << ","
            << "\"bingo_prob\":" << std::setprecision(4) << direct_threats.bingo_prob << ","
            << "\"high_score_prob\":" << direct_threats.high_score_prob << ","
            << "\"lanes\":[";
        for (size_t i = 0; i < direct_threats.lanes.size(); ++i) {
            if (i > 0) oss << ",";
            oss << serialize_threat_lane(sess.state.board, direct_threats.lanes[i]);
        }
        oss << "]},\"pin_error\":\"" << json_escape(ev.pin_error) << "\",\"top_moves\":[";
        for (size_t i = 0; i < ev.ranked.size(); ++i) {
            if (i > 0) oss << ",";
            oss << serialize_candidate(sess.state.board, ev.ranked[i]);
        }
        oss << "],\"extra_moves\":[";
        for (size_t i = 0; i < ev.extra_moves.size(); ++i) {
            if (i > 0) oss << ",";
            oss << serialize_candidate(sess.state.board, ev.extra_moves[i]);
        }
        oss << "]}";
        return make_response(200, "application/json", oss.str());
    }

    std::string handle_ai_move(GameSession& sess, const std::string& body) {
        const std::string bot = json_get_string(body, "bot").value_or("search");
        const int top_m = static_cast<int>(json_get_int(body, "top_m").value_or(8));
        const int samples = static_cast<int>(json_get_int(body, "samples").value_or(8));
        const int plies = static_cast<int>(json_get_int(body, "plies").value_or(2));
        const bool use_bayesian = json_get_bool(body, "bayesian").value_or(true);

        SearchLimiter::Guard search_guard;
        if (bot == "search") {
            search_guard = search_limiter_.try_acquire(std::chrono::seconds(15));
            if (!search_guard.acquired()) {
                return make_response(
                    503,
                    "application/json",
                    "{\"error\":\"Server is busy running other AI moves; please retry in a moment.\"}");
            }
        }

        std::lock_guard<std::mutex> lk(sess.mu);
        if (sess.state.game_over) {
            return make_response(200, "application/json", "{\"state\":" + serialize_state_locked(sess) + "}");
        }

        std::vector<uint8_t> forced_draws;
        if (auto fd_opt = json_get_string(body, "force_draw"); fd_opt && !fd_opt->empty()) {
            forced_draws = parse_tile_indices(*fd_opt);
            std::string fd_err;
            if (!validate_force_draw(sess.state.bag, forced_draws, fd_err)) {
                return make_response(400, "application/json", "{\"error\":\"" + json_escape(fd_err) + "\"}");
            }
        }

        const int mover = sess.state.current_player;
        const int turn_before = sess.state.turn;
        const Board board_before = sess.state.board;

        const EvalOutput ev = run_evaluation_locked(sess, bot, top_m, samples, plies, 6, use_bayesian);
        const Move chosen = ev.ranked.empty() ? Move::pass() : ev.ranked[0].move;
        const Rack leave = sess.state.leave_after_move(mover, chosen);
        auto unseen_obs = sess.state.unseen_counts(mover);
        if (chosen.is_exchange && chosen.word_len > 0) {
            for (uint8_t i = 0; i < chosen.word_len; ++i) {
                if (chosen.tiles[i] <= kBlankIndex) ++unseen_obs[chosen.tiles[i]];
            }
        }

        // Serialize top_moves against `board_before` so cells reflect what was newly placed!
        std::ostringstream top_oss;
        top_oss << "[";
        for (size_t i = 0; i < ev.ranked.size(); ++i) {
            if (i > 0) top_oss << ",";
            top_oss << serialize_candidate(board_before, ev.ranked[i]);
        }
        top_oss << "]";

        const bool reshuffle = json_get_bool(body, "reshuffle_bag").value_or(false);
        sess.truncate_future_if_branched(reshuffle);
        if (!forced_draws.empty()) {
            sess.state.bag.stack_next_draws(forced_draws);
        }

        const Rack rack_before = sess.state.racks[static_cast<size_t>(mover)];
        sess.last_move = chosen;
        sess.last_move_cells_json = serialize_move_cells(board_before, chosen);
        const int pts = sess.state.step(chosen);
        const float p0_win = estimate_p0_win_after_move_locked(sess, mover, chosen, leave, unseen_obs);

        sess.gcg_turns.push_back({
            turn_before,
            mover,
            rack_before,
            chosen,
            pts,
            sess.state.scores[static_cast<size_t>(mover)],
            board_before,
        });
        sess.history.push_back({
            turn_before,
            mover,
            ev.bot_name,
            chosen.word_string(),
            static_cast<int>(chosen.row),
            static_cast<int>(chosen.col),
            chosen.dir == Direction::Down ? 'D' : 'A',
            pts,
            p0_win,
            ev.movegen_us,
            ev.eval_us,
            ev.legal_count,
        });
        sess.snapshots.push_back({sess.state, sess.last_move_cells_json});
        sess.cursor = sess.snapshots.size() - 1;

        ai_moves_total_.fetch_add(1, std::memory_order_relaxed);
        ai_latency_us_sum_.fetch_add(
            static_cast<uint64_t>(ev.movegen_us + ev.eval_us), std::memory_order_relaxed);

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1);
        oss << "{"
            << "\"bot_name\":\"" << json_escape(ev.bot_name) << "\","
            << "\"legal_count\":" << ev.legal_count << ","
            << "\"movegen_us\":" << ev.movegen_us << ","
            << "\"eval_us\":" << ev.eval_us << ","
            << "\"total_us\":" << (ev.movegen_us + ev.eval_us) << ","
            << "\"top_moves\":" << top_oss.str() << ","
            << "\"state\":" << serialize_state_locked(sess)
            << "}";
        return make_response(200, "application/json", oss.str());
    }

    std::string handle_play_move(GameSession& sess, const std::string& body) {
        std::lock_guard<std::mutex> lk(sess.mu);
        if (sess.state.game_over) {
            return make_response(400, "application/json", "{\"error\":\"Game is already over\"}");
        }

        const int mover = sess.state.current_player;
        const int turn_before = sess.state.turn;
        const Board board_before = sess.state.board;

        Move chosen = Move::pass();
        size_t legal_cnt = 0;

        if (auto exch_opt = json_get_string(body, "exchange"); exch_opt && !exch_opt->empty()) {
            if (!sess.state.bag.can_exchange()) {
                return make_response(
                    400,
                    "application/json",
                    "{\"error\":\"Tile exchange requires at least 7 tiles remaining in the bag.\"}");
            }
            const Move req_exch = Move::exchange_from_string(*exch_opt);
            if (req_exch.word_len == 0) {
                return make_response(400, "application/json", "{\"error\":\"No valid tiles specified for exchange.\"}");
            }
            // Validate every exchanged tile is present on the mover's rack
            Rack check_rack = sess.state.racks[static_cast<size_t>(mover)];
            for (uint8_t i = 0; i < req_exch.word_len; ++i) {
                if (!check_rack.remove(req_exch.tiles[i])) {
                    return make_response(
                        400,
                        "application/json",
                        "{\"error\":\"Cannot exchange '" + json_escape(*exch_opt) + "': tiles not on your rack.\"}");
                }
            }
            chosen = req_exch;
        } else if (!json_get_bool(body, "pass").value_or(false)) {
            const auto row_opt = json_get_int(body, "row");
            const auto col_opt = json_get_int(body, "col");
            const auto dir_opt = json_get_string(body, "dir");
            const auto word_opt = json_get_string(body, "word");
            if (!row_opt || !col_opt || !dir_opt || !word_opt) {
                return make_response(400, "application/json",
                                     "{\"error\":\"Expected row, col, dir ('A'/'D'), and word\"}");
            }

            const int req_r = static_cast<int>(*row_opt);
            const int req_c = static_cast<int>(*col_opt);
            const Direction req_dir = (!dir_opt->empty() && (dir_opt->at(0) == 'D' || dir_opt->at(0) == 'd'))
                                          ? Direction::Down
                                          : Direction::Across;

            std::string req_word_upper = *word_opt;
            std::string req_word_raw = *word_opt;
            for (char& ch : req_word_upper) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));

            std::vector<Move> moves;
            moves.reserve(1024);
            movegen_->generate_moves(sess.state.board, sess.state.racks[static_cast<size_t>(mover)], moves);
            legal_cnt = moves.size();

            // Prefer exact case match (distinguishes blank placement), else case-insensitive match
            const Move* exact_match = nullptr;
            const Move* ci_match = nullptr;
            for (const Move& m : moves) {
                if (m.row != req_r || m.col != req_c || m.dir != req_dir) continue;
                const std::string ws = m.word_string();
                if (ws == req_word_raw) {
                    exact_match = &m;
                    break;
                }
                std::string ws_up = ws;
                for (char& ch : ws_up) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
                if (ws_up == req_word_upper && !ci_match) {
                    ci_match = &m;
                }
            }

            const Move* found = exact_match ? exact_match : ci_match;
            if (!found) {
                return make_response(
                    400,
                    "application/json",
                    "{\"error\":\"Illegal move: '" + json_escape(*word_opt) + "' at (" +
                        std::to_string(req_r) + "," + std::to_string(req_c) + " " +
                        (req_dir == Direction::Down ? "Down" : "Across") +
                        ") is not a valid ENABLE1 play from your rack.\"}");
            }
            chosen = *found;
        }

        std::vector<uint8_t> forced_draws;
        if (auto fd_opt = json_get_string(body, "force_draw"); fd_opt && !fd_opt->empty()) {
            forced_draws = parse_tile_indices(*fd_opt);
            std::string fd_err;
            if (!validate_force_draw(sess.state.bag, forced_draws, fd_err)) {
                return make_response(400, "application/json", "{\"error\":\"" + json_escape(fd_err) + "\"}");
            }
        }

        const Rack leave = sess.state.leave_after_move(mover, chosen);
        auto unseen_obs = sess.state.unseen_counts(mover);
        if (chosen.is_exchange && chosen.word_len > 0) {
            for (uint8_t i = 0; i < chosen.word_len; ++i) {
                if (chosen.tiles[i] <= kBlankIndex) ++unseen_obs[chosen.tiles[i]];
            }
        }
        const bool reshuffle = json_get_bool(body, "reshuffle_bag").value_or(false);
        sess.truncate_future_if_branched(reshuffle);
        if (!forced_draws.empty()) {
            sess.state.bag.stack_next_draws(forced_draws);
        }

        const Rack rack_before = sess.state.racks[static_cast<size_t>(mover)];
        sess.last_move = chosen;
        sess.last_move_cells_json = serialize_move_cells(board_before, chosen);
        const int pts = sess.state.step(chosen);
        const float p0_win = estimate_p0_win_after_move_locked(sess, mover, chosen, leave, unseen_obs);

        sess.gcg_turns.push_back({
            turn_before,
            mover,
            rack_before,
            chosen,
            pts,
            sess.state.scores[static_cast<size_t>(mover)],
            board_before,
        });
        sess.history.push_back({
            turn_before,
            mover,
            "Human",
            chosen.word_string(),
            static_cast<int>(chosen.row),
            static_cast<int>(chosen.col),
            chosen.dir == Direction::Down ? 'D' : 'A',
            pts,
            p0_win,
            0.0,
            0.0,
            legal_cnt,
        });
        sess.snapshots.push_back({sess.state, sess.last_move_cells_json});
        sess.cursor = sess.snapshots.size() - 1;

        return make_response(200, "application/json", "{\"state\":" + serialize_state_locked(sess) + "}");
    }

    std::string handle_legal_moves(GameSession& sess, const std::string& body) {
        std::string filter = json_get_string(body, "filter").value_or("");
        for (char& ch : filter) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
        const size_t limit = static_cast<size_t>(std::clamp<int64_t>(json_get_int(body, "limit").value_or(40), 1, 100));

        std::lock_guard<std::mutex> lk(sess.mu);
        if (sess.state.game_over) {
            return make_response(200, "application/json", "{\"total\":0,\"moves\":[]}");
        }

        const int mover = sess.state.current_player;
        std::vector<Move> moves;
        moves.reserve(1024);
        movegen_->generate_moves(sess.state.board, sess.state.racks[static_cast<size_t>(mover)], moves);

        std::sort(moves.begin(), moves.end(), [](const Move& a, const Move& b) { return a.score > b.score; });

        std::ostringstream oss;
        oss << "{\"total\":" << moves.size() << ",\"moves\":[";
        size_t emitted = 0;
        for (const Move& m : moves) {
            const std::string ws = m.word_string();
            if (!filter.empty()) {
                std::string up = ws;
                for (char& ch : up) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
                if (up.find(filter) == std::string::npos) continue;
            }
            if (emitted > 0) oss << ",";
            const Rack lv = sess.state.leave_after_move(mover, m);
            oss << "{"
                << "\"word\":\"" << json_escape(ws) << "\","
                << "\"row\":" << static_cast<int>(m.row) << ","
                << "\"col\":" << static_cast<int>(m.col) << ","
                << "\"dir\":\"" << (m.dir == Direction::Down ? "D" : "A") << "\","
                << "\"score\":" << static_cast<int>(m.score) << ","
                << "\"leave\":\"" << json_escape(lv.to_string()) << "\","
                << "\"cells\":" << serialize_move_cells(sess.state.board, m)
                << "}";
            if (++emitted >= limit) break;
        }
        oss << "]}";
        return make_response(200, "application/json", oss.str());
    }

    std::string serialize_state_locked(const GameSession& sess) const {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4);
        oss << "{"
            << "\"seed\":" << sess.seed << ","
            << "\"turn\":" << sess.state.turn << ","
            << "\"cursor\":" << sess.cursor << ","
            << "\"max_ply\":" << (sess.snapshots.empty() ? 0 : (sess.snapshots.size() - 1)) << ","
            << "\"has_mainline\":" << (sess.has_mainline ? "true" : "false") << ","
            << "\"in_variation\":" << (sess.in_variation ? "true" : "false") << ","
            << "\"fork_ply\":" << sess.fork_ply << ","
            << "\"mainline_max_ply\":" << (sess.mainline_snapshots.empty() ? 0 : (sess.mainline_snapshots.size() - 1)) << ","
            << "\"current_player\":" << sess.state.current_player << ","
            << "\"game_over\":" << (sess.state.game_over ? "true" : "false") << ","
            << "\"bag_remaining\":" << sess.state.bag.remaining() << ","
            << "\"can_exchange\":" << (sess.state.bag.can_exchange() ? "true" : "false") << ","
            << "\"consecutive_passes\":" << sess.state.consecutive_passes << ","
            << "\"scores\":[" << sess.state.scores[0] << "," << sess.state.scores[1] << "],"
            << "\"racks\":[\"" << json_escape(sess.state.racks[0].to_string()) << "\",\""
            << json_escape(sess.state.racks[1].to_string()) << "\"],"
            << "\"player_names\":[\"" << json_escape(sess.player_names[0]) << "\",\""
            << json_escape(sess.player_names[1]) << "\"],"
            << "\"model\":\"" << json_escape(model_name_) << "\","
            << "\"board\":[";
        const auto& cells = sess.state.board.cells();
        for (size_t i = 0; i < kNumCells; ++i) {
            if (i > 0) oss << ",";
            if (is_empty(cells[i])) {
                oss << "\"\"";
            } else {
                oss << "\"" << tile_to_char(cells[i]) << "\"";
            }
        }
        oss << "],\"unseen_current\":[";
        const auto unseen = sess.state.unseen_counts(sess.state.current_player);
        for (size_t i = 0; i < kAlphabetSize + 1; ++i) {
            if (i > 0) oss << ",";
            oss << static_cast<int>(unseen[i]);
        }
        oss << "],\"bag_counts\":[";
        const auto bag_cnts = sess.state.bag.remaining_counts();
        for (size_t i = 0; i < kAlphabetSize + 1; ++i) {
            if (i > 0) oss << ",";
            oss << static_cast<int>(bag_cnts[i]);
        }
        oss << "],\"last_move_cells\":" << sess.last_move_cells_json << ",\"history\":[";
        for (size_t i = 0; i < sess.history.size(); ++i) {
            const auto& h = sess.history[i];
            if (i > 0) oss << ",";
            oss << "{"
                << "\"turn\":" << h.turn << ","
                << "\"player\":" << h.player << ","
                << "\"actor\":\"" << json_escape(h.actor) << "\","
                << "\"word\":\"" << json_escape(h.word) << "\","
                << "\"row\":" << h.row << ","
                << "\"col\":" << h.col << ","
                << "\"dir\":\"" << h.dir << "\","
                << "\"score\":" << h.score << ","
                << "\"p_win_p0\":" << h.p_win_p0 << ","
                << "\"movegen_us\":" << std::setprecision(1) << h.movegen_us << ","
                << "\"eval_us\":" << h.eval_us << ","
                << "\"legal_count\":" << h.legal_count
                << "}";
        }
        oss << "]}";
        return oss.str();
    }

    std::filesystem::path web_path_;
    std::string model_name_;
    int search_threads_{8};
    size_t max_sessions_{64};
    size_t word_count_{0};

    Gaddag gaddag_;
    std::unique_ptr<MoveGenerator> movegen_;
    std::unique_ptr<OnnxValueEvaluator> onnx_eval_;
    GreedyEvaluator greedy_eval_;
    StaticLeaveEvaluator static_eval_;
    SynergyLeaveEvaluator synergy_eval_;
    LeaveMLPEvaluator leave_mlp_eval_;

    SearchLimiter search_limiter_;
    mutable std::mutex sessions_mu_;
    std::unordered_map<std::string, std::shared_ptr<GameSession>> sessions_;

    std::atomic<uint64_t> requests_total_{0};
    std::atomic<uint64_t> ai_moves_total_{0};
    std::atomic<uint64_t> moves_evaluated_total_{0};
    std::atomic<uint64_t> ai_latency_us_sum_{0};
};

// Read a complete HTTP/1.1 request including its full Content-Length body (capped at 256 KB).
std::string read_http_request(int client_fd, bool& too_large) {
    constexpr size_t kMaxHttpBytes = 256 * 1024;
    too_large = false;
    std::string req;
    req.reserve(4096);
    char buf[4096];

    size_t header_end = std::string::npos;
    size_t content_len = 0;

    while (true) {
        const ssize_t n = recv(client_fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        req.append(buf, static_cast<size_t>(n));

        if (header_end == std::string::npos) {
            header_end = req.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                std::string headers_lower = req.substr(0, header_end);
                for (char& ch : headers_lower) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                const size_t cl_pos = headers_lower.find("content-length:");
                if (cl_pos != std::string::npos) {
                    const size_t eol = headers_lower.find("\r\n", cl_pos);
                    const std::string val = headers_lower.substr(cl_pos + 15, eol - (cl_pos + 15));
                    try {
                        content_len = static_cast<size_t>(std::stoul(val));
                    } catch (...) {
                        content_len = 0;
                    }
                    if (content_len > kMaxHttpBytes) {
                        too_large = true;
                        return {};
                    }
                }
            }
        }

        if (header_end != std::string::npos) {
            const size_t body_have = req.size() - (header_end + 4);
            if (body_have >= content_len) break;
        }
        if (req.size() > kMaxHttpBytes) {
            too_large = true;
            return {};
        }
    }
    return req;
}

void write_all(int fd, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
        const ssize_t n = send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::filesystem::path dict_path = "data/enable1.txt";
    std::filesystem::path model_path = std::filesystem::exists("models/value_mlp_v35_int8.onnx")
                                           ? std::filesystem::path("models/value_mlp_v35_int8.onnx")
                                           : std::filesystem::path("models/value_mlp_int8.onnx");
    std::filesystem::path web_path = "web/index.html";
    int search_threads = static_cast<int>(std::min<unsigned>(8u, std::max(1u, std::thread::hardware_concurrency())));
    size_t max_sessions = 64;
    int max_concurrent_searches = 2;
    int http_workers = 8;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--host" && i + 1 < argc) host = argv[++i];
        else if (arg == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
        else if (arg == "--dict" && i + 1 < argc) dict_path = argv[++i];
        else if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "--web" && i + 1 < argc) web_path = argv[++i];
        else if (arg == "--search-threads" && i + 1 < argc) search_threads = std::max(1, std::stoi(argv[++i]));
        else if (arg == "--max-sessions" && i + 1 < argc) max_sessions = static_cast<size_t>(std::max(1, std::stoi(argv[++i])));
        else if (arg == "--max-concurrent-searches" && i + 1 < argc) max_concurrent_searches = std::max(1, std::stoi(argv[++i]));
        else if (arg == "--http-workers" && i + 1 < argc) http_workers = std::clamp(std::stoi(argv[++i]), 1, 32);
        else if (arg == "--help") {
            std::cout << "Usage: scrabble_server [--host 127.0.0.1] [--port 8080] [--dict data/enable1.txt]\n"
                      << "                       [--model models/value_mlp_v35_int8.onnx] [--web web/index.html]\n"
                      << "                       [--search-threads 8] [--max-sessions 64]\n"
                      << "                       [--max-concurrent-searches 2] [--http-workers 8]\n";
            return 0;
        }
    }

    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);
    signal(SIGPIPE, SIG_IGN);

    ScrabbleServer server(dict_path, model_path, web_path, search_threads, max_sessions, max_concurrent_searches);

    const int listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        std::cerr << "Failed to create socket\n";
        return 1;
    }

    int opt = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
        std::cerr << "Invalid host address: " << host << "\n";
        close(listen_fd);
        return 1;
    }

    if (bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::cerr << "Failed to bind " << host << ":" << port << " (" << std::strerror(errno) << ")\n";
        close(listen_fd);
        return 1;
    }

    if (listen(listen_fd, 64) < 0) {
        std::cerr << "Failed to listen\n";
        close(listen_fd);
        return 1;
    }

    std::cout << "scrabble_server listening on http://" << host << ":" << port
              << " (model=" << model_path.filename()
              << ", search_threads=" << search_threads
              << ", max_sessions=" << max_sessions
              << ", max_concurrent_searches=" << max_concurrent_searches
              << ", http_workers=" << http_workers << ")\n"
              << std::flush;

    // Bounded HTTP worker pool so concurrent visitors don't block /healthz or fast moves behind a search
    constexpr size_t kMaxPendingSockets = 64;
    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<int> conn_queue;
    bool stopping = false;

    auto worker_fn = [&]() {
        while (true) {
            int fd = -1;
            {
                std::unique_lock<std::mutex> lk(q_mu);
                q_cv.wait(lk, [&] { return stopping || !conn_queue.empty(); });
                if (stopping && conn_queue.empty()) return;
                fd = conn_queue.front();
                conn_queue.pop_front();
            }
            timeval tv{5, 0};
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

            bool too_large = false;
            const std::string req = read_http_request(fd, too_large);
            if (too_large) {
                write_all(fd, ScrabbleServer::make_response(
                                  413, "application/json", "{\"error\":\"Request body exceeds 256 KB limit\"}"));
            } else if (!req.empty()) {
                const std::string resp = server.handle_http_request(req);
                write_all(fd, resp);
            }
            close(fd);
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(http_workers));
    for (int i = 0; i < http_workers; ++i) {
        workers.emplace_back(worker_fn);
    }

    pollfd pfd{};
    pfd.fd = listen_fd;
    pfd.events = POLLIN;

    while (g_running.load(std::memory_order_relaxed)) {
        const int ready = poll(&pfd, 1, 250);
        if (ready <= 0) continue;

        sockaddr_in client_addr{};
        socklen_t client_len = sizeof(client_addr);
        const int client_fd = accept(listen_fd, reinterpret_cast<sockaddr*>(&client_addr), &client_len);
        if (client_fd < 0) continue;

        bool queued = false;
        {
            std::lock_guard<std::mutex> lk(q_mu);
            if (conn_queue.size() < kMaxPendingSockets) {
                conn_queue.push_back(client_fd);
                queued = true;
            }
        }
        if (queued) {
            q_cv.notify_one();
        } else {
            write_all(client_fd, ScrabbleServer::make_response(
                                     503, "application/json", "{\"error\":\"Server overloaded; try again shortly\"}"));
            close(client_fd);
        }
    }

    {
        std::lock_guard<std::mutex> lk(q_mu);
        stopping = true;
    }
    q_cv.notify_all();
    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }

    close(listen_fd);
    std::cout << "scrabble_server shut down cleanly.\n";
    return 0;
}
