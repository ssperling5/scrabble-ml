#include "scrabble/gcg.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <stdexcept>

namespace scrabble {

namespace {

std::string trim(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

// Parse GCG coordinate like "8D" (Across: row=7, col=3) or "D8" (Down: row=7, col=3).
bool parse_gcg_coord(std::string_view tok, int& row, int& col, Direction& dir) noexcept {
    if (tok.size() < 2 || tok.size() > 3) return false;

    if (std::isdigit(static_cast<unsigned char>(tok[0]))) {
        // Across: digits followed by 1 letter A..O
        const char col_ch = static_cast<char>(std::toupper(static_cast<unsigned char>(tok.back())));
        if (col_ch < 'A' || col_ch > 'O') return false;
        int r_num = 0;
        for (size_t i = 0; i + 1 < tok.size(); ++i) {
            if (!std::isdigit(static_cast<unsigned char>(tok[i]))) return false;
            r_num = r_num * 10 + (tok[i] - '0');
        }
        if (r_num < 1 || r_num > kBoardSize) return false;
        row = r_num - 1;
        col = col_ch - 'A';
        dir = Direction::Across;
        return true;
    }

    // Down: 1 letter A..O followed by digits
    const char col_ch = static_cast<char>(std::toupper(static_cast<unsigned char>(tok[0])));
    if (col_ch < 'A' || col_ch > 'O') return false;
    int r_num = 0;
    for (size_t i = 1; i < tok.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(tok[i]))) return false;
        r_num = r_num * 10 + (tok[i] - '0');
    }
    if (r_num < 1 || r_num > kBoardSize) return false;
    row = r_num - 1;
    col = col_ch - 'A';
    dir = Direction::Down;
    return true;
}

// Compute remaining bag counts = 100 initial tiles - board tiles - rack0 - rack1.
std::array<uint8_t, kAlphabetSize + 1> compute_remaining_bag_counts(
    const Board& board,
    const Rack& r0,
    const Rack& r1) noexcept {
    auto counts = kInitialTileCounts;

    auto dec = [&](size_t idx) {
        if (idx <= kBlankIndex && counts[idx] > 0) --counts[idx];
    };

    const auto& cells = board.cells();
    for (Tile t : cells) {
        if (is_empty(t)) continue;
        if (is_blank_tile(t)) dec(kBlankIndex);
        else dec(static_cast<size_t>(tile_letter_idx(t)));
    }
    for (size_t i = 0; i <= kBlankIndex; ++i) {
        for (uint8_t k = 0; k < r0.counts[i]; ++k) dec(i);
        for (uint8_t k = 0; k < r1.counts[i]; ++k) dec(i);
    }
    return counts;
}

struct RawEvent {
    int player{0};
    Rack rack{};
    bool has_rack{false};
    std::string token1;
    std::string token2;
    int delta_score{0};
    int cum_score{0};
};

}  // namespace

std::string format_gcg_coord(int row, int col, Direction dir) {
    const char col_ch = static_cast<char>('A' + std::clamp(col, 0, kBoardSize - 1));
    const std::string row_str = std::to_string(std::clamp(row, 0, kBoardSize - 1) + 1);
    if (dir == Direction::Down) {
        return std::string(1, col_ch) + row_str;
    }
    return row_str + col_ch;
}

std::string format_gcg_word(const Board& board_before, const Move& move) {
    if (move.is_pass) return "-";
    if (move.is_exchange) return "-" + move.exchange_tiles_string();

    // Standard Poslfit / Macondo / Woogles GCG play-through notation uses '.' for
    // already-on-board tiles (e.g. "C.t", "CL.PEATE", ".OH", "W...").
    std::string out;
    out.reserve(move.word_len);
    const int dr = (move.dir == Direction::Down) ? 1 : 0;
    const int dc = (move.dir == Direction::Across) ? 1 : 0;

    for (uint8_t i = 0; i < move.word_len; ++i) {
        const int r = static_cast<int>(move.row) + static_cast<int>(i) * dr;
        const int c = static_cast<int>(move.col) + static_cast<int>(i) * dc;
        if (!is_empty(board_before.at(r, c))) {
            out.push_back('.');
        } else {
            out.push_back(tile_to_char(move.tiles[i]));
        }
    }
    return out;
}

GcgGame parse_gcg(std::string_view gcg_text, uint64_t bag_seed) {
    GcgGame game;
    bool saw_p1 = false;
    bool saw_p2 = false;
    std::vector<RawEvent> raw_events;

    std::istringstream iss{std::string(gcg_text)};
    std::string line;
    while (std::getline(iss, line)) {
        line = trim(line);
        if (line.empty()) continue;

        if (line[0] == '#') {
            std::istringstream ls(line);
            std::string tag;
            ls >> tag;
            if (tag == "#player1") {
                std::string nick;
                ls >> nick;
                std::string rest;
                std::getline(ls, rest);
                rest = trim(rest);
                if (!nick.empty()) {
                    game.player_nicks[0] = nick;
                    game.player_names[0] = rest.empty() ? nick : rest;
                    saw_p1 = true;
                }
            } else if (tag == "#player2") {
                std::string nick;
                ls >> nick;
                std::string rest;
                std::getline(ls, rest);
                rest = trim(rest);
                if (!nick.empty()) {
                    game.player_nicks[1] = nick;
                    game.player_names[1] = rest.empty() ? nick : rest;
                    saw_p2 = true;
                }
            }
            continue;
        }

        if (line[0] != '>') continue;

        // Parse ">Nick: <rest>"
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        const std::string nick = trim(line.substr(1, colon - 1));
        const std::string rest = trim(line.substr(colon + 1));

        int player = -1;
        if (saw_p1 && nick == game.player_nicks[0]) player = 0;
        else if (saw_p2 && nick == game.player_nicks[1]) player = 1;
        else if (!saw_p1) {
            game.player_nicks[0] = nick;
            game.player_names[0] = nick;
            saw_p1 = true;
            player = 0;
        } else if (!saw_p2) {
            game.player_nicks[1] = nick;
            game.player_names[1] = nick;
            saw_p2 = true;
            player = 1;
        } else {
            // Fallback match by display name or alternate turn
            player = (nick == game.player_names[0]) ? 0 : 1;
        }

        std::vector<std::string> toks;
        {
            std::istringstream ts(rest);
            std::string tok;
            while (ts >> tok) toks.push_back(tok);
        }
        if (toks.size() < 3) continue;

        // Handle endgame rack bonus lines where rack may be empty: ">Nick: (QZ) +40 420"
        RawEvent ev;
        ev.player = player;

        // Last two tokens are delta_score and cum_score
        try {
            ev.cum_score = std::stoi(toks[toks.size() - 1]);
            ev.delta_score = std::stoi(toks[toks.size() - 2]);
        } catch (...) {
            continue;
        }

        const size_t n_pre = toks.size() - 2;
        if (n_pre == 1) {
            // No rack token (e.g., ">Alice: (QZ) +40 420" or ">Alice: (challenge) +5 105")
            ev.has_rack = false;
            ev.token1 = toks[0];
        } else if (n_pre == 2) {
            // Rack + single event token ("-", "-QUV", "--", "(QZ)", "(time)")
            ev.has_rack = true;
            ev.rack = Rack::from_string(toks[0]);
            ev.token1 = toks[1];
        } else {
            // Rack + coord + word ("AEHINNP", "8D", "PINNAE")
            ev.has_rack = true;
            ev.rack = Rack::from_string(toks[0]);
            ev.token1 = toks[1];
            ev.token2 = toks[2];
        }
        raw_events.push_back(std::move(ev));
    }

    if (raw_events.empty()) {
        throw std::invalid_argument("No valid GCG move lines found.");
    }

    // Helper: peek ahead from event index `start` to find `target_player`'s next known rack.
    auto find_next_rack = [&](size_t start, int target_player, const Rack& fallback) -> Rack {
        for (size_t i = start; i < raw_events.size(); ++i) {
            if (raw_events[i].player == target_player && raw_events[i].has_rack) {
                return raw_events[i].rack;
            }
        }
        return fallback;
    };

    // Build initial Turn 0 state using the first known racks for both players!
    GameState cur(bag_seed);
    cur.board = Board{};
    cur.scores = {0, 0};
    cur.turn = 0;
    cur.consecutive_passes = 0;
    cur.game_over = false;
    cur.current_player = raw_events[0].player;
    cur.racks[0] = find_next_rack(0, 0, Rack{});
    cur.racks[1] = find_next_rack(0, 1, Rack{});
    cur.bag = TileBag::from_counts(compute_remaining_bag_counts(cur.board, cur.racks[0], cur.racks[1]), bag_seed);

    game.states.push_back(cur);

    for (size_t idx = 0; idx < raw_events.size(); ++idx) {
        const RawEvent& ev = raw_events[idx];

        // Phony withdrawn ("--"): rewind previous turn!
        if (ev.token1 == "--") {
            if (!game.turns.empty() && game.states.size() > 1) {
                game.turns.pop_back();
                game.states.pop_back();
                cur = game.states.back();
            }
            continue;
        }

        // Challenge bonus, time penalty, or endgame unplayed-rack bonus: "(...)"
        if (!ev.token1.empty() && ev.token1.front() == '(') {
            cur.scores[static_cast<size_t>(ev.player)] = ev.cum_score;
            if (ev.token1 != "(challenge)" && ev.token1 != "(time)") {
                cur.game_over = true;
            }
            if (!game.states.empty()) {
                game.states.back() = cur;
            }
            continue;
        }

        // Regular turn event: word play, exchange, or pass
        cur.current_player = ev.player;
        if (ev.has_rack) {
            cur.racks[static_cast<size_t>(ev.player)] = ev.rack;
        }
        // Keep opponent's rack aligned with their next known rack from the GCG transcript
        const int opp = 1 - ev.player;
        const Rack opp_next = find_next_rack(idx + 1, opp, cur.racks[static_cast<size_t>(opp)]);
        cur.racks[static_cast<size_t>(opp)] = opp_next;
        cur.bag = TileBag::from_counts(
            compute_remaining_bag_counts(cur.board, cur.racks[0], cur.racks[1]),
            bag_seed + static_cast<uint64_t>(idx));
        // Update the pre-move snapshot so inspecting ply `turn` shows the exact GCG racks!
        if (!game.states.empty()) {
            game.states.back() = cur;
        }

        const Board board_before = cur.board;
        const Rack rack_before = cur.racks[static_cast<size_t>(ev.player)];
        Move m{};

        if (ev.token1 == "-") {
            m = Move::pass();
            ++cur.consecutive_passes;
        } else if (ev.token1.size() >= 2 && ev.token1[0] == '-') {
            m = Move::exchange_from_string(std::string_view(ev.token1).substr(1));
            ++cur.consecutive_passes;
        } else {
            int r = 0, c = 0;
            Direction dir = Direction::Across;
            if (!parse_gcg_coord(ev.token1, r, c, dir)) {
                throw std::invalid_argument("Invalid GCG coordinate: '" + ev.token1 + "'");
            }
            if (ev.token2.empty()) {
                throw std::invalid_argument("Missing GCG word for coordinate '" + ev.token1 + "'");
            }

            // Strip parentheses and resolve '.' to existing board tiles
            std::string cleaned;
            cleaned.reserve(ev.token2.size());
            for (char ch : ev.token2) {
                if (ch == '(' || ch == ')') continue;
                cleaned.push_back(ch);
            }
            if (cleaned.empty() || cleaned.size() > static_cast<size_t>(kBoardSize)) {
                throw std::invalid_argument("Invalid GCG word length: '" + ev.token2 + "'");
            }

            m.row = static_cast<uint8_t>(r);
            m.col = static_cast<uint8_t>(c);
            m.dir = dir;
            m.word_len = static_cast<uint8_t>(cleaned.size());

            const int dr = (dir == Direction::Down) ? 1 : 0;
            const int dc = (dir == Direction::Across) ? 1 : 0;
            uint8_t placed_cnt = 0;

            for (size_t i = 0; i < cleaned.size(); ++i) {
                const int rr = r + static_cast<int>(i) * dr;
                const int cc = c + static_cast<int>(i) * dc;
                if (!Board::in_bounds(rr, cc)) {
                    throw std::invalid_argument("GCG move out of bounds: '" + ev.token1 + " " + ev.token2 + "'");
                }
                const Tile existing = cur.board.at(rr, cc);
                if (!is_empty(existing)) {
                    m.tiles[i] = existing;
                } else {
                    const char ch = cleaned[i];
                    if (ch == '.') {
                        throw std::invalid_argument("GCG '.' on empty square in '" + ev.token2 + "'");
                    }
                    const Tile t = tile_from_char(ch);
                    if (is_empty(t)) {
                        throw std::invalid_argument("Invalid tile character in GCG word: '" + ev.token2 + "'");
                    }
                    m.tiles[i] = t;
                    ++placed_cnt;
                }
            }
            m.tiles_placed = placed_cnt;
            m.score = static_cast<int16_t>(cur.board.score_move(m));
            cur.board.apply_move(m);
            cur.consecutive_passes = 0;
        }

        // Compute leave, update scores & refill rack to the player's next known GCG rack
        const Rack leave = [&]() {
            Rack lv = rack_before;
            if (m.is_exchange) {
                for (uint8_t i = 0; i < m.word_len; ++i) lv.remove(m.tiles[i]);
            } else if (!m.is_pass) {
                const int dr = (m.dir == Direction::Down) ? 1 : 0;
                const int dc = (m.dir == Direction::Across) ? 1 : 0;
                for (uint8_t i = 0; i < m.word_len; ++i) {
                    const int rr = static_cast<int>(m.row) + static_cast<int>(i) * dr;
                    const int cc = static_cast<int>(m.col) + static_cast<int>(i) * dc;
                    if (is_empty(board_before.at(rr, cc))) {
                        const Tile t = m.tiles[i];
                        lv.remove(is_blank_tile(t) ? kBlankIndex : tile_letter_idx(t));
                    }
                }
            }
            return lv;
        }();

        const int turn_num = cur.turn;
        const int bag_before_turn = cur.bag.remaining();
        const int score_diff_before_turn =
            cur.scores[static_cast<size_t>(ev.player)] - cur.scores[static_cast<size_t>(opp)];
        cur.scores[static_cast<size_t>(ev.player)] = ev.cum_score;
        cur.racks[static_cast<size_t>(ev.player)] = find_next_rack(idx + 1, ev.player, leave);
        const int drawn_turn = m.is_exchange
                                   ? static_cast<int>(m.word_len)
                                   : std::max(0, static_cast<int>(cur.racks[static_cast<size_t>(ev.player)].total) -
                                                     static_cast<int>(leave.total));
        cur.last_move_by[static_cast<size_t>(ev.player)] = {
            true,
            board_before,
            m,
            bag_before_turn,
            drawn_turn,
            score_diff_before_turn,
        };
        cur.bag = TileBag::from_counts(
            compute_remaining_bag_counts(cur.board, cur.racks[0], cur.racks[1]),
            bag_seed + static_cast<uint64_t>(idx + 100));
        ++cur.turn;
        cur.current_player = opp;

        if (cur.racks[static_cast<size_t>(ev.player)].empty() && cur.bag.empty()) {
            cur.game_over = true;
        } else if (cur.consecutive_passes >= 6) {
            cur.game_over = true;
        }

        game.turns.push_back({
            turn_num,
            ev.player,
            rack_before,
            m,
            ev.delta_score,
            ev.cum_score,
            board_before,
        });
        game.states.push_back(cur);
    }

    return game;
}

std::string export_gcg(
    const std::array<std::string, 2>& player_nicks,
    const std::array<std::string, 2>& player_names,
    const std::vector<GcgTurnRecord>& turns,
    const GameState& final_state) {
    const std::array<std::string, 2> nicks = {
        player_nicks[0].empty() ? "Player_1" : player_nicks[0],
        player_nicks[1].empty() ? "Player_2" : player_nicks[1],
    };
    const std::array<std::string, 2> names = {
        player_names[0].empty() ? "Player 1" : player_names[0],
        player_names[1].empty() ? "Player 2" : player_names[1],
    };

    std::ostringstream oss;
    oss << "#character-encoding UTF-8\n";
    oss << "#description Created with scrabble-ml\n";
    oss << "#lexicon NWL23\n";
    oss << "#game-type classic\n";
    oss << "#player1 " << nicks[0] << " " << names[0] << "\n";
    oss << "#player2 " << nicks[1] << " " << names[1] << "\n";

    // Track exact move-by-move cumulative scores so the final go-out line NEVER
    // pre-includes the endgame unplayed-rack bonus (Macondo requires the bonus on its own line!).
    std::array<int, 2> running_score = {0, 0};
    for (const auto& t : turns) {
        const size_t p = static_cast<size_t>(t.player);
        const std::string& nick = nicks[p];
        running_score[p] += t.points;
        oss << ">" << nick << ": " << t.rack_before.to_string() << " ";
        if (t.move.is_pass) {
            oss << "- +0 " << running_score[p] << "\n";
        } else if (t.move.is_exchange) {
            oss << "-" << t.move.exchange_tiles_string() << " +0 " << running_score[p] << "\n";
        } else {
            oss << format_gcg_coord(t.move.row, t.move.col, t.move.dir) << " "
                << format_gcg_word(t.board_before, t.move) << " "
                << (t.points >= 0 ? "+" : "") << t.points << " " << running_score[p] << "\n";
        }
    }

    // Append standard endgame rack bonus/deduction lines matching Macondo/Poslfit GCG spec
    if (final_state.game_over && !turns.empty()) {
        bool went_out = false;
        for (int p = 0; p < 2; ++p) {
            if (final_state.racks[static_cast<size_t>(p)].empty() && final_state.bag.empty()) {
                went_out = true;
                const int opp = 1 - p;
                const Rack& opp_rack = final_state.racks[static_cast<size_t>(opp)];
                if (!opp_rack.empty()) {
                    const int bonus = 2 * rack_point_sum(opp_rack);
                    const int final_sc = running_score[static_cast<size_t>(p)] + bonus;
                    oss << ">" << nicks[static_cast<size_t>(p)] << ": ("
                        << opp_rack.to_string() << ") +" << bonus << " "
                        << final_sc << "\n";
                }
                break;
            }
        }
        if (!went_out) {
            // Game ended on 6 consecutive zero-score turns: deduct each player's remaining rack
            for (int p = 0; p < 2; ++p) {
                const Rack& rk = final_state.racks[static_cast<size_t>(p)];
                if (!rk.empty()) {
                    const int pen = rack_point_sum(rk);
                    const int final_sc = running_score[static_cast<size_t>(p)] - pen;
                    oss << ">" << nicks[static_cast<size_t>(p)] << ": ("
                        << rk.to_string() << ") -" << pen << " "
                        << final_sc << "\n";
                }
            }
        }
    }

    return oss.str();
}

}  // namespace scrabble
