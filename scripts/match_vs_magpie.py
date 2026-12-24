#!/usr/bin/env python3
"""Paired-Duplicate Head-to-Head Match Referee: scrabble-ml vs. MAGPIE / Macondo.

Plays official paired duplicate Scrabble games (identical 100-tile bag deals played twice
with seats swapped) between our C++20 `scrabble-ml` engine (via an ephemeral local
`scrabble_server` instance) and an external **MAGPIE** (`magpie` / `magpie.exe`) or
**Macondo** CLI binary.

Every finished game is exported as a standard `.gcg` transcript in `outputs/matches/`
so you can inspect any game move-by-move in our Web Studio or Woogles/Macondo Analyzer!

Examples:
    # 1. Verify referee + parser + CGP end-to-end (no external binary needed)
    python3 scripts/match_vs_magpie.py --self-test

    # 2. Probe your local MAGPIE binary (Windows .exe via WSL interop or Linux build)
    python3 scripts/match_vs_magpie.py --magpie /mnt/c/Users/ssper/Downloads/magpie/magpie.exe --probe

    # 3. Play 20 paired duplicate games (10 pairs) vs MAGPIE static (HastyBot-level)
    python3 scripts/match_vs_magpie.py \\
        --magpie /mnt/c/Users/ssper/Downloads/magpie/magpie.exe \\
        --magpie-mode static --pairs 10 --plies 3 --samples 16

    # 4. Play 20 paired duplicate games vs MAGPIE sim + endgame (BestBot-level)
    python3 scripts/match_vs_magpie.py \\
        --magpie /mnt/c/Users/ssper/Downloads/magpie/magpie.exe \\
        --magpie-mode sim --sim-seconds 1.0 --pairs 10 --plies 3 --samples 16
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class ParsedMove:
    is_pass: bool = False
    is_exchange: bool = False
    exchange_tiles: str = ""
    row: int = 0
    col: int = 0
    dir: str = "A"  # "A" = Across, "D" = Down
    word: str = ""
    raw_line: str = ""

    def label(self) -> str:
        if self.is_pass:
            return "(PASS)"
        if self.is_exchange:
            return f"(EXCH {self.exchange_tiles})"
        coord = f"{self.row + 1}{chr(ord('A') + self.col)}" if self.dir == "A" else f"{chr(ord('A') + self.col)}{self.row + 1}"
        return f"{coord} {self.word}"


def parse_coord(coord: str) -> tuple[int, int, str] | None:
    """Parse standard Scrabble GCG/MAGPIE coordinates:
      '8H' -> Across: row=7, col=7, dir='A'
      'B6' -> Down:   row=5, col=1, dir='D'
    """
    m_across = re.fullmatch(r"(\d{1,2})([A-Oa-o])", coord)
    if m_across:
        row = int(m_across.group(1)) - 1
        col = ord(m_across.group(2).upper()) - ord("A")
        if 0 <= row < 15 and 0 <= col < 15:
            return row, col, "A"
        return None
    m_down = re.fullmatch(r"([A-Oa-o])(\d{1,2})", coord)
    if m_down:
        col = ord(m_down.group(1).upper()) - ord("A")
        row = int(m_down.group(2)) - 1
        if 0 <= row < 15 and 0 <= col < 15:
            return row, col, "D"
        return None
    return None


def strip_playthrough(word_token: str) -> str:
    """Convert MAGPIE/GCG play-through notation '(YE)NTE' or '(D)E(a)L' -> 'YENTE' / 'DEaL'."""
    return word_token.replace("(", "").replace(")", "")


def parse_magpie_moves(output: str) -> list[ParsedMove]:
    """Parse ranked candidate moves from MAGPIE (`g`, `sim`, `endgame`) or Macondo output.

    Handles:
      '1:   B6 ALLEE       NT     16 25.05'
      '2:   8K (YE)NTE     AELL   24 24.37'
      '9:   5C (D)E(a)L    AELNT  10 19.08'
      '4:   (exch AEELLNT)         0 77.26'
      '1:   (Pass)                 0  0.00'
      '1.   B6 ALLEE ...'  (Macondo style)
    """
    moves: list[ParsedMove] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # Match ranked entry either at start of line ("1: B6 ALLEE ...") or in MAGPIE's
        # side-by-side right column ("┏━━...━━┓  Player 2  0   1:  8D RETINAS ...").
        m_rank = re.search(r"(?:^|\s{2,})(\d+)[:.]\s+(.+)$", line)
        if not m_rank:
            continue
        rest = m_rank.group(2).strip()

        # Pass
        if re.match(r"^\(?pass\)?\b", rest, flags=re.IGNORECASE):
            moves.append(ParsedMove(is_pass=True, raw_line=line))
            continue

        # Exchange: "(exch AEELLNT)" or "exch AEELLNT" or "-AEELLNT"
        m_exch = re.match(r"^\(?exch(?:ange)?\s+([A-Za-z?]+)\)?\b", rest, flags=re.IGNORECASE)
        if not m_exch:
            m_exch = re.match(r"^-([A-Za-z?]+)\b", rest)
        if m_exch:
            tiles = m_exch.group(1).upper()
            moves.append(ParsedMove(is_exchange=True, exchange_tiles=tiles, raw_line=line))
            continue

        # Board placement: "<COORD> <WORD>"
        parts = rest.split()
        if len(parts) >= 2:
            parsed_coord = parse_coord(parts[0])
            if parsed_coord is not None:
                row, col, direction = parsed_coord
                word = strip_playthrough(parts[1])
                if word and re.fullmatch(r"[A-Za-z]+", word):
                    moves.append(
                        ParsedMove(
                            row=row,
                            col=col,
                            dir=direction,
                            word=word,
                            raw_line=line,
                        )
                    )
    return moves


def state_to_cgp(state: dict[str, Any], lexicon: str | None = None) -> str:
    """Serialize `scrabble_server` `/api/state` JSON into standard CGP notation.

    CGP format:
      <15 slash-separated RLE rows> <active_rack>/<opp_rack_if_bag0> <active_score>/<opp_score> <consec_zeros> [lex <LEX>;]
    """
    raw_board = state["board"]
    if len(raw_board) == 225:
        # `scrabble_server` returns a flat 225-element list of "" / "A" / "a"
        board_rows = [raw_board[r * 15 : (r + 1) * 15] for r in range(15)]
    elif len(raw_board) == 15:
        board_rows = [list(row_str) for row_str in raw_board]
    else:
        raise ValueError(f"Unexpected board shape: len={len(raw_board)}")

    rle_rows: list[str] = []
    for row_cells in board_rows:
        out = []
        empties = 0
        for ch in row_cells:
            if not ch or ch == "." or ch == " ":
                empties += 1
            else:
                if empties > 0:
                    out.append(str(empties))
                    empties = 0
                out.append(ch)
        if empties > 0:
            out.append(str(empties))
        rle_rows.append("".join(out))

    cur = int(state["current_player"])
    opp = 1 - cur
    my_rack = state["racks"][cur]
    opp_rack = state["racks"][opp]
    my_score = int(state["scores"][cur])
    opp_score = int(state["scores"][opp])
    consec_zeros = int(state.get("consecutive_passes", 0))
    bag_rem = int(state.get("bag_remaining", 0))

    # Only include opponent rack in CGP when bag == 0 (strictly observable!)
    rack_field = f"{my_rack}/{opp_rack}" if bag_rem == 0 else f"{my_rack}/"
    cgp = f"{'/'.join(rle_rows)} {rack_field} {my_score}/{opp_score} {consec_zeros}"
    if lexicon:
        cgp += f" lex {lexicon};"
    return cgp


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class ScrabbleMLServerClient:
    """Manages an ephemeral `scrabble_server` subprocess and talks to its JSON HTTP API."""

    def __init__(
        self,
        server_bin: Path,
        dict_path: Path,
        model_path: Path,
        search_threads: int = 8,
    ) -> None:
        self.port = find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        cmd = [
            str(server_bin),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--dict", str(dict_path),
            "--model", str(model_path),
            "--web", str(REPO_ROOT / "web" / "index.html"),
            "--search-threads", str(search_threads),
        ]
        self.proc = subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self._wait_ready()

    def _wait_ready(self, timeout: float = 15.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                out = self.proc.stdout.read() if self.proc.stdout else ""
                raise RuntimeError(f"scrabble_server exited early:\n{out}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/healthz", timeout=1.0) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(0.1)
        raise TimeoutError("Timed out waiting for scrabble_server /healthz")

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def _req(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=120.0) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if resp.headers.get("Content-Type", "").startswith("application/json") else raw
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {e.code} on {method} {path}: {body}") from e

    def new_game(self, seed: int) -> dict[str, Any]:
        return self._req("POST", "/api/new_game", {"seed": seed})

    def get_state(self) -> dict[str, Any]:
        return self._req("GET", "/api/state")

    def export_gcg(self) -> str:
        return str(self._req("GET", "/api/export_gcg"))

    def ai_move(self, bot: str, top_m: int, samples: int, plies: int, bayesian: bool) -> dict[str, Any]:
        return self._req(
            "POST",
            "/api/ai_move",
            {
                "bot": bot,
                "top_m": top_m,
                "samples": samples,
                "plies": plies,
                "bayesian": bayesian,
            },
        )

    def play_move(self, move: ParsedMove) -> dict[str, Any]:
        if move.is_pass:
            payload: dict[str, Any] = {"pass": True}
        elif move.is_exchange:
            payload = {"exchange": move.exchange_tiles}
        else:
            payload = {"row": move.row, "col": move.col, "dir": move.dir, "word": move.word}
        return self._req("POST", "/api/play_move", payload)


class ExternalEngineClient:
    """Drives a MAGPIE or Macondo CLI binary per turn via CGP + stdin/stdout."""

    def __init__(
        self,
        binary: Path,
        engine_kind: str = "magpie",
        mode: str = "static",
        lexicon: str = "NWL23",
        sim_seconds: float = 1.0,
        sim_plies: int = 2,
        threads: int = 8,
        cwd: Path | None = None,
        extra_init: list[str] | None = None,
        probe_timeout: float = 180.0,
    ) -> None:
        self.binary = binary
        self.engine_kind = engine_kind
        self.mode = mode
        self.lexicon = lexicon
        self.sim_seconds = sim_seconds
        self.sim_plies = sim_plies
        self.threads = threads
        self.extra_init = extra_init or []
        self.probe_timeout = probe_timeout
        self.cwd = cwd if cwd is not None else (binary.parent if binary.parent.exists() else REPO_ROOT)
        self._proc: subprocess.Popen[str] | None = None
        self._sync_id: int = 0
        self._persistent_ok: bool = False

    def _start_persistent(self) -> bool:
        if self._proc is not None and self._proc.poll() is None:
            return self._persistent_ok
        if self.engine_kind != "magpie":
            return False
        self._proc = subprocess.Popen(
            [str(self.binary)],
            cwd=self.cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert self._proc.stdin is not None and self._proc.stdout is not None
        init_cmds = ["set -mode sync", f"set -ld english -lex {self.lexicon} -threads {self.threads}"] + list(self.extra_init)
        self._sync_id += 1
        token = f"__SCRABBLE_ML_SYNC_{self._sync_id}__"
        self._proc.stdin.write("\n".join(init_cmds + [token]) + "\n")
        self._proc.stdin.flush()
        # Wait for init + sentinel echo (allows one-time RIT table build on first run!)
        deadline = time.monotonic() + self.probe_timeout
        import select
        buf_lines: list[str] = []
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                return False
            r, _, _ = select.select([self._proc.stdout], [], [], 0.25)
            if not r:
                continue
            line = self._proc.stdout.readline()
            if not line:
                return False
            if token in line:
                self._persistent_ok = True
                return True
            buf_lines.append(line)
        self.close()
        return False

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                assert self._proc.stdin is not None
                self._proc.stdin.write("quit\nexit\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=2.0)
            except Exception:
                self._proc.kill()
        self._proc = None
        self._persistent_ok = False

    def _run_persistent(self, commands: list[str], timeout: float = 45.0) -> str | None:
        if not self._start_persistent():
            return None
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        self._sync_id += 1
        token = f"__SCRABBLE_ML_SYNC_{self._sync_id}__"
        self._proc.stdin.write("\n".join(commands + [token]) + "\n")
        self._proc.stdin.flush()
        import select
        deadline = time.monotonic() + timeout
        out_lines: list[str] = []
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                self._persistent_ok = False
                return None
            r, _, _ = select.select([self._proc.stdout], [], [], 0.1)
            if not r:
                continue
            line = self._proc.stdout.readline()
            if not line:
                self._persistent_ok = False
                return None
            if token in line:
                return "".join(out_lines)
            out_lines.append(line)
        self.close()
        return None

    def _run_commands(self, commands: list[str], timeout: float = 45.0) -> str:
        prefix = ["set -mode sync"] if self.engine_kind == "magpie" else []
        script = "\n".join(prefix + commands + ["quit", "exit"]) + "\n"
        try:
            res = subprocess.run(
                [str(self.binary)],
                input=script,
                cwd=self.cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout,
                check=False,
            )
            return res.stdout
        except subprocess.TimeoutExpired as e:
            partial = e.stdout.decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            return f"[TIMEOUT after {timeout:.1f}s]\n{partial}"

    def probe(self) -> tuple[str, list[ParsedMove]]:
        # Standard empty-board CGP with rack AEINRST (MAGPIE rejects trailing `lex ...;` after `cgp`)
        test_cgp = "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0"
        cmds = list(self.extra_init)
        if self.engine_kind == "magpie":
            cmds += [f"set -ld english -lex {self.lexicon} -threads {self.threads}", f"cgp {test_cgp}", "g"]
            if self.mode != "static":
                tlim = max(1, int(round(self.sim_seconds)))
                cmds.append(f"sim -plies {self.sim_plies} -tlim {tlim}")
        else:
            cmds += [f"cgp {test_cgp} lex {self.lexicon};", "generate"]
        out = self._run_commands(cmds, timeout=self.probe_timeout)
        return out, parse_magpie_moves(out)

    def choose_moves(self, state: dict[str, Any]) -> list[ParsedMove]:
        bag_rem = int(state.get("bag_remaining", 0))
        cgp = state_to_cgp(state, lexicon=None if self.engine_kind == "magpie" else self.lexicon)

        if self.engine_kind == "magpie":
            tlim = max(1, int(round(self.sim_seconds)))
            if self.mode == "static":
                turn_cmds = [f"cgp {cgp}", "g"]
            elif self.mode == "full" and bag_rem == 0:
                # Try MAGPIE endgame solver; fall back cleanly to sim if unavailable
                turn_cmds = [f"cgp {cgp}", "endgame"]
            else:
                # MAGPIE `sim` simulates the move list from `g` and auto-stops early on
                # statistical confidence or at `-tlim` seconds.
                turn_cmds = [f"cgp {cgp}", "g", f"sim -plies {self.sim_plies} -tlim {tlim}"]

            tmo = max(30.0, tlim * 10.0 + 25.0)
            out = self._run_persistent(turn_cmds, timeout=tmo)
            if out is None:
                cmds = list(self.extra_init) + [f"set -ld english -lex {self.lexicon} -threads {self.threads}"] + turn_cmds
                out = self._run_commands(cmds, timeout=tmo)
            # Only take the LAST move table printed (e.g. `sim` results after `g`!)
            if self.mode != "static" and "Showing " in out:
                # Split so we parse the final `sim` table, not the preceding `g` table
                last_sim_idx = out.rfind("StEq")
                if last_sim_idx != -1:
                    out = out[last_sim_idx:]
        else:
            cmds = list(self.extra_init) + [f"cgp {cgp}"]
            if self.mode == "static":
                cmds.append("generate")
            elif self.mode == "full" and bag_rem == 0:
                cmds.append("endgame")
            else:
                cmds.append(f"sim -plies {self.sim_plies}")
            out = self._run_commands(cmds, timeout=max(30.0, self.sim_seconds * 10.0 + 20.0))

        if "(error " in out:
            err_lines = [ln.strip() for ln in out.splitlines() if "(error " in ln]
            raise RuntimeError(f"MAGPIE error on CGP `{cgp}`: {' | '.join(err_lines)}")

        moves = parse_magpie_moves(out)
        if not moves and self.engine_kind == "magpie" and self.mode != "static":
            out_g = self._run_persistent([f"cgp {cgp}", "g"], timeout=20.0)
            if out_g is None:
                out_g = self._run_commands(
                    list(self.extra_init) + [f"set -ld english -lex {self.lexicon}", f"cgp {cgp}", "g"],
                    timeout=20.0,
                )
            moves = parse_magpie_moves(out_g)
        return moves


def play_single_match_game(
    srv: ScrabbleMLServerClient,
    ext: ExternalEngineClient | None,
    seed: int,
    ml_seat: int,
    args: argparse.Namespace,
    gcg_out: Path | None,
) -> tuple[int, int, int]:
    """Play one game. Returns (ml_score, opp_score, lex_fallbacks)."""
    state = srv.new_game(seed)
    lex_fallbacks = 0

    while not state.get("game_over", False):
        cur = int(state["current_player"])
        if cur == ml_seat:
            resp = srv.ai_move(
                bot=args.ml_bot,
                top_m=args.top_m,
                samples=args.samples,
                plies=args.plies,
                bayesian=args.bayesian,
            )
            state = resp["state"]
        elif ext is None:
            # Self-test mode: play against internal StaticLeave_v1 / SynergyLeave_v2
            resp = srv.ai_move(
                bot=args.self_test_opp,
                top_m=args.top_m,
                samples=args.samples,
                plies=2,
                bayesian=False,
            )
            state = resp["state"]
        else:
            cands = ext.choose_moves(state)
            played = False
            last_err = ""
            for idx, cand in enumerate(cands):
                try:
                    resp = srv.play_move(cand)
                    state = resp["state"]
                    if idx > 0:
                        lex_fallbacks += 1
                    played = True
                    break
                except RuntimeError as e:
                    last_err = str(e)
                    if not args.allow_lex_fallback:
                        raise RuntimeError(
                            f"External engine played move rejected by our dictionary: {cand.label()}\n"
                            f"  MAGPIE raw line: {cand.raw_line}\n"
                            f"  Our rack/bag:    rack={state['racks'][cur]} bag={state.get('bag_remaining')} cur={cur}\n"
                            f"  Sent CGP:        {state_to_cgp(state, lexicon=None)}\n"
                            f"  Server error:    {last_err}\n"
                            f"Tip: pass matching --dict <wordlist.txt> or --allow-lex-fallback."
                        ) from e
            if not played:
                # Pass if no legal candidate remained
                if last_err:
                    lex_fallbacks += 1
                resp = srv.play_move(ParsedMove(is_pass=True))
                state = resp["state"]

    if gcg_out is not None:
        gcg_out.parent.mkdir(parents=True, exist_ok=True)
        gcg_out.write_text(srv.export_gcg(), encoding="utf-8")

    scores = state["scores"]
    return int(scores[ml_seat]), int(scores[1 - ml_seat]), lex_fallbacks


def run_unit_checks() -> None:
    """Verify coordinate parsing, play-through stripping, move parsing, and CGP encoding."""
    sample_out = """
magpie> g
    ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓   Player 2           0     1:   B6 ALLEE       NT     16 25.05
   1┃＝　　＇　　　＝　　　＇　　＝┃                            2:   8K (YE)NTE     AELL   24 24.37
   2┃　－　　　＂　　　＂　　　－　┃   Unseen: 14 (6v | 8c)     4:   (exch AEELLNT)         0 77.26
  9:   5C (D)E(a)L    AELNT  10 19.08
 10:   A1 (V)ELATE    LN     10 18.91
    ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓   Player 2           0     1:  pass    0  -1000.00
"""
    parsed = parse_magpie_moves(sample_out)
    assert len(parsed) == 6, f"Expected 6 parsed moves, got {len(parsed)}"
    assert (parsed[0].row, parsed[0].col, parsed[0].dir, parsed[0].word) == (5, 1, "D", "ALLEE")
    assert (parsed[1].row, parsed[1].col, parsed[1].dir, parsed[1].word) == (7, 10, "A", "YENTE")
    assert parsed[2].is_exchange and parsed[2].exchange_tiles == "AEELLNT"
    assert (parsed[3].row, parsed[3].col, parsed[3].dir, parsed[3].word) == (4, 2, "A", "DEaL")
    assert (parsed[4].row, parsed[4].col, parsed[4].dir, parsed[4].word) == (0, 0, "D", "VELATE")
    assert parsed[5].is_pass

    fake_flat_board = [""] * 225
    fake_flat_board[7 * 15 + 7] = "C"
    fake_flat_board[7 * 15 + 8] = "A"
    fake_flat_board[7 * 15 + 9] = "T"
    fake_state = {
        "board": fake_flat_board,
        "racks": ["AEINRST", "BDELOPU"],
        "scores": [10, 0],
        "current_player": 1,
        "bag_remaining": 83,
        "consecutive_passes": 0,
    }
    cgp = state_to_cgp(fake_state, lexicon="NWL23")
    assert cgp.startswith("15/15/15/15/15/15/15/7CAT5/15/"), f"Unexpected CGP: {cgp}"
    assert " BDELOPU/ 0/10 0 lex NWL23;" in cgp, f"Unexpected CGP: {cgp}"
    print("[unit checks] Coordinate, play-through, exchange, pass, and CGP checks PASSED.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired duplicate Scrabble match: scrabble-ml vs MAGPIE / Macondo")
    ap.add_argument("--magpie", type=Path, default=None, help="Path to magpie / magpie.exe binary")
    ap.add_argument("--magpie-cwd", type=Path, default=None, help="Working directory containing MAGPIE's ./data folder")
    ap.add_argument("--macondo", type=Path, default=None, help="Path to macondo CLI binary")
    ap.add_argument("--magpie-mode", choices=["static", "sim", "full"], default="static")
    ap.add_argument("--lexicon", type=str, default="NWL23", help="External engine lexicon (e.g. NWL23, TWL06, CSW24)")
    ap.add_argument("--sim-seconds", type=float, default=1.0, help="MAGPIE sim time per move (seconds)")
    ap.add_argument("--sim-plies", type=int, default=2, help="MAGPIE/Macondo sim plies")
    ap.add_argument("--dict", type=Path, default=REPO_ROOT / "data" / "enable1.txt", help="scrabble-ml dictionary path")
    ap.add_argument("--model", type=Path, default=REPO_ROOT / "models" / "value_mlp_v35_int8.onnx")
    ap.add_argument("--ml-bot", type=str, default="search", help="scrabble-ml bot: search, onnx, synergy, leave")
    ap.add_argument("--top-m", type=int, default=8)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--plies", type=int, default=3)
    ap.add_argument("--bayesian", action="store_true", help="Enable Bayesian SIR inside scrabble-ml")
    ap.add_argument("--threads", type=int, default=8, help="Search threads for both engines")
    ap.add_argument("--pairs", type=int, default=10, help="Number of paired duplicate deals (= 2*pairs games)")
    ap.add_argument("--seed", type=int, default=202500, help="Starting bag seed")
    ap.add_argument("--allow-lex-fallback", action="store_true", help="Fallback to next ranked move on wordlist mismatch")
    ap.add_argument("--save-gcg-dir", type=Path, default=REPO_ROOT / "outputs" / "matches")
    ap.add_argument("--probe", action="store_true", help="Verify external engine connection & move parsing")
    ap.add_argument("--self-test", action="store_true", help="Run 2-pair end-to-end referee self-test (no external bin)")
    ap.add_argument("--self-test-opp", type=str, default="synergy")
    args = ap.parse_args()

    run_unit_checks()

    ext: ExternalEngineClient | None = None
    opp_label = args.self_test_opp
    if args.magpie or args.macondo:
        bin_path = args.magpie or args.macondo
        assert bin_path is not None
        kind = "magpie" if args.magpie else "macondo"
        if not bin_path.exists():
            sys.exit(f"ERROR: {kind} binary not found at {bin_path}")
        ext = ExternalEngineClient(
            binary=bin_path,
            engine_kind=kind,
            mode=args.magpie_mode,
            lexicon=args.lexicon,
            sim_seconds=args.sim_seconds,
            sim_plies=args.sim_plies,
            threads=args.threads,
            cwd=args.magpie_cwd,
        )
        opp_label = f"{kind}({args.magpie_mode},{args.lexicon})"

    if args.probe:
        if ext is None:
            sys.exit("ERROR: --probe requires --magpie <path> or --macondo <path>")
        print(f"Probing {opp_label} at {ext.binary} ...")
        raw, moves = ext.probe()
        print("--- Raw Output (first 25 lines) ---")
        for ln in raw.splitlines()[:25]:
            print("  " + ln)
        print(f"--- Parsed {len(moves)} moves ---")
        for i, m in enumerate(moves[:5], 1):
            print(f"  #{i}: {m.label()}   [{m.raw_line}]")
        if not moves:
            sys.exit("Probe failed: zero moves parsed! Check --lexicon or binary flags.")
        print("Probe SUCCEEDED!")
        return

    if not args.self_test and ext is None:
        sys.exit("Specify --magpie <path>, --macondo <path>, or --self-test.")

    pairs = 2 if args.self_test else args.pairs
    server_bin = REPO_ROOT / "cpp" / "build" / "scrabble_server"
    if not server_bin.exists():
        sys.exit(f"ERROR: {server_bin} not built. Run `cmake --build cpp/build`.")

    run_dir = args.save_gcg_dir / f"match_{int(time.time())}"
    print(
        f"\n=== Paired Duplicate Match: scrabble-ml({args.ml_bot}, {args.plies}ply, M={args.top_m}, K={args.samples}) "
        f"vs {opp_label} ({pairs * 2} games) ==="
    )

    srv = ScrabbleMLServerClient(server_bin, args.dict, args.model, search_threads=args.threads)
    try:
        wins = losses = ties = 0
        tot_ml = tot_opp = tot_fallbacks = 0
        t0 = time.monotonic()

        for p in range(pairs):
            seed = args.seed + p
            for g_idx, ml_seat in enumerate((0, 1), 1):
                gcg_path = run_dir / f"pair_{p:03d}_g{g_idx}_seed{seed}.gcg"
                ml_sc, opp_sc, fb = play_single_match_game(srv, ext, seed, ml_seat, args, gcg_path)
                tot_ml += ml_sc
                tot_opp += opp_sc
                tot_fallbacks += fb
                if ml_sc > opp_sc:
                    wins += 1
                    tag = "W"
                elif ml_sc < opp_sc:
                    losses += 1
                    tag = "L"
                else:
                    ties += 1
                    tag = "T"

                n_done = wins + losses + ties
                wr = (wins + 0.5 * ties) / n_done
                clamped = min(max(wr, 0.001), 0.999)
                elo = -400.0 * math.log10(1.0 / clamped - 1.0)
                print(
                    f"  Pair {p + 1:2d}/{pairs} G{g_idx} (ML={'P0' if ml_seat == 0 else 'P1'}, seed={seed}): "
                    f"ML {ml_sc:3d} - {opp_sc:3d} {opp_label} [{tag}] | "
                    f"Cum: {wins}W-{losses}L-{ties}T ({wr * 100:5.1f}%, {elo:+6.1f} Elo)"
                    + (f" [lex_fb={fb}]" if fb else ""),
                    flush=True,
                )

        elapsed = time.monotonic() - t0
        n_games = wins + losses + ties
        wr = (wins + 0.5 * ties) / n_games
        clamped = min(max(wr, 0.001), 0.999)
        elo = -400.0 * math.log10(1.0 / clamped - 1.0)
        print("\n=== Final Match Summary ===")
        print(f"  Record:         {wins} W - {losses} L - {ties} T ({wr * 100:.2f}%, est. Elo: {elo:+.1f})")
        print(f"  Avg Score:      {tot_ml / n_games:.2f} vs {tot_opp / n_games:.2f} (spread {(tot_ml - tot_opp) / n_games:+.2f})")
        if tot_fallbacks:
            print(f"  Lex fallbacks:  {tot_fallbacks} moves (consider matching --dict to {args.lexicon})")
        print(f"  Saved .gcg dir: {run_dir}")
        print(f"  Elapsed:        {elapsed:.1f} s")
    finally:
        if ext is not None:
            ext.close()
        srv.close()


if __name__ == "__main__":
    main()
