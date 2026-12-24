# `scrabble-ml` — Architecture, Progress & Benchmark Log

> **Project Overview:** A Staff-level **C++20 + PyTorch** Scrabble AI engine and serving system (targeting ML Systems, AI Infra, and Quant engineering roles). Built and benchmarked natively on WSL 2 (AlmaLinux 9, Ryzen 7 7700X 16T with AVX-512 VNNI, NVIDIA RTX 5060 Ti 16 GB VRAM CUDA 12.8).

---

## Hardware & Environment
- **OS:** WSL 2 — **AlmaLinux 9** (`gcc-c++`, `cmake`, `ninja-build`, `gdb`, ONNX Runtime C++ API)
- **CPU:** AMD Ryzen 7 7700X (8C/16T, AVX-512 VNNI)
- **GPU:** NVIDIA GeForce RTX 5060 Ti (16 GB VRAM, Blackwell `sm_120`) — PyTorch CUDA 12.8 (`cu128`) in `python/.venv`
- **Lexicons:** Public-domain **ENABLE1** (`data/enable1.txt`, `168,551` words, 2–15 letters) & **NWL2023 / NSWL2023** (`data/nwl2023.txt`, `195,747` words)
- **Test Status:** **49/49 GoogleTests** (`0.55 s`) + **5/5 Pytest** (`1.99 s`, including bit-for-bit C++ ↔ Python ONNX parity on both 62-dim and 74-dim models)

---

## Completed Phases & Verified Benchmarks

### Phase 0 — Workstation & Repo Scaffold ✅
- `cpp/CMakeLists.txt` (C++20, `-O3 -march=native`, GoogleTest v1.15.2 via `FetchContent`, ONNX Runtime C++ linkage)
- `scripts/setup_wsl.sh` (automated AlmaLinux 9 / Ubuntu setup, ENABLE1, PyTorch CUDA 12.8)

### Phase 1 — C++20 Core Engine & GADDAG Move Generator ✅
- `cpp/include/scrabble/types.hpp` — 1-byte `Tile` (`uint8_t` with `0x80` played-blank bitmask), `constexpr` 15×15 bonus grid, zero-allocation `Rack` & 24-byte `Move`
- `cpp/include/scrabble/board.hpp`, `src/board.cpp` — flat 225-byte `Board`, exact Scrabble scoring (DL/TL/DW/TW, blanks, cross-words, +50 bingo), `transposed()` trick for Down moves
- `cpp/include/scrabble/gaddag.hpp`, `src/gaddag.cpp` — contiguous flat-array Gordon GADDAG with 26-bit `terminal_mask`
- `cpp/include/scrabble/movegen.hpp`, `src/movegen.cpp` — `compute_cross_checks` + `RowGen` left/right GADDAG traversal with `prev_anchor` zero-duplicate guarantee
- **Verified Benchmark (`scrabble_bench`):**
  - `ENABLE1`: **168,551 words** → **2,994,431 GADDAG nodes** in **556.6 ms**; `1,089` opening moves (`AEINRST`) in **279.8 µs/call** (**~3.9M scored moves/sec** single-threaded)
  - `NWL2023` (`data/nwl2023.txt`): **195,747 words** → **3.47M GADDAG nodes** in **831 ms** (**~4.18M moves/sec**)

### Phase 2 — Multithreaded Self-Play, Static Leave Baseline & Tournament Harness ✅
- `cpp/include/scrabble/game.hpp`, `src/game.cpp` — deterministic 100-tile `TileBag`, `GameState`, exact observable `unseen_counts` (`bag + opponent rack`), official endgame scoring
- `cpp/include/scrabble/evaluator.hpp`, `src/evaluator.cpp` — `GreedyEvaluator` (`v0`) and `StaticLeaveEvaluator` (`v1`)
- `cpp/include/scrabble/dataset.hpp` — packed **286-byte** `PositionRecord` (`static_assert`-verified, directly `np.memmap`-able in PyTorch)
- `cpp/benchmarks/scrabble_sim.cpp` — multithreaded paired-duplicate tournament runner & binary self-play generator
- **Verified Baseline (1,000 paired games):** `StaticLeave_v1` vs `Greedy_v0` = **`64.35%`** (`+103 Elo`)

### Phase 3 — PyTorch GPU Value Networks & Counterfactual Probing ✅
- `python/scrabble_ml/features.py`, `dataset.py`, `models.py` — zero-copy `np.memmap` dataset with **contiguous game-level train/val split** (zero same-game leakage) and dual-head (`P(win)` BCE + `final_spread` Huber) `ValueMLP` (`281k` params) & `HybridBoardNet` (`434k` params)
- `python/scripts/train.py`, `probe_mlp.py` — `AdamW`, cosine LR, `bf16` AMP on RTX 5060 Ti, calibration plots (`docs/assets/phase3_mlp_training.png`), counterfactual tile-equity & bag-counting probes
- **Emergent Strategy Verified:** Learned tempo (`42.7%` tied after move), pro-grade tile equities (`? +28.2`, `S +10.2`, ..., `Q -10.9`), and hidden-bag card counting (`Q` with 3 unseen `U`s vs 0 unseen `U`s = `5.0 pt` gap)

### Phase 4 — C++ ONNX Runtime Batched Inference & INT8 Quantization ✅
- `cpp/include/scrabble/features.hpp`, `src/features.cpp` & `cpp/include/scrabble/onnx_evaluator.hpp`, `src/onnx_evaluator.cpp` — single batched `[M, D]` ONNX forward pass scoring all legal candidate moves per turn
- `python/tests/test_cpp_parity.py` & `cpp/tests/test_features.cpp`, `test_onnx.cpp` — verified `< 1e-5` parity between C++ and Python ONNX Runtime
- `python/scripts/quantize_and_bench.py` & `cpp/benchmarks/bench_inference.cpp` — dynamic INT8 quantization (`~4×` smaller footprint, ~303 KB) with negligible Elo delta

### Phase 5 — Imperfect-Information 2/3-Ply Search ✅
- `cpp/include/scrabble/search_evaluator.hpp`, `src/search_evaluator.cpp` & `cpp/benchmarks/bench_search.cpp`
- Prunes to top-`M` candidates via `OnnxValueEvaluator`, samples `K` determinized opponent racks from `unseen_counts` in parallel across CPU threads, and runs 2-ply / 3-ply lookahead maximizing expected `P(Win)`
- Published Elo-vs-Latency Pareto curve (`docs/assets/phase5_elo_vs_latency.png`, `python/scripts/plot_phase5_pareto.py`)

### Phase 6 — Playable Web UI, `.gcg` Analyzer & Linux Serving ✅
- `cpp/apps/scrabble_server.cpp` & `web/index.html` — dark-mode interactive web UI supporting Human vs. AI, AI vs. AI, Top-N Move Inspector with hover preview, Win-Probability timeline, `.gcg` Explorer with lossless What-If branching, manual move evaluation search, and forced-draw stacking
- `deploy/Dockerfile` & `deploy/scrabble-ml.service` — containerized & hardened `systemd` serving configs

### Phases 7–9 — Exact Endgame Solver, Bayesian SIR & Learned Leave Models ✅
- **Exact Endgame (`bag == 0`):** `cpp/include/scrabble/endgame_solver.hpp`, `src/endgame_solver.cpp`, `cpp/tests/test_endgame.cpp` — perfect-information depth-8 αβ search with transposition table and move ordering
- **SynergyLeave & Zero-Dep C++ LeaveMLP:** `python/scripts/fit_synergy_leave.py` → `cpp/include/scrabble/synergy_leave_tables.hpp` and `python/scripts/train_leave_mlp.py` → `cpp/include/scrabble/leave_mlp_weights.hpp` (`LeaveMLP_v3`)
- **Bayesian Opponent Rack Inference:** `cpp/include/scrabble/bayesian_inference.hpp`, `src/bayesian_inference.cpp`, `cpp/tests/test_bayesian.cpp` — Sequential Importance Resampling (SIR) over unseen racks conditioned on opponent's prior play, surfaced in the UI as a live per-letter posterior heatmap

### Phase 10 — Cumulative Sequential Halving Pre-Endgame & LPT Work-Stealing ✅
- **Pre-Endgame (`1 ≤ bag ≤ 7`) in `search_evaluator.cpp`:** Replaced static quotas (which missed `VELATE` and `ALL` on Richards–Johnson Ply 21) with **Cumulative Sequential Halving**: `all (up to 512) @ 8 worlds → 120 @ +12 (20 cum) → 44 @ +24 (44 cum) → 14 (+ forced) @ 128 fresh worlds + embedded αβ` with a single shared Bayesian SIR pass (`~794–847 ms` on 8T). Verified across 6 independent seeds on Richards–Johnson Ply 21 (`ALLEE`, `VELATE`, `ANELE` hit Top 5 on 6/6 seeds, `EATEN` on 5/6; `SearchTest.ThreeStagePreEndgameScreensAllMovesDeterministicallyWithForcedCandidates`).
- **LPT `(ci, k)` Work-Stealing in `search_evaluator.cpp`:** Flattened 2/3-ply search parallelism to per-`(candidate, world)` slots with blank-holding leaves dispatched first. On a 2-blank midgame rack (`AEEHN??`, `4,916` moves, 3-ply `M=8, K=16`): **`3,532 ms` (1T) → `473.55 ms` (8T)** (**`7.46×` speedup / `93%` parallel efficiency**) with exact 1T vs 8T determinism.
- **Bayesian Midgame Ablation (500 paired games vs `Greedy_v0`, 2-ply `M=8, K=8`):**
  - `SearchRaw`: `67.50%` (`+127.0 Elo`, `+15.77` spread)
  - `SearchV4Uniform` (+ PEG + αβ Endgame, uniform midgame): **`70.30%` (`+149.7 Elo`, `+36.69` spread)**
  - `SearchV4Bayes` (whole-game Bayes): `63.30%` (`+94.7 Elo`, `+26.13` spread) — diagnosed midgame `pool=32` particle degeneracy + opponent-model mismatch vs greedy opponents.

### Phase 11 — Overnight AlphaZero Self-Play, 165k Replay Buffer & `ValueMLP_v3.5` (74-dim) ✅
- **Overnight Tactical Self-Play (`scripts/overnight_selfplay.sh`):** Generated **`65,000` `SearchV4Uniform (2-ply M=8, K=8)` games** (`5h 43m`, `3.15 g/s`, **`1,666,620` positions**, `data/selfplay_search_v4_65000.bin`).
- **Replay Buffer Discovery:** Pure `SearchV4` self-play caused on-policy survivorship collapse (`AEIOU` flipped positive because `SearchV4` exchanges bad racks; `LeaveMLP_v4` regressed to `39.1%` vs `SynergyLeave_v2`, so `LeaveMLP_v3` was preserved). Blending `selfplay_exch_100k.bin + selfplay_search_v4_65000.bin` into a **`165,000`-game (`3,875,020`-position) Replay Buffer** (`data/replay_buffer_165k.bin`) resolved survivorship bias completely.
- **74-Dim Tactical Feature Upgrade (`[62..73]`):** Added 12 $O(1)$ features (`open_dw`, `open_tl`, `hot_tw`, `hot_dw`, `board_occupancy`, `leave_unique_nonblanks`, `leave_duplicates`, `leave_q_no_u`, `leave_vc_imbalance`, `unseen_vowel_ratio`, `is_pre_endgame`, `is_empty_bag`) with auto-dim (`62` vs `74`) ONNX detection in `OnnxValueEvaluator`.
- **`ValueMLP_v3.5` Training & Promotion:** Best Ep 14 `val_loss = 0.5491`, **`val_acc = 79.40%`**, quantized to **`302.8 KB`** (`models/value_mlp_v35_int8.onnx`), promoted as default in `scrabble_server.cpp`.
- **Verified Paired Duplicate Benchmarks (`ValueMLP_v3.5` INT8):**
  - 1-ply vs `Greedy_v0` (1,000g): **`69.80%`** (`696–300–4`, **`+145.5 Elo`**, `105 g/s`, `+29.1 Elo` over `v2`)
  - 1-ply vs `ValueMLP_v2` (1,000g): **`53.20%`** (`529–465–6`, **`+22.3 Elo`**, `+10.65 pts/game`)
  - 1-ply vs `SynergyLeave_v2` (1,000g): **`52.00%`** (`518–478–4`, **`+13.9 Elo`**)
  - 1-ply vs `StaticLeave_v1` (1,000g): **`51.90%`** (`517–479–4`, **`+13.2 Elo`**)
  - `SearchV4Uniform(v3.5)` vs `SearchV4Uniform(v2)` (500g): **`55.10%`** (`275–224–1`, **`+35.6 Elo`**, `+16.11 pts/game`)
  - `SearchV4Uniform(v3.5)` vs `Greedy_v0` (500g): **`69.70%`** (`348–151–1`, **`+144.7 Elo`**, **`+45.23` spread**)
  - `SearchV4Uniform(v3.5)` vs `StaticLeave_v1` (500g): **`54.00%`** (`269–229–2`, **`+27.9 Elo`**)

### Phase 12 — External Engine Validation (MAGPIE & Macondo), `NWL2023` & Direct Rack Editor ✅
- **Richards–Johnson Ply 21 Exhaustive 21-Draw Proof:** Exhaustive evaluation over all $\binom{7}{5} = 21$ draws for `ALLEE (5,1) D`: `21/21` (`100%`) vs realistic no-peek `SearchV4`, and via exact depth-8 αβ vs omniscient opponent: **`18.5/21` (`88.1%`)** with exact refutations `AE` (`NUT → -8`), `AN` (`GOUT +5 → -1` via `DETRAINS` 9× triple-triple col 14 + `RANDIES` col 0 double-lane fork), and `AC` (`DUaD → 0` tie). `-EELLT` scored `187–19–4` (`90.0%`) across `210` `SearchV4` games.
- **Macondo-Compliant `.gcg` Export (`cpp/src/gcg.cpp`, `cpp/tests/test_gcg.cpp`):** Standard `.` play-through notation, non-empty `#player1`/`#player2` headers, `#lexicon NWL23`, `#game-type classic`, and exact non-double-counted endgame bonus/deduction lines.
- **`NWL2023` Lexicon & Direct Rack Editor (`gaddag.cpp`, `scrabble_server.cpp`, `web/index.html`):** First-token parsing for NASPA `WORD <definition>` files (`195,747` words); added 100-tile-conserving `POST /api/set_rack` endpoint + inline `✎ Edit` UI rack editors for both players.
- **Paired Duplicate External Referee (`scripts/match_vs_magpie.py`):** Pure-stdlib persistent-session CGP/GCG harness interfacing `scrabble_server` with Linux MAGPIE (`/usr/local/bin/magpie`) and exporting `.gcg` archives (`outputs/matches/`).
- **Verified External Engine Benchmarks (`Search_v4` 3-ply `M=8, K=16`, `ValueMLP_v3.5` INT8):**
  - **Macondo v1.0.8 Game Analyzer (self-play `.gcg`):** **`2,138`** (`0.9` mistake index, `9/12` best) / **`2,050`** (`1.5` mistake index), **`0` large mistakes**, `4/4` bingos (`docs/assets/macondo_analyzer_2138.png`).
  - **Live Exhibition vs. Macondo (`NWL23`):** **`504 – 402` Win**.
  - **vs. MAGPIE Static (`HastyBot`-level, 20 paired `NWL23` games):** **`11 W – 9 L`** (`55.0%`, `+35 Elo`).
  - **vs. MAGPIE Full (2-ply Sim + Exact Endgame, 20 paired `NWL23` games):** **`10 W – 10 L`** (`50.0%`).
  - **vs. MAGPIE Full (2-ply Sim + Exact Endgame, 20 paired `ENABLE1` games, zero fallbacks via `NWL98.kwg`):** **`10 W – 10 L`** (`50.0%`).
  - **vs. MAGPIE Full (2-ply Sim + Exact Endgame, 100 paired `ENABLE1` games, zero fallbacks, `outputs/matches/match_1798082688`):** **`50 W – 50 L – 0 T` (`50.00%`, `0.0 Elo`, avg `404.61` vs `418.36`, `-13.75` spread)** — **`70–70` (`50.0%`) across all 140 paired games!**
