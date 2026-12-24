# scrabble-ml

**Live Playable Demo & Analyzer:** **[tile-engine.dev](https://tile-engine.dev)** *(C++20 + ONNX Runtime INT8 on Fly.io — ~50 ms midgame, ~1 s pre-endgame, ~100 ms exact αβ endgame)*

A high-performance **C++20 + PyTorch** Scrabble AI engine featuring a **GADDAG** move generator (`~4M` moves/sec), GPU-trained neural win-probability networks deployed via **C++ ONNX Runtime (INT8)**, **3-ply imperfect-information search** with **Cumulative Sequential Halving pre-endgame**, **exact αβ endgame solving**, **Bayesian SIR opponent rack inference**, and an interactive web analysis suite (`.gcg` explorer, What-If forking, live rack editor).

> **Headline External Validation:** Against **MAGPIE** (one of the strongest open-source C Scrabble engines, running 2-ply simulation + exact endgame), **`scrabble-ml` (`Search_v4` 3-ply + `ValueMLP_v3.5` INT8) achieved `70 W – 70 L` (`50.0%`, `0.0 Elo`) across 140 paired duplicate games** (including **`50–50`** in a 100-game zero-fallback `ENABLE1` match), beat **MAGPIE Static (`HastyBot`-level) `11–9` (`+35 Elo`)**, and earned **`2,138` / `2,050`** estimated tournament ratings (`0` large mistakes) in **Macondo's Game Analyzer**.

---

## 1. External Engine Validation (vs. MAGPIE & Macondo)

All head-to-head matches were run via our paired-duplicate CGP/GCG referee ([scripts/match_vs_magpie.py](scripts/match_vs_magpie.py)) where both engines play identical tile bag orders from both seat 1 and seat 2 (`Search_v4`: 3-ply `M=8, K=16`, `models/value_mlp_v35_int8.onnx`).

| Benchmark / Opponent | Lexicon | Format | Record | Win % / Rating | Notes |
|---|---|---|---|---|---|
| **MAGPIE Full** (2-ply Sim + Exact Endgame) | `ENABLE1` | 100 paired games | **50 W – 50 L – 0 T** | **50.00% (`0.0 Elo`)** | Zero lexicon fallbacks; avg `404.6` vs `418.4` (`-13.8` spread) |
| **MAGPIE Full** (2-ply Sim + Exact Endgame) | `ENABLE1` | 20 paired games | **10 W – 10 L – 0 T** | **50.00% (`0.0 Elo`)** | Zero lexicon fallbacks |
| **MAGPIE Full** (2-ply Sim + Exact Endgame) | `NWL23` | 20 paired games | **10 W – 10 L – 0 T** | **50.00% (`0.0 Elo`)** | Combined vs. MAGPIE Full: **`70–70` (`50.0%`) over 140 games** |
| **MAGPIE Static** (`HastyBot`-level) | `NWL23` | 20 paired games | **11 W – 9 L – 0 T** | **55.00% (`+35 Elo`)** | Static equity + leaves baseline |
| **Macondo v1.0.8 Game Analyzer** | `NWL23` | Self-play `.gcg` | **0 large mistakes** | **2,138 / 2,050** | `0.9` / `1.5` mistake index; `9/12` best moves; `4/4` bingos |
| **Live Exhibition vs. Macondo** | `NWL23` | Single game | **1 W – 0 L** | **504 – 402** | Found `FLANERI(E) +86`, `DEXTrIN(S) +112` |

*Why does `scrabble-ml` tie MAGPIE Full `50–50` despite a `-13.8` pt average spread?* `scrabble-ml` optimizes **win probability `P(Win)`** directly across its neural value head, defensive board-control features (`hot_tw`, `hot_dw`), pre-endgame sequential halving, and endgame αβ — trading unnecessary point margin when ahead for lower-variance winning lines, whereas MAGPIE maximizes expected spread/equity.

![Macondo Game Analyzer Rating scrabble-ml at 2,138 / 2,050](docs/assets/macondo_analyzer_2138.png)

---

## 2. Internal Progression & Self-Play Benchmarks

Trained on a **165,000-game (`3,875,020`-position) AlphaZero-style replay buffer** (`100k` exploratory exchange-enabled games + `65k` overnight `SearchV4Uniform` tactical self-play games) on an NVIDIA RTX 5060 Ti (`bf16` AMP). Blending exploratory and tactical self-play cured on-policy survivorship collapse (where pure `SearchV4` data flipped rare bad leaves like `AEIOU` positive).

### Neural Value Network (`ValueMLP_v3.5` INT8 — 74-dim Tactical Features)
- **Validation (`387.5k` held-out positions, contiguous game split):** Best Ep 14 `val_loss = 0.5491`, **Val Win Accuracy `79.40%`**, quantized to **`302.8 KB`** (`models/value_mlp_v35_int8.onnx`).
- **74-dim Feature Vector (`cpp/src/features.cpp` ↔ `python/scrabble_ml/features.py`, bit-for-bit verified):**
  - `[0..61]`: Score differential, bag count, rack/leave counts, unseen tile counts, tempo, and open premium counts.
  - `[62..73]` (`v3.5` tactical upgrade, all $O(1)$): `open_dw`, `open_tl`, **`hot_tw`** (open TW with occupied tile ≤ 2 squares away), **`hot_dw`**, `board_occupancy`, `leave_unique_nonblanks`, `leave_duplicates`, `leave_q_no_u`, `leave_vc_imbalance`, `unseen_vowel_ratio`, `is_pre_endgame`, `is_empty_bag`.

### Paired Duplicate Tournament Results (Internal Ladder)

| Matchup | Games | Record (W–L–T) | Win Rate | Est. Elo | Avg Spread |
|---|---:|---|---:|---:|---:|
| `StaticLeave_v1` vs `Greedy_v0` | 1,000 | — | 64.35% | `+103.0` | — |
| `ValueMLP_v3.5` (1-ply INT8) vs `Greedy_v0` | 1,000 | 696 – 300 – 4 | **69.80%** | **`+145.5`** | — (`105 g/s`) |
| `ValueMLP_v3.5` (1-ply INT8) vs `ValueMLP_v2` (62-dim) | 1,000 | 529 – 465 – 6 | **53.20%** | **`+22.3`** | `+10.65` |
| `ValueMLP_v3.5` (1-ply INT8) vs `SynergyLeave_v2` | 1,000 | 518 – 478 – 4 | **52.00%** | **`+13.9`** | — |
| `ValueMLP_v3.5` (1-ply INT8) vs `StaticLeave_v1` | 1,000 | 517 – 479 – 4 | **51.90%** | **`+13.2`** | — |
| `SearchV4Uniform(v3.5)` vs `SearchV4Uniform(v2)` (2-ply `M=8, K=8`) | 500 | 275 – 224 – 1 | **55.10%** | **`+35.6`** | **`+16.11`** |
| `SearchV4Uniform(v3.5)` vs `Greedy_v0` (2-ply `M=8, K=8`) | 500 | 348 – 151 – 1 | **69.70%** | **`+144.7`** | **`+45.23`** |
| `SearchV4Uniform(v3.5)` vs `StaticLeave_v1` (2-ply `M=8, K=8`) | 500 | 269 – 229 – 2 | **54.00%** | **`+27.9`** | — |

<details>
<summary>Training Calibration & Search Elo-vs-Latency Pareto Plots</summary>

![ValueMLP Training & Calibration Curve](docs/assets/phase3_mlp_training.png)
![Search Elo vs. Latency Pareto Frontier](docs/assets/phase5_elo_vs_latency.png)

</details>

---

## 3. System Architecture & Engineering Highlights

| Subsystem | Implementation | Key Engineering Details |
|---|---|---|
| **Core & GADDAG MoveGen** | [`gaddag.cpp`](cpp/src/gaddag.cpp), [`movegen.cpp`](cpp/src/movegen.cpp), [`board.cpp`](cpp/src/board.cpp) | Flat-array Gordon GADDAG with 26-bit `terminal_mask`, `transposed()` Down generation, 1-byte tiles (`0x80` blank bit). Loads `ENABLE1` (`168,551` words → `2.99M` nodes, `557 ms`, **`3.9M` moves/s**) and `NWL2023` (`195,747` words → `3.47M` nodes, `831 ms`, **`4.18M` moves/s**). |
| **Batched ONNX Inference** | [`onnx_evaluator.cpp`](cpp/src/onnx_evaluator.cpp), [`features.cpp`](cpp/src/features.cpp) | Single batched `[M, D]` ONNX Runtime forward pass per turn, auto-detecting `62`-dim (`v2`/`v3`) vs `74`-dim (`v3.5`) models. Dynamic INT8 quantization shrinks footprint to `302.8 KB`. |
| **LPT Multithreaded Search** | [`search_evaluator.cpp`](cpp/src/search_evaluator.cpp) | Flattened `(candidate, world)` work-stealing pool dispatching blank-holding leaves first (Longest-Processing-Time-first). On a 2-blank midgame rack (`4,916` moves, 3-ply `M=8, K=16`): **`3,532 ms` (1T) → `473.6 ms` (8T)** (`7.46×` speedup / `93%` parallel efficiency) with exact 1T vs 8T bit-for-bit determinism. |
| **Pre-Endgame Engine (`1 ≤ bag ≤ 7`)** | [`search_evaluator.cpp`](cpp/src/search_evaluator.cpp) | **Cumulative Sequential Halving**: screens up to `512` moves `@ 8w → 120 @ 20w → 44 @ 44w → 14 (+ forced) @ 128 fresh worlds + embedded exact αβ` (`~800 ms` on 8T). Matches Macondo's `#1` (`ALLEE`) and Top-5 (`VELATE`, `ANELE`, `EATEN`) on Nigel Richards vs. Mike Johnson Ply 21. |
| **Exact Endgame Solver (`bag == 0`)** | [`endgame_solver.cpp`](cpp/src/endgame_solver.cpp) | Perfect-information depth-8 αβ search with transposition table, move ordering, and exact go-out / 6-pass scoring. |
| **Bayesian Opponent Inference** | [`bayesian_inference.cpp`](cpp/src/bayesian_inference.cpp), [`leave_mlp_weights.hpp`](cpp/include/scrabble/leave_mlp_weights.hpp) | Sequential Importance Resampling (SIR) over unseen racks conditioned on opponent's prior play using zero-dependency C++ `LeaveMLP_v3` + `SynergyLeave_v2` tables. |
| **Web Analyzer & Serving** | [`scrabble_server.cpp`](cpp/apps/scrabble_server.cpp), [`web/index.html`](web/index.html), [`gcg.cpp`](cpp/src/gcg.cpp) | Interactive dark-mode UI: Human vs. AI, AI vs. AI, Macondo-compliant `.gcg` import/export, lossless What-If branching, manual move evaluation search, inline Rack Editor (`POST /api/set_rack`), Bayesian rack-read heatmap, and [`Dockerfile`](deploy/Dockerfile) + [`scrabble-ml.service`](deploy/scrabble-ml.service). |

---

## 4. Quick Start (Linux / WSL 2)

### 1. Build & Verify Test Suites
```bash
# Configure & build C++20 engine (Release, -O3 -march=native, ONNX Runtime)
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build

# Run C++ GoogleTest suite (49/49 tests: board, gaddag, movegen, game, features, onnx, search, endgame, bayesian, gcg)
ctest --test-dir cpp/build --output-on-failure

# Run Python parity tests (5/5 tests: bit-for-bit C++ <-> Python ONNX parity on 62-dim & 74-dim models)
python/.venv/bin/pytest python/tests/
```

### 2. Launch the Interactive Web UI & Analyzer
```bash
# Default (ENABLE1 + models/value_mlp_v35_int8.onnx on http://localhost:8080)
./cpp/build/scrabble_server

# Or run with NWL2023 lexicon
./cpp/build/scrabble_server --dict data/nwl2023.txt --model models/value_mlp_v35_int8.onnx --port 8080
```

### 3. Run Benchmarks, Self-Play & Training
```bash
# MoveGen throughput benchmark
./cpp/build/scrabble_bench data/enable1.txt

# Paired duplicate tournament (C++ multi-threaded)
./cpp/build/scrabble_sim tournament data/enable1.txt 500 8 search_v4_uniform_v35 greedy

# Overnight tactical self-play + replay buffer training
bash scripts/overnight_selfplay.sh
python/.venv/bin/python python/scripts/train.py \
  --data data/replay_buffer_165k.bin --model mlp \
  --out-pt models/value_mlp_v35.pt --out-onnx models/value_mlp_v35.onnx

# Head-to-head paired duplicate match vs. MAGPIE
python3 scripts/match_vs_magpie.py \
  --magpie /usr/local/bin/magpie \
  --magpie-cwd /home/scott/magpie-0.2.0-linux-x64/ \
  --dict data/enable1.txt --lexicon NWL98 \
  --magpie-mode full --sim-seconds 1 --pairs 50 --plies 3 --samples 16
```

---

## 5. Project History & Roadmap

All major engineering phases (`0–12`) are complete and documented in full detail in [docs/PLAN_AND_STATUS.md](docs/PLAN_AND_STATUS.md):

- [x] **Phase 0–1:** C++20 15×15 Board, flat-array GADDAG (`~4M` moves/sec), GoogleTest suite & `Greedy_v0`
- [x] **Phase 2:** Multithreaded paired-duplicate tournament harness, `StaticLeave_v1` (`+103 Elo`), packed 286-byte `PositionRecord`
- [x] **Phase 3:** PyTorch GPU `ValueMLP` & `HybridBoardNet`, counterfactual probing (`probe_mlp.py`), calibration analysis
- [x] **Phase 4:** C++ ONNX Runtime batched inference, bit-for-bit C++ ↔ Python parity, INT8 quantization (`302.8 KB`)
- [x] **Phase 5:** Imperfect-information 2/3-ply Monte Carlo lookahead & Elo-vs-Latency Pareto curve
- [x] **Phase 6:** Interactive Web UI (`scrabble_server`), `.gcg` Explorer, Dockerfile & hardened `systemd` unit
- [x] **Phase 7–9:** Exact αβ Endgame Solver (`bag == 0`), Bayesian SIR Opponent Rack Inference, `SynergyLeave_v2` & zero-dep C++ `LeaveMLP_v3`
- [x] **Phase 10:** Cumulative Sequential Halving Pre-Endgame (`1 ≤ bag ≤ 7`), LPT `(ci, k)` work-stealing (`7.46×` on 8T), UI move-search evaluator
- [x] **Phase 11:** Overnight 65k `SearchV4` self-play → 165k (`3.87M` pos) Replay Buffer + 74-dim tactical features → **`ValueMLP_v3.5` INT8** (`+35.6 Elo` in search)
- [x] **Phase 12:** External Engine Validation vs. **MAGPIE (`70–70` over 140 games)** & **Macondo (`2,138`/`2,050`)**, Macondo `.gcg` compliance, `NWL2023` support & Direct Rack Editor
