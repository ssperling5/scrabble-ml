"""Counterfactual probe of our trained ValueMLP (`models/value_mlp.onnx`).

Instead of trying to read individual hidden neurons (which encode distributed
representations), we hold a mid-game Scrabble state fixed and vary one input at a
time to read out the exact tile values, synergies, and game-state curves the
neural network learned purely from 20,000 self-play games!

Run (inside WSL venv):
    python python/scripts/probe_mlp.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

PYTHON_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PYTHON_ROOT.parent
sys.path.insert(0, str(PYTHON_ROOT))

from scrabble_ml.features import (  # noqa: E402
    INITIAL_TILE_COUNTS,
    RECORD_DTYPE,
    extract_scalar_features,
)

# Our hand-coded StaticLeaveEvaluator table from cpp/src/evaluator.cpp for comparison
HAND_TUNED_LEAVE = {
    "?": 24.0, "S": 8.0, "Z": 5.0, "X": 3.5, "E": 2.0, "R": 1.5,
    "A": 1.0, "H": 1.0, "N": 0.5, "T": 0.5, "C": -0.5, "D": -0.5,
    "I": -0.5, "L": -0.5, "M": -0.5, "K": -1.0, "P": -1.0, "O": -1.5,
    "Y": -1.5, "F": -2.0, "J": -2.0, "B": -2.5, "G": -2.5, "U": -3.5,
    "W": -3.5, "V": -5.5, "Q": -8.5,
}


def make_record(
    leave_str: str = "",
    score_diff: int = 0,
    bag_remaining: int = 50,
    turn: int = 10,
    unseen_override: dict[str, int] | None = None,
) -> np.ndarray:
    rec = np.zeros(1, dtype=RECORD_DTYPE)

    # Approximate mid-game unseen distribution proportional to initial counts
    scale = (bag_remaining + 7) / 100.0
    unseen = np.maximum(0, np.round(INITIAL_TILE_COUNTS * scale)).astype(np.uint8)
    if unseen_override:
        for ch, val in unseen_override.items():
            idx = 26 if ch == "?" else (ord(ch.upper()) - ord("A"))
            unseen[idx] = val

    for ch in leave_str:
        idx = 26 if ch == "?" else (ord(ch.upper()) - ord("A"))
        rec["leave"][0, idx] += 1

    rec["unseen"][0] = unseen
    rec["score_diff"][0] = score_diff
    rec["bag_remaining"][0] = bag_remaining
    rec["turn"][0] = turn
    return rec


def query(sess: ort.InferenceSession, recs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    batch = np.concatenate(recs, axis=0)
    feats = extract_scalar_features(batch)
    win_logit, spread_pred = sess.run(None, {"scalars": feats})
    probs = 1.0 / (1.0 + np.exp(-win_logit))
    return probs, spread_pred * 100.0


def main() -> None:
    onnx_path = REPO_ROOT / "models" / "value_mlp.onnx"
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    # 1. Single-tile leave equity vs empty leave (at score_diff=0, mid-game bag=50)
    base_prob, base_spread = query(sess, [make_record("")])
    tiles = ["?", "S", "Z", "X", "E", "R", "A", "T", "N", "I", "O", "U", "W", "V", "Q"]
    probs, spreads = query(sess, [make_record(t) for t in tiles])

    print("=== 1. Learned Single-Tile Leave Value (Mid-game, score_diff=0, bag=50) ===")
    print(f"Baseline empty leave -> P(win)={base_prob[0]*100:5.1f}%, spread={base_spread[0]:+6.1f} pts\n")
    print(f"  {'Tile':>4s} | {'NN delta spread':>15s} | {'NN P(win)':>9s} | {'Hand-tuned (v1)':>15s}")
    print("  " + "-" * 54)
    rows = []
    for t, p, s in zip(tiles, probs, spreads):
        rows.append((float(s - base_spread[0]), t, float(p), HAND_TUNED_LEAVE[t]))
    for delta_s, t, p, ht in sorted(rows, reverse=True):
        print(f"  {t:>4s} | {delta_s:+11.1f} pts | {p*100:8.1f}% | {ht:+11.1f} pts")

    # 2. Context-dependent synergies (things StaticLeave CANNOT see!)
    print("\n=== 2. Synergies & Hidden-Bag Awareness ===")
    scenarios = [
        ("Balanced leave 'AEINR'", make_record("AEINR")),
        ("All vowels     'AEIOU'", make_record("AEIOU")),
        ("All consonants 'BCDFG'", make_record("BCDFG")),
        ("Duplicate clog 'EEEEE'", make_record("EEEEE")),
        ("Q with U on rack  'QU'", make_record("QU")),
        ("Q alone (3 U's unseen)", make_record("Q", unseen_override={"U": 3})),
        ("Q alone (0 U's unseen)", make_record("Q", unseen_override={"U": 0})),
        ("Blank + S         '?S'", make_record("?S")),
    ]
    p2, s2 = query(sess, [r for _, r in scenarios])
    for (label, _), p, s in zip(scenarios, p2, s2):
        print(f"  {label:<24s} -> P(win)={p*100:5.1f}% | spread={s:+6.1f} pts")

    # 3. Game phase: How much is a +50 pt lead worth early vs late?
    print("\n=== 3. Value of a +50 Point Lead Across Game Phases ===")
    phases = [
        ("Early game (bag=75, turn=3)",  make_record("AEIN", score_diff=50, bag_remaining=75, turn=3)),
        ("Mid game   (bag=40, turn=12)", make_record("AEIN", score_diff=50, bag_remaining=40, turn=12)),
        ("Late game  (bag=10, turn=22)", make_record("AEIN", score_diff=50, bag_remaining=10, turn=22)),
        ("Endgame    (bag=0,  turn=26)", make_record("AEIN", score_diff=50, bag_remaining=0,  turn=26)),
    ]
    p3, s3 = query(sess, [r for _, r in phases])
    for (label, _), p, s in zip(phases, p3, s3):
        print(f"  {label:<30s} -> P(win)={p*100:5.1f}% | spread={s:+6.1f} pts")


if __name__ == "__main__":
    main()
