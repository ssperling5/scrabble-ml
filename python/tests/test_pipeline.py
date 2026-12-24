"""Tests for Phase 3 PyTorch pipeline: 286-byte schema parity, features, models, and ONNX export."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

PYTHON_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PYTHON_ROOT))

from scrabble_ml.dataset import load_train_val_datasets, passthrough_collate  # noqa: E402
from scrabble_ml.features import (  # noqa: E402
    BOARD_CHANNELS,
    RECORD_DTYPE,
    SCALAR_DIM,
    extract_board_planes,
    extract_scalar_features,
)
from scrabble_ml.models import HybridBoardNet, ValueMLP  # noqa: E402
from scripts.train import export_and_verify_onnx  # noqa: E402


def _make_synthetic_records(n: int = 32) -> np.ndarray:
    recs = np.zeros(n, dtype=RECORD_DTYPE)
    rng = np.random.default_rng(42)
    recs["board"][:, 7 * 15 + 7] = 1  # 'A' at center
    recs["board"][:, 0] = 0x80 | 5    # played blank 'e' at top-left TW (0, 0)
    recs["leave"][:, 0] = 2           # two A's
    recs["leave"][:, 26] = 1          # one blank
    recs["unseen"][:, :] = 1
    recs["bag_remaining"] = rng.integers(0, 86, size=n, dtype=np.uint8)
    recs["turn"] = rng.integers(0, 30, size=n, dtype=np.uint8)
    recs["won"] = rng.integers(0, 3, size=n, dtype=np.uint8)
    recs["score_diff"] = rng.integers(-100, 100, size=n, dtype=np.int16)
    recs["final_spread"] = rng.integers(-150, 150, size=n, dtype=np.int16)
    return recs


def test_record_dtype_matches_cpp_packed_286_bytes():
    assert RECORD_DTYPE.itemsize == 286


def test_feature_extraction_shapes_and_values():
    recs = _make_synthetic_records(16)
    scalars = extract_scalar_features(recs)
    planes = extract_board_planes(recs)

    assert scalars.shape == (16, SCALAR_DIM)
    assert planes.shape == (16, BOARD_CHANNELS, 15, 15)
    assert np.all(np.isfinite(scalars))
    assert np.all(np.isfinite(planes))

    # Top-left TW (0, 0) is occupied by a blank -> open TW count = 7/8, blank pts = 0, blank vowel 'e' = 1
    assert np.allclose(scalars[:, 61], 7.0 / 8.0)
    assert np.allclose(planes[:, 0, 0, 0], 1.0)  # occupied
    assert np.allclose(planes[:, 1, 0, 0], 0.0)  # played blank scores 0
    assert np.allclose(planes[:, 2, 0, 0], 1.0)  # played blank 'e' is a vowel
    assert np.allclose(planes[:, 4, 0, 0], 0.0)  # TW at (0,0) is no longer open
    assert np.allclose(planes[:, 4, 0, 7], 1.0)  # TW at (0,7) is still open


def test_memmap_dataset_and_models_with_onnx_export(tmp_path: Path):
    bin_path = tmp_path / "sample.bin"
    _make_synthetic_records(40).tofile(bin_path)

    train_ds, val_ds = load_train_val_datasets(bin_path, val_ratio=0.2, include_board=True)
    assert len(train_ds) == 32
    assert len(val_ds) == 8

    loader = torch.utils.data.DataLoader(train_ds, batch_size=8, collate_fn=passthrough_collate)
    batch = next(iter(loader))
    assert batch["scalars"].shape == (8, SCALAR_DIM)
    assert batch["board"].shape == (8, BOARD_CHANNELS, 15, 15)

    # Test Model v1 (MLP) + ONNX parity
    mlp = ValueMLP(hidden_dim=32)
    w1, s1 = mlp(batch["scalars"])
    assert w1.shape == (8,) and s1.shape == (8,)
    assert export_and_verify_onnx(mlp, tmp_path / "mlp.onnx", use_board=False) < 1e-4

    # Test Model v2 (Hybrid CNN+MLP) + ONNX parity
    hybrid = HybridBoardNet(conv_channels=16, mlp_dim=32)
    w2, s2 = hybrid(batch["board"], batch["scalars"])
    assert w2.shape == (8,) and s2.shape == (8,)
    assert export_and_verify_onnx(hybrid, tmp_path / "hybrid.onnx", use_board=True) < 1e-4
