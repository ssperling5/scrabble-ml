"""End-to-end bit-for-bit parity test between Python and C++ feature extraction + ONNX inference."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

from scrabble_ml.features import RECORD_DTYPE, SCALAR_DIM, extract_scalar_features

REPO_ROOT = Path(__file__).resolve().parents[2]
CPP_BENCH_BIN = REPO_ROOT / "cpp" / "build" / "scrabble_bench_onnx"
MODEL_PATH = REPO_ROOT / "models" / "value_mlp.onnx"
DATA_PATH = REPO_ROOT / "data" / "selfplay_v1.bin"


@pytest.mark.skipif(
    not (CPP_BENCH_BIN.exists() and MODEL_PATH.exists() and DATA_PATH.exists()),
    reason="Requires built C++ scrabble_bench_onnx, models/value_mlp.onnx, and data/selfplay_v1.bin",
)
def test_cpp_python_feature_and_onnx_parity(tmp_path: Path) -> None:
    count = 512
    feats_out = tmp_path / "cpp_feats.bin"
    preds_out = tmp_path / "cpp_preds.bin"

    subprocess.run(
        [
            str(CPP_BENCH_BIN),
            "--model",
            str(MODEL_PATH),
            "--dump-parity",
            str(DATA_PATH),
            str(count),
            str(feats_out),
            str(preds_out),
        ],
        check=True,
        cwd=REPO_ROOT,
    )

    records = np.memmap(DATA_PATH, dtype=RECORD_DTYPE, mode="r")[:count]
    py_feats = extract_scalar_features(records)

    sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    model_dim = int(sess.get_inputs()[0].shape[1])
    py_win, py_spread = sess.run(None, {"scalars": py_feats[:, :model_dim]})
    py_preds = np.stack([py_win, py_spread], axis=1)

    cpp_feats = np.fromfile(feats_out, dtype=np.float32).reshape(count, SCALAR_DIM)
    cpp_preds = np.fromfile(preds_out, dtype=np.float32).reshape(count, 2)

    max_feat_diff = float(np.max(np.abs(py_feats - cpp_feats)))
    max_pred_diff = float(np.max(np.abs(py_preds - cpp_preds)))

    assert max_feat_diff < 1e-6, f"Feature parity failed: max_diff={max_feat_diff:.3e}"
    assert max_pred_diff < 1e-5, f"ONNX inference parity failed: max_diff={max_pred_diff:.3e}"


MODEL_V35_PATH = REPO_ROOT / "models" / "value_mlp_v35.onnx"


@pytest.mark.skipif(
    not (CPP_BENCH_BIN.exists() and MODEL_V35_PATH.exists() and DATA_PATH.exists()),
    reason="Requires built C++ scrabble_bench_onnx, models/value_mlp_v35.onnx, and data/selfplay_v1.bin",
)
def test_cpp_python_v35_74dim_onnx_parity(tmp_path: Path) -> None:
    count = 512
    feats_out = tmp_path / "cpp_feats_v35.bin"
    preds_out = tmp_path / "cpp_preds_v35.bin"

    subprocess.run(
        [
            str(CPP_BENCH_BIN),
            "--model",
            str(MODEL_V35_PATH),
            "--dump-parity",
            str(DATA_PATH),
            str(count),
            str(feats_out),
            str(preds_out),
        ],
        check=True,
        cwd=REPO_ROOT,
    )

    records = np.memmap(DATA_PATH, dtype=RECORD_DTYPE, mode="r")[:count]
    py_feats = extract_scalar_features(records)

    sess = ort.InferenceSession(str(MODEL_V35_PATH), providers=["CPUExecutionProvider"])
    py_win, py_spread = sess.run(None, {"scalars": py_feats})
    py_preds = np.stack([py_win, py_spread], axis=1)

    cpp_feats = np.fromfile(feats_out, dtype=np.float32).reshape(count, SCALAR_DIM)
    cpp_preds = np.fromfile(preds_out, dtype=np.float32).reshape(count, 2)

    assert float(np.max(np.abs(py_feats - cpp_feats))) < 1e-6
    assert float(np.max(np.abs(py_preds - cpp_preds))) < 1e-5
