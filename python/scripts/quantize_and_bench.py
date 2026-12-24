"""Quantize `value_mlp.onnx` to INT8 (dynamic & static QDQ) and benchmark Python runtimes.

Compares:
  1. Model size (KB) & validation quality (Val Win Acc, BCE, Spread MAE, max diff vs FP32)
  2. Python PyTorch CPU vs PyTorch CUDA (RTX 5060 Ti) vs Python ORT FP32 vs Python ORT INT8
     across realistic Scrabble move-batch sizes (B = 1, 64, 256, 512, 1024).

Usage:
    python python/scripts/quantize_and_bench.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
import torch

PYTHON_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PYTHON_ROOT.parent
sys.path.insert(0, str(PYTHON_ROOT))

from scrabble_ml.dataset import load_train_val_datasets  # noqa: E402
from scrabble_ml.features import RECORD_DTYPE, SCALAR_DIM, extract_scalar_features  # noqa: E402
from scrabble_ml.models import ValueMLP  # noqa: E402


class ScrabbleCalibrationReader(CalibrationDataReader):
    """Feeds real Scrabble scalar feature batches for Static INT8 activation calibration."""

    def __init__(self, features: np.ndarray, batch_size: int = 128) -> None:
        self._batches = [
            {"scalars": features[i : i + batch_size]}
            for i in range(0, len(features), batch_size)
        ]
        self._iter = iter(self._batches)

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = iter(self._batches)


def evaluate_onnx_on_val(
    model_path: Path,
    val_feats: np.ndarray,
    val_wins: np.ndarray,
    val_spreads: np.ndarray,
    ref_win_logits: np.ndarray | None = None,
) -> tuple[dict[str, float], np.ndarray]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])

    batch_size = 4096
    win_logits = []
    spread_preds = []
    for i in range(0, len(val_feats), batch_size):
        wl, sp = sess.run(None, {"scalars": val_feats[i : i + batch_size]})
        win_logits.append(wl)
        spread_preds.append(sp)

    wl = np.concatenate(win_logits)
    sp = np.concatenate(spread_preds)

    probs = 1.0 / (1.0 + np.exp(-np.clip(wl, -30.0, 30.0)))
    eps = 1e-7
    bce = float(-np.mean(val_wins * np.log(probs + eps) + (1.0 - val_wins) * np.log(1.0 - probs + eps)))
    acc = float(np.mean((probs >= 0.5) == (val_wins >= 0.5)))
    mae = float(np.mean(np.abs((sp - val_spreads) * 100.0)))

    metrics = {
        "size_kb": model_path.stat().st_size / 1024.0,
        "val_acc": acc * 100.0,
        "val_bce": bce,
        "spread_mae": mae,
    }
    if ref_win_logits is not None:
        metrics["mean_logit_err"] = float(np.mean(np.abs(wl - ref_win_logits)))
        metrics["max_logit_err"] = float(np.max(np.abs(wl - ref_win_logits)))
    else:
        metrics["mean_logit_err"] = 0.0
        metrics["max_logit_err"] = 0.0

    return metrics, wl


def latency_percentiles(fn, iters: int = 200, warmup: int = 20) -> tuple[float, float, float, float]:
    for _ in range(warmup):
        fn()
    samples = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        t0 = time.perf_counter()
        fn()
        samples[i] = (time.perf_counter() - t0) * 1e6
    return (
        float(np.mean(samples)),
        float(np.percentile(samples, 50)),
        float(np.percentile(samples, 95)),
        float(np.percentile(samples, 99)),
    )


def main() -> None:
    fp32_path = REPO_ROOT / "models" / "value_mlp.onnx"
    pt_path = REPO_ROOT / "models" / "value_mlp.pt"
    dyn_int8_path = REPO_ROOT / "models" / "value_mlp_int8.onnx"
    stat_int8_path = REPO_ROOT / "models" / "value_mlp_int8_static.onnx"
    data_exch = REPO_ROOT / "data" / "selfplay_exch_100k.bin"
    data_100k = REPO_ROOT / "data" / "selfplay_100k.bin"
    data_path = data_exch if data_exch.exists() else (data_100k if data_100k.exists() else (REPO_ROOT / "data" / "selfplay_v1.bin"))

    print("=== [1/3] Quantizing value_mlp.onnx -> INT8 (Dynamic & Static QDQ) ===")
    prep_path = REPO_ROOT / "models" / "value_mlp_prep.onnx"
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=False)

    quantize_dynamic(
        model_input=str(prep_path),
        model_output=str(dyn_int8_path),
        weight_type=QuantType.QInt8,
    )
    print(f"  Saved Dynamic INT8: {dyn_int8_path} ({dyn_int8_path.stat().st_size / 1024.0:.1f} KB)")

    # Calibrate Static QDQ INT8 on 4,096 real training positions
    records = np.memmap(data_path, dtype=RECORD_DTYPE, mode="r")
    rng = np.random.default_rng(42)
    train_end = int(len(records) * 0.9)
    cal_idx = rng.choice(train_end, size=4096, replace=False)
    cal_feats = extract_scalar_features(records[cal_idx])

    quantize_static(
        model_input=str(prep_path),
        model_output=str(stat_int8_path),
        calibration_data_reader=ScrabbleCalibrationReader(cal_feats, batch_size=128),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    print(f"  Saved Static INT8:  {stat_int8_path} ({stat_int8_path.stat().st_size / 1024.0:.1f} KB)")
    prep_path.unlink(missing_ok=True)

    print("\n=== [2/3] Held-Out Validation Accuracy & Quantization Error ===")
    _, val_ds = load_train_val_datasets(data_path, val_ratio=0.1, include_board=False)
    val_records = val_ds.records
    val_feats = extract_scalar_features(val_records)
    val_wins = (val_records["won"].astype(np.float32)) * 0.5
    val_spreads = val_records["final_spread"].astype(np.float32) / 100.0

    fp32_m, ref_wl = evaluate_onnx_on_val(fp32_path, val_feats, val_wins, val_spreads)
    dyn_m, _ = evaluate_onnx_on_val(dyn_int8_path, val_feats, val_wins, val_spreads, ref_wl)
    stat_m, _ = evaluate_onnx_on_val(stat_int8_path, val_feats, val_wins, val_spreads, ref_wl)

    print(f"  {'Model':<22} {'Size(KB)':>9} {'Val Acc':>9} {'Val BCE':>9} {'MAE(pts)':>9} {'Mean|dL|':>10} {'Max|dL|':>9}")
    for label, m in [
        ("ONNX FP32", fp32_m),
        ("ONNX INT8 (Dynamic)", dyn_m),
        ("ONNX INT8 (Static)", stat_m),
    ]:
        print(
            f"  {label:<22} {m['size_kb']:9.1f} {m['val_acc']:8.2f}% "
            f"{m['val_bce']:9.4f} {m['spread_mae']:9.2f} "
            f"{m['mean_logit_err']:10.5f} {m['max_logit_err']:9.4f}"
        )

    print("\n=== [3/3] Python Runtime Latency Benchmark (p50 / p95 / p99 us, 1 thread CPU) ===")
    torch.set_num_threads(1)
    model_cpu = ValueMLP()
    model_cpu.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
    model_cpu.eval()

    has_cuda = torch.cuda.is_available()
    model_gpu = None
    if has_cuda:
        model_gpu = ValueMLP().to("cuda")
        model_gpu.load_state_dict(torch.load(pt_path, map_location="cuda", weights_only=True))
        model_gpu.eval()

    def make_ort_sess(path: Path) -> ort.InferenceSession:
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        o.inter_op_num_threads = 1
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(str(path), sess_options=o, providers=["CPUExecutionProvider"])

    sess_fp32 = make_ort_sess(fp32_path)
    sess_dyn = make_ort_sess(dyn_int8_path)
    sess_stat = make_ort_sess(stat_int8_path)

    batch_sizes = [1, 64, 256, 512, 1024]
    print(f"  {'Runtime':<24} {'Batch':>6} {'p50 (us)':>10} {'p95 (us)':>10} {'p99 (us)':>10} {'moves/s':>12}")
    for bs in batch_sizes:
        x_np = rng.standard_normal((bs, SCALAR_DIM)).astype(np.float32)
        x_cpu = torch.from_numpy(x_np)

        runners: list[tuple[str, object]] = [
            ("PyTorch CPU (1T)", lambda: model_cpu(x_cpu)),
            ("Py ORT FP32 (1T)", lambda: sess_fp32.run(None, {"scalars": x_np})),
            ("Py ORT INT8-Dyn (1T)", lambda: sess_dyn.run(None, {"scalars": x_np})),
            ("Py ORT INT8-Stat (1T)", lambda: sess_stat.run(None, {"scalars": x_np})),
        ]
        if has_cuda and model_gpu is not None:
            def run_gpu_e2e(x_arr=x_np):
                t = torch.from_numpy(x_arr).to("cuda")
                out = model_gpu(t)
                _ = out[0].cpu()
                torch.cuda.synchronize()

            runners.insert(1, ("PyTorch CUDA (E2E)", run_gpu_e2e))

        with torch.no_grad():
            for name, fn in runners:
                mean_us, p50, p95, p99 = latency_percentiles(fn, iters=200, warmup=20)
                mps = (bs * 1e6) / mean_us
                print(f"  {name:<24} {bs:6d} {p50:10.2f} {p95:10.2f} {p99:10.2f} {mps:12.0f}")
        print()


if __name__ == "__main__":
    main()
