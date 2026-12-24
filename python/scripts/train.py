"""Train a PyTorch GPU Scrabble Value Network (MLP v1 or Hybrid CNN+MLP v2) and export to ONNX.

Examples (inside WSL 2 venv):
    python python/scripts/train.py --data data/selfplay_v1.bin --model mlp --epochs 12
    python python/scripts/train.py --data data/selfplay_v1.bin --model hybrid --epochs 15
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PYTHON_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PYTHON_ROOT.parent
sys.path.insert(0, str(PYTHON_ROOT))

from scrabble_ml.dataset import load_train_val_datasets, passthrough_collate  # noqa: E402
from scrabble_ml.features import BOARD_CHANNELS, BOARD_SIZE, SCALAR_DIM  # noqa: E402
from scrabble_ml.models import build_model  # noqa: E402


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_board: bool,
    spread_weight: float,
) -> dict[str, float | np.ndarray]:
    model.eval()
    bce_fn = nn.BCEWithLogitsLoss(reduction="sum")
    huber_fn = nn.SmoothL1Loss(reduction="sum", beta=0.5)

    total_bce = 0.0
    total_huber = 0.0
    total_abs_spread = 0.0
    correct = 0
    n_samples = 0

    all_probs = []
    all_wins = []

    with torch.no_grad():
        for batch in loader:
            scalars = batch["scalars"].to(device, non_blocking=True)
            win = batch["win"].to(device, non_blocking=True)
            spread = batch["spread"].to(device, non_blocking=True)

            if use_board:
                board = batch["board"].to(device, non_blocking=True)
                win_logit, spread_pred = model(board, scalars)
            else:
                win_logit, spread_pred = model(scalars)

            total_bce += float(bce_fn(win_logit, win).item())
            total_huber += float(huber_fn(spread_pred, spread).item())
            total_abs_spread += float(torch.abs((spread_pred - spread) * 100.0).sum().item())

            probs = torch.sigmoid(win_logit)
            preds = (probs >= 0.5).float()
            correct += int((preds == (win >= 0.5).float()).sum().item())
            n_samples += len(win)

            all_probs.append(probs.cpu().numpy())
            all_wins.append(win.cpu().numpy())

    avg_bce = total_bce / n_samples
    avg_huber = total_huber / n_samples
    return {
        "loss": avg_bce + spread_weight * avg_huber,
        "bce": avg_bce,
        "win_acc": correct / n_samples,
        "spread_mae": total_abs_spread / n_samples,
        "probs": np.concatenate(all_probs),
        "wins": np.concatenate(all_wins),
    }


def augment_board_d4(board: torch.Tensor) -> torch.Tensor:
    """Apply an independent random D4 dihedral symmetry (4 rotations x flip) across 8 slices.

    Because our 7 spatial channels (occupied, tile points, vowel mask, open DW/TW/DL/TL)
    are completely letter-agnostic and the 15x15 bonus grid is D4-symmetric, all 8 dihedral
    transforms are 100% exact label-preserving symmetries of the board tensor!
    """
    b = board.shape[0]
    if b < 8:
        k = int(torch.randint(0, 4, (1,)).item())
        out = torch.rot90(board, k=k, dims=(2, 3))
        if bool(torch.randint(0, 2, (1,)).item()):
            out = torch.flip(out, dims=(3,))
        return out

    # Partition batch into 8 contiguous chunks (order is already shuffled by DataLoader)
    # and apply a random permutation of the 8 D4 group elements in vectorized GPU ops.
    chunks = torch.chunk(board, 8, dim=0)
    perm = torch.randperm(8).tolist()
    transformed = []
    for chunk, sym in zip(chunks, perm):
        rot_k = sym & 3
        do_flip = (sym >> 2) & 1
        t = torch.rot90(chunk, k=rot_k, dims=(2, 3)) if rot_k else chunk
        if do_flip:
            t = torch.flip(t, dims=(3,))
        transformed.append(t)
    return torch.cat(transformed, dim=0)


def save_diagnostics(
    out_path: Path,
    history: dict[str, list[float]],
    val_probs: np.ndarray,
    val_wins: np.ndarray,
    best_epoch: int,
    best_val_acc: float,
    title: str,
) -> None:
    """Save 2-panel diagnostic report: training curves + best-checkpoint calibration diagram."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    epochs = np.arange(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs, history["train_loss"], label="Train Loss", color="#2563eb", linewidth=2)
    ax1.plot(epochs, history["val_loss"], label="Val Loss", color="#ef4444", linewidth=2)
    ax1.axvline(best_epoch, color="#10b981", linestyle=":", linewidth=1.5, label=f"Best Ckpt (Ep {best_epoch})")
    ax1.set_title("Loss Progression (BCE + Spread Huber)", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend()

    # Calibration / Reliability curve (10 probability bins) for the BEST checkpoint
    bins = np.linspace(0.0, 1.0, 11)
    bin_centers = []
    actual_rates = []
    for i in range(10):
        mask = (val_probs >= bins[i]) & (val_probs < bins[i + 1] if i < 9 else val_probs <= bins[i + 1])
        if np.any(mask):
            bin_centers.append(float(val_probs[mask].mean()))
            actual_rates.append(float(val_wins[mask].mean()))

    ax2.plot([0, 1], [0, 1], "--", color="#6b7280", label="Perfect Calibration")
    ax2.plot(bin_centers, actual_rates, "o-", color="#10b981", linewidth=2, markersize=6, label=f"Best Ckpt (Ep {best_epoch})")
    ax2.set_title(
        f"Win Probability Calibration\nBest Ckpt Val Acc: {best_val_acc * 100:.2f}%",
        fontweight="bold",
    )
    ax2.set_xlabel("Predicted P(win)")
    ax2.set_ylabel("Observed Win Rate")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend()

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def export_and_verify_onnx(model: nn.Module, onnx_path: Path, use_board: bool) -> float:
    """Export trained model with dynamic batch axis and verify numerical parity in ONNX Runtime."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()

    rng = np.random.default_rng(0)
    dummy_scalars = torch.from_numpy(rng.standard_normal((8, SCALAR_DIM)).astype(np.float32))

    if use_board:
        dummy_board = torch.from_numpy(rng.random((8, BOARD_CHANNELS, BOARD_SIZE, BOARD_SIZE)).astype(np.float32))
        inputs = (dummy_board, dummy_scalars)
        input_names = ["board", "scalars"]
        dynamic_axes = {
            "board": {0: "batch"},
            "scalars": {0: "batch"},
            "win_logit": {0: "batch"},
            "spread_pred": {0: "batch"},
        }
    else:
        inputs = (dummy_scalars,)
        input_names = ["scalars"]
        dynamic_axes = {
            "scalars": {0: "batch"},
            "win_logit": {0: "batch"},
            "spread_pred": {0: "batch"},
        }

    torch.onnx.export(
        model_cpu,
        inputs,
        str(onnx_path),
        input_names=input_names,
        output_names=["win_logit", "spread_pred"],
        dynamic_axes=dynamic_axes,
        opset_version=17,
        dynamo=False,
    )

    # Verify exact numerical parity between PyTorch and ONNX Runtime CPU
    with torch.no_grad():
        pt_win, pt_spread = model_cpu(*inputs)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed = {"scalars": dummy_scalars.numpy()}
    if use_board:
        feed["board"] = dummy_board.numpy()
    ort_win, ort_spread = sess.run(None, feed)

    max_diff = float(
        max(
            np.max(np.abs(pt_win.numpy() - ort_win)),
            np.max(np.abs(pt_spread.numpy() - ort_spread)),
        )
    )
    assert max_diff < 1e-4, f"ONNX parity check failed! max_diff={max_diff:.2e}"
    return max_diff


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PyTorch GPU Scrabble Value Network.")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "selfplay_v1.bin")
    parser.add_argument("--model", choices=["mlp", "hybrid"], default="mlp")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--spread-weight", type=float, default=0.5)
    parser.add_argument("--no-d4-aug", action="store_true", help="Disable 8-fold D4 board symmetry augmentation")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-onnx", type=Path, default=None)
    parser.add_argument("--out-pt", type=Path, default=None)
    parser.add_argument("--out-plot", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    use_board = args.model == "hybrid"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"=== Training Scrabble ValueNet ({args.model.upper()}) on {device} ===")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_ds, val_ds = load_train_val_datasets(
        args.data,
        val_ratio=args.val_ratio,
        include_board=use_board,
        max_records=args.max_records,
    )
    print(f"Dataset: {len(train_ds):,} train | {len(val_ds):,} val positions (contiguous game split)")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=passthrough_collate,
        persistent_workers=(args.workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=passthrough_collate,
        persistent_workers=(args.workers > 0),
    )

    model = build_model(args.model, hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    if use_board:
        print(f"Board D4 8-fold symmetry augmentation: {'OFF' if args.no_d4_aug else 'ON'}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    bce_fn = nn.BCEWithLogitsLoss()
    huber_fn = nn.SmoothL1Loss(beta=0.5)

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_acc": [], "val_mae": []}
    best_val_loss = float("inf")
    best_epoch = 1
    best_state = None
    best_val: dict[str, float | np.ndarray] = {}

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_seen = 0

        for batch in train_loader:
            scalars = batch["scalars"].to(device, non_blocking=True)
            win = batch["win"].to(device, non_blocking=True)
            spread = batch["spread"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if use_board:
                    board = batch["board"].to(device, non_blocking=True)
                    if not args.no_d4_aug:
                        board = augment_board_d4(board)
                    win_logit, spread_pred = model(board, scalars)
                else:
                    win_logit, spread_pred = model(scalars)
                loss = bce_fn(win_logit, win) + args.spread_weight * huber_fn(spread_pred, spread)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += float(loss.item()) * len(win)
            n_seen += len(win)

        scheduler.step()
        train_loss = running_loss / n_seen
        val_metrics = evaluate(model, val_loader, device, use_board, args.spread_weight)
        dt = time.perf_counter() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(float(val_metrics["loss"]))
        history["val_acc"].append(float(val_metrics["win_acc"]))
        history["val_mae"].append(float(val_metrics["spread_mae"]))

        marker = ""
        if float(val_metrics["loss"]) < best_val_loss:
            best_val_loss = float(val_metrics["loss"])
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val = val_metrics
            marker = " *"

        print(
            f"Epoch {epoch:2d}/{args.epochs} ({dt:4.1f}s) | "
            f"train_loss: {train_loss:.4f} | val_loss: {val_metrics['loss']:.4f} | "
            f"val_bce: {val_metrics['bce']:.4f} | val_acc: {val_metrics['win_acc'] * 100:5.2f}% | "
            f"spread_MAE: {val_metrics['spread_mae']:5.1f} pts{marker}"
        )

    assert best_state is not None
    model.load_state_dict(best_state)

    ckpt_path = args.out_pt or (REPO_ROOT / "models" / f"value_{args.model}.pt")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, ckpt_path)

    onnx_path = args.out_onnx or (REPO_ROOT / "models" / f"value_{args.model}.onnx")
    max_diff = export_and_verify_onnx(model, onnx_path, use_board)
    print(f"\nSaved checkpoint: {ckpt_path} (best epoch {best_epoch}, val_loss {best_val_loss:.4f})")
    print(f"Exported ONNX:    {onnx_path} (PyTorch vs ONNX max_diff = {max_diff:.2e})")

    plot_path = args.out_plot or (REPO_ROOT / "outputs" / f"phase3_{args.model}_training.png")
    save_diagnostics(
        plot_path,
        history,
        val_probs=np.asarray(best_val["probs"]),
        val_wins=np.asarray(best_val["wins"]),
        best_epoch=best_epoch,
        best_val_acc=float(best_val["win_acc"]),
        title=f"Phase 3.5: Scrabble {args.model.upper()} Value Network ({n_params:,} params)",
    )
    print(f"Saved diagnostics: {plot_path}")


if __name__ == "__main__":
    main()
