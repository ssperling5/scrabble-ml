#!/usr/bin/env bash
set -euo pipefail

# AlphaZero-Style Overnight Self-Play & Gen-2 Training Pipeline
# Usage:
#   ./scripts/overnight_selfplay.sh [GAMES] [THREADS]
# Example (run detached overnight, tail anytime):
#   nohup ./scripts/overnight_selfplay.sh 65000 16 > outputs/overnight_v3.log 2>&1 &
#   tail -f outputs/overnight_v3.log

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

GAMES="${1:-65000}"
THREADS="${2:-16}"
SEED_OFFSET="${SEED_OFFSET:-1000000}"
EPS="${EPS:-0.08}"
EPOCHS="${EPOCHS:-14}"

SIM="./cpp/build/scrabble_sim"
PY="./python/.venv/bin/python"
DATA_OUT="data/selfplay_search_v4_${GAMES}.bin"
PT_OUT="models/value_mlp_v3.pt"
ONNX_FP32="models/value_mlp_v3.onnx"
ONNX_INT8="models/value_mlp_v3_int8.onnx"
PLOT_OUT="outputs/overnight_v3_training.png"

mkdir -p data models outputs

echo "================================================================"
echo "  scrabble-ml Overnight AlphaZero Self-Play Pipeline (Gen-2)"
echo "  Started:     $(date -Is)"
echo "  Games:       ${GAMES} (SearchV4Uniform 2-ply M=8, K=8, eps=${EPS})"
echo "  Threads:     ${THREADS} | Seed offset: ${SEED_OFFSET}"
echo "  Dataset out: ${DATA_OUT}"
echo "================================================================"
echo ""

echo "[Step 1/4] Generating ${GAMES} SearchV4Uniform self-play games..."
"$SIM" \
    --dict data/enable1.txt \
    --generate "$GAMES" \
    --p0 search_nobayes:models/value_mlp_int8.onnx:8:8 \
    --threads "$THREADS" \
    --eps "$EPS" \
    --seed-offset "$SEED_OFFSET" \
    --out "$DATA_OUT"

echo ""
echo "[Step 2/4] Training ValueMLP_v3 on GPU (${EPOCHS} epochs)..."
"$PY" -u python/scripts/train.py \
    --data "$DATA_OUT" \
    --model mlp \
    --epochs "$EPOCHS" \
    --out-pt "$PT_OUT" \
    --out-onnx "$ONNX_FP32" \
    --out-plot "$PLOT_OUT"

echo ""
echo "[Step 3/4] Quantizing ${ONNX_FP32} -> ${ONNX_INT8} (Dynamic INT8)..."
"$PY" -c "
from pathlib import Path
from onnxruntime.quantization import QuantType, quantize_dynamic
src = Path('${ONNX_FP32}')
dst = Path('${ONNX_INT8}')
quantize_dynamic(str(src), str(dst), weight_type=QuantType.QUInt8)
print(f'Quantized {src.name} ({src.stat().st_size/1024:.1f} KB) -> {dst.name} ({dst.stat().st_size/1024:.1f} KB)')
"

echo ""
echo "[Step 4/4] Running paired duplicate validation tournaments..."

echo "--- 4A: ValueMLP_v3 (INT8, 1-ply) vs ValueMLP_v2 (INT8, 1-ply) [1,000 games] ---"
"$SIM" --dict data/enable1.txt --tournament 500 \
    --p0 "onnx:${ONNX_INT8}" \
    --p1 onnx:models/value_mlp_int8.onnx \
    --threads "$THREADS"

echo "--- 4B: ValueMLP_v3 (INT8, 1-ply) vs StaticLeave_v1 [1,000 games] ---"
"$SIM" --dict data/enable1.txt --tournament 500 \
    --p0 "onnx:${ONNX_INT8}" \
    --p1 leave \
    --threads "$THREADS"

echo "--- 4C: SearchV4Uniform(v3) vs SearchV4Uniform(v2) [500 games] ---"
"$SIM" --dict data/enable1.txt --tournament 250 \
    --p0 "search_nobayes:${ONNX_INT8}:8:8" \
    --p1 search_nobayes:models/value_mlp_int8.onnx:8:8 \
    --threads "$THREADS"

echo "--- 4D: SearchV4Uniform(v3) vs Greedy_v0 [500 games] ---"
"$SIM" --dict data/enable1.txt --tournament 250 \
    --p0 "search_nobayes:${ONNX_INT8}:8:8" \
    --p1 greedy \
    --threads "$THREADS"

echo ""
echo "================================================================"
echo "  Overnight Pipeline Complete: $(date -Is)"
echo "  Models saved non-destructively to:"
echo "    - ${PT_OUT}"
echo "    - ${ONNX_FP32}"
echo "    - ${ONNX_INT8}"
echo "================================================================"
