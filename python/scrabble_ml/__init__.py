"""scrabble_ml: PyTorch GPU value networks & ONNX export for the C++20 Scrabble engine."""

from .features import RECORD_DTYPE, SCALAR_DIM, BOARD_CHANNELS
from .models import HybridBoardNet, ValueMLP, build_model

__all__ = [
    "RECORD_DTYPE",
    "SCALAR_DIM",
    "BOARD_CHANNELS",
    "ValueMLP",
    "HybridBoardNet",
    "build_model",
]
