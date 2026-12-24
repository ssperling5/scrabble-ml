"""PyTorch Value Network architectures for Scrabble position evaluation.

Both models predict TWO heads from the post-move state:
    1. `win_logit`   -> sigmoid(win_logit) = P(moving player wins the game)
    2. `spread_pred` -> expected (my_final_score - opp_final_score) / 100.0

Multi-task training on both win probability AND final point spread stabilizes gradients
and gives richer signal than binary win/loss alone!
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .features import BOARD_CHANNELS, SCALAR_DIM


class ResidualMLPBlock(nn.Module):
    """Pre-LayerNorm residual MLP block: x + Linear(GELU(Linear(LN(x))))."""

    def __init__(self, dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ValueMLP(nn.Module):
    """Model v1: Fast residual MLP over the 62 rack-leave, unseen-bag, and game-state features.

    Designed for microsecond-level batched inference in C++ ONNX Runtime / SIMD!
    """

    def __init__(self, in_dim: int = SCALAR_DIM, hidden_dim: int = 256, dropout: float = 0.05) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
        )
        self.res1 = ResidualMLPBlock(hidden_dim, dropout=dropout)
        self.res2 = ResidualMLPBlock(hidden_dim, dropout=dropout)
        self.head_norm = nn.LayerNorm(hidden_dim)
        self.win_head = nn.Linear(hidden_dim, 1)
        self.spread_head = nn.Linear(hidden_dim, 1)

    def forward(self, scalars: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.input_proj(scalars)
        h = self.res1(h)
        h = self.res2(h)
        h = self.head_norm(h)
        win_logit = self.win_head(h).squeeze(-1)
        spread_pred = self.spread_head(h).squeeze(-1)
        return win_logit, spread_pred


class ConvResBlock(nn.Module):
    """Compact 3x3 residual convolutional block for 15x15 spatial board reasoning."""

    def __init__(self, channels: int, spatial_dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.drop = nn.Dropout2d(spatial_dropout) if spatial_dropout > 0.0 else nn.Identity()
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        return self.act(x + h)


class HybridBoardNet(nn.Module):
    """Model v2: Board-aware 2D ResNet (15x15) fused with the 62-dim Rack/Bag/Score MLP.

    Sees board geometry (open Triple Words, tight vs. open lanes, vowel hooks) alongside
    rack leave, unseen tile distribution, and score differential!
    """

    def __init__(
        self,
        board_channels: int = BOARD_CHANNELS,
        scalar_dim: int = SCALAR_DIM,
        conv_channels: int = 48,
        mlp_dim: int = 256,
        dropout: float = 0.15,
        spatial_dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.board_stem = nn.Sequential(
            nn.Conv2d(board_channels, conv_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(conv_channels),
            nn.GELU(),
        )
        self.board_tower = nn.Sequential(
            ConvResBlock(conv_channels, spatial_dropout=spatial_dropout),
            ConvResBlock(conv_channels, spatial_dropout=spatial_dropout),
            ConvResBlock(conv_channels, spatial_dropout=spatial_dropout),
        )
        # Global average + max pooling collapses (B, C, 15, 15) -> (B, 2*C)
        board_embed_dim = conv_channels * 2

        self.fusion = nn.Sequential(
            nn.Linear(board_embed_dim + scalar_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res1 = ResidualMLPBlock(mlp_dim, dropout=dropout)
        self.res2 = ResidualMLPBlock(mlp_dim, dropout=dropout)
        self.head_norm = nn.LayerNorm(mlp_dim)
        self.win_head = nn.Linear(mlp_dim, 1)
        self.spread_head = nn.Linear(mlp_dim, 1)

    def forward(self, board: torch.Tensor, scalars: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = self.board_tower(self.board_stem(board))
        b_avg = b.mean(dim=(2, 3))
        b_max = b.amax(dim=(2, 3))
        fused = torch.cat([b_avg, b_max, scalars], dim=1)

        h = self.fusion(fused)
        h = self.res1(h)
        h = self.res2(h)
        h = self.head_norm(h)
        win_logit = self.win_head(h).squeeze(-1)
        spread_pred = self.spread_head(h).squeeze(-1)
        return win_logit, spread_pred


def build_model(model_type: str, hidden_dim: int = 256, dropout: float | None = None) -> nn.Module:
    model_type = model_type.lower()
    if model_type == "mlp":
        return ValueMLP(hidden_dim=hidden_dim, dropout=0.05 if dropout is None else dropout)
    if model_type == "hybrid":
        return HybridBoardNet(
            mlp_dim=hidden_dim,
            dropout=0.15 if dropout is None else dropout,
            spatial_dropout=0.10,
        )
    raise ValueError(f"Unknown model type '{model_type}'. Choose 'mlp' or 'hybrid'.")
