"""Binary PositionRecord schema and vectorized feature extraction.

CRITICAL: Both `RECORD_DTYPE` and the feature normalization constants here MUST stay
bit-for-bit aligned with `cpp/include/scrabble/dataset.hpp` and Phase 4 C++ inference!
"""

from __future__ import annotations

import numpy as np

BOARD_SIZE = 15
NUM_CELLS = BOARD_SIZE * BOARD_SIZE  # 225
NUM_TILE_TYPES = 27                  # 0..25 = A..Z, 26 = blank '?'

LEGACY_SCALAR_DIM = 62
SCALAR_DIM = 74
BOARD_CHANNELS = 7

# Exact packed 286-byte layout matching `struct PositionRecord` in dataset.hpp
RECORD_DTYPE = np.dtype(
    [
        ("board", np.uint8, (NUM_CELLS,)),
        ("leave", np.uint8, (NUM_TILE_TYPES,)),
        ("unseen", np.uint8, (NUM_TILE_TYPES,)),
        ("bag_remaining", np.uint8),
        ("turn", np.uint8),
        ("won", np.uint8),            # 2 = win, 1 = tie, 0 = loss
        ("score_diff", "<i2"),        # int16: my_score - opp_score after move
        ("final_spread", "<i2"),      # int16: my_final_score - opp_final_score
    ],
    align=False,
)
assert RECORD_DTYPE.itemsize == 286, f"Expected 286 bytes, got {RECORD_DTYPE.itemsize}"

# Official English Scrabble letter points (A..Z, then blank=0)
LETTER_POINTS = np.array(
    [
        1, 3, 3, 2, 1, 4, 2, 4, 1, 8,
        5, 1, 3, 1, 1, 3, 10, 1, 1, 1,
        1, 4, 4, 8, 4, 10, 0,
    ],
    dtype=np.float32,
)

# Official 100-tile bag counts (A..Z, then blank)
INITIAL_TILE_COUNTS = np.array(
    [
        9, 2, 2, 4, 12, 2, 3, 2, 9, 1,
        1, 4, 2, 6, 8, 2, 1, 6, 4, 6,
        4, 2, 2, 1, 2, 1, 2,
    ],
    dtype=np.float32,
)

VOWEL_INDICES = np.array([0, 4, 8, 14, 20], dtype=np.int64)  # A, E, I, O, U
VOWEL_MASK_26 = np.zeros(26, dtype=np.float32)
VOWEL_MASK_26[VOWEL_INDICES] = 1.0

# Tile value lookup for all 256 possible uint8 `Tile` encodings on the board:
#   0             -> empty (0 pts)
#   1..26         -> normal A..Z (face pts)
#   0x80 | 1..26  -> played blank (0 pts, still counts as vowel/letter!)
TILE_POINTS_LUT = np.zeros(256, dtype=np.float32)
TILE_VOWEL_LUT = np.zeros(256, dtype=np.float32)
for _idx in range(26):
    TILE_POINTS_LUT[_idx + 1] = LETTER_POINTS[_idx] / 10.0
    TILE_VOWEL_LUT[_idx + 1] = VOWEL_MASK_26[_idx]
    TILE_VOWEL_LUT[0x80 | (_idx + 1)] = VOWEL_MASK_26[_idx]


def _build_bonus_masks() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (DL, TL, DW, TW) float32 masks of shape (15, 15)."""
    dl = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    tl = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    dw = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    tw = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

    def mirror(grid: np.ndarray, r: int, c: int) -> None:
        grid[r, c] = 1.0
        grid[r, 14 - c] = 1.0
        grid[14 - r, c] = 1.0
        grid[14 - r, 14 - c] = 1.0

    for r, c in [(0, 0), (0, 7), (7, 0)]:
        mirror(tw, r, c)
    for i in range(1, 5):
        mirror(dw, i, i)
    dw[7, 7] = 1.0
    for r, c in [(1, 5), (5, 1), (5, 5)]:
        mirror(tl, r, c)
    for r, c in [(0, 3), (3, 0), (2, 6), (6, 2), (3, 7), (7, 3), (6, 6)]:
        mirror(dl, r, c)

    return dl, tl, dw, tw


DL_MASK, TL_MASK, DW_MASK, TW_MASK = _build_bonus_masks()
TW_FLAT_INDICES = np.flatnonzero(TW_MASK.ravel())
DW_FLAT_INDICES = np.flatnonzero(DW_MASK.ravel())
TL_FLAT_INDICES = np.flatnonzero(TL_MASK.ravel())


def _build_neighbor_lists(flat_indices: np.ndarray, max_dist: int) -> list[np.ndarray]:
    lists = []
    for idx in flat_indices:
        r, c = divmod(int(idx), BOARD_SIZE)
        nbrs = []
        for d in range(1, max_dist + 1):
            for nr, nc in ((r - d, c), (r + d, c), (r, c - d), (r, c + d)):
                if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                    nbrs.append(nr * BOARD_SIZE + nc)
        lists.append(np.array(nbrs, dtype=np.int64))
    return lists


TW_HOT_NEIGHBORS = _build_neighbor_lists(TW_FLAT_INDICES, max_dist=2)
DW_HOT_NEIGHBORS = _build_neighbor_lists(DW_FLAT_INDICES, max_dist=1)


def extract_scalar_features(records: np.ndarray) -> np.ndarray:
    """Convert a batch of structured `PositionRecord`s into float32 features of shape (B, 74).

    Feature layout (bit-for-bit aligned with `cpp/src/features.cpp`):
        [0:27]   leave_counts / 7.0
        [27:54]  unseen_counts / INITIAL_TILE_COUNTS
        [54]     score_diff / 100.0
        [55]     bag_remaining / 86.0
        [56]     turn / 30.0
        [57]     leave_total / 7.0
        [58]     leave_points / 30.0
        [59]     leave_vowels / 7.0
        [60]     leave_consonants / 7.0
        [61]     open_tw_squares / 8.0
        [62]     open_dw_squares / 17.0
        [63]     open_tl_squares / 12.0
        [64]     hot_tw_squares / 8.0   (open TW with occupied tile <= 2 away on row/col)
        [65]     hot_dw_squares / 17.0  (open DW with occupied 4-neighbor)
        [66]     board_occupancy / 100.0
        [67]     leave_unique_nonblanks / 6.0
        [68]     leave_duplicates / 6.0
        [69]     leave_q_no_u (1.0 if Q>0 and U==0)
        [70]     abs(leave_vowels - leave_consonants) / 6.0
        [71]     unseen_vowel_ratio
        [72]     is_pre_endgame (1 <= bag <= 7)
        [73]     is_empty_bag (bag == 0)
    """
    batch_size = len(records)
    feats = np.empty((batch_size, SCALAR_DIM), dtype=np.float32)

    leave_u8 = records["leave"]
    unseen_u8 = records["unseen"]
    board_u8 = records["board"]
    bag_u8 = records["bag_remaining"]

    leave = leave_u8.astype(np.float32)
    unseen = unseen_u8.astype(np.float32)

    feats[:, 0:27] = leave / 7.0
    feats[:, 27:54] = unseen / INITIAL_TILE_COUNTS[None, :]
    feats[:, 54] = records["score_diff"].astype(np.float32) / 100.0
    feats[:, 55] = bag_u8.astype(np.float32) / 86.0
    feats[:, 56] = records["turn"].astype(np.float32) / 30.0

    leave_total = leave.sum(axis=1)
    leave_pts = leave @ LETTER_POINTS
    leave_vowels = leave[:, VOWEL_INDICES].sum(axis=1)
    leave_non_blanks = leave[:, :26].sum(axis=1)
    leave_consonants = leave_non_blanks - leave_vowels

    feats[:, 57] = leave_total / 7.0
    feats[:, 58] = leave_pts / 30.0
    feats[:, 59] = leave_vowels / 7.0
    feats[:, 60] = leave_consonants / 7.0

    occ = board_u8 != 0
    open_tw_mask = ~occ[:, TW_FLAT_INDICES]
    open_dw_mask = ~occ[:, DW_FLAT_INDICES]
    open_tl_mask = ~occ[:, TL_FLAT_INDICES]

    feats[:, 61] = open_tw_mask.sum(axis=1).astype(np.float32) / 8.0
    feats[:, 62] = open_dw_mask.sum(axis=1).astype(np.float32) / 17.0
    feats[:, 63] = open_tl_mask.sum(axis=1).astype(np.float32) / 12.0

    hot_tw = np.zeros(batch_size, dtype=np.int32)
    for k, nbrs in enumerate(TW_HOT_NEIGHBORS):
        hot_tw += open_tw_mask[:, k] & occ[:, nbrs].any(axis=1)
    feats[:, 64] = hot_tw.astype(np.float32) / 8.0

    hot_dw = np.zeros(batch_size, dtype=np.int32)
    for k, nbrs in enumerate(DW_HOT_NEIGHBORS):
        hot_dw += open_dw_mask[:, k] & occ[:, nbrs].any(axis=1)
    feats[:, 65] = hot_dw.astype(np.float32) / 17.0

    feats[:, 66] = occ.sum(axis=1).astype(np.float32) / 100.0

    unique_nb = (leave_u8[:, :26] > 0).sum(axis=1).astype(np.float32)
    unique_all = (leave_u8 > 0).sum(axis=1).astype(np.float32)
    dups = np.maximum(0.0, leave_total - unique_all)
    q_no_u = ((leave_u8[:, 16] > 0) & (leave_u8[:, 20] == 0)).astype(np.float32)

    feats[:, 67] = unique_nb / 6.0
    feats[:, 68] = dups / 6.0
    feats[:, 69] = q_no_u
    feats[:, 70] = np.abs(leave_vowels - leave_consonants) / 6.0

    unseen_vowels = unseen[:, VOWEL_INDICES].sum(axis=1)
    unseen_nb = unseen[:, :26].sum(axis=1)
    feats[:, 71] = np.where(unseen_nb > 0, unseen_vowels / np.maximum(unseen_nb, 1.0), 0.0).astype(np.float32)
    feats[:, 72] = ((bag_u8 >= 1) & (bag_u8 <= 7)).astype(np.float32)
    feats[:, 73] = (bag_u8 == 0).astype(np.float32)

    return feats


def extract_board_planes(records: np.ndarray) -> np.ndarray:
    """Convert a batch of `PositionRecord`s into spatial tensors of shape (B, 7, 15, 15).

    Channels:
        0: occupied mask (1.0 if tile present else 0.0)
        1: normalized tile points (0.0 for empty or played blank)
        2: vowel tile mask (1.0 if occupied by A/E/I/O/U, including blanks)
        3: open DW mask (1.0 if empty DW square)
        4: open TW mask (1.0 if empty TW square)
        5: open DL mask (1.0 if empty DL square)
        6: open TL mask (1.0 if empty TL square)
    """
    board_u8 = records["board"].reshape(-1, BOARD_SIZE, BOARD_SIZE)
    occupied = (board_u8 != 0).astype(np.float32)
    empty = 1.0 - occupied

    pts_plane = TILE_POINTS_LUT[board_u8]
    vowel_plane = TILE_VOWEL_LUT[board_u8]

    planes = np.empty((len(records), BOARD_CHANNELS, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    planes[:, 0] = occupied
    planes[:, 1] = pts_plane
    planes[:, 2] = vowel_plane
    planes[:, 3] = empty * DW_MASK[None, :, :]
    planes[:, 4] = empty * TW_MASK[None, :, :]
    planes[:, 5] = empty * DL_MASK[None, :, :]
    planes[:, 6] = empty * TL_MASK[None, :, :]
    return planes
