from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from football_tracker.config import PipelineConfig

_DEFAULT_CONFIG = PipelineConfig()
_SPEED_EPS_REL = 1e-9

TRACK_COLUMNS: list[str] = [
    "frame_idx",
    "time_s",
    "entity_type",
    "track_id",
    "raw_team_id",
    "x_raw",
    "y_raw",
    "px_x",
    "px_y",
    "conf",
    "homography_valid",
    "is_interpolated",
]

_INT_TRACK_COLUMNS: tuple[str, ...] = ("frame_idx", "track_id", "raw_team_id")
_FLOAT_TRACK_COLUMNS: tuple[str, ...] = ("time_s", "x_raw", "y_raw", "px_x", "px_y", "conf")
_BOOL_TRACK_COLUMNS: tuple[str, ...] = ("homography_valid", "is_interpolated")
_NON_NULL_TRACK_COLUMNS: tuple[str, ...] = (
    *_INT_TRACK_COLUMNS,
    "entity_type",
    *_BOOL_TRACK_COLUMNS,
)

_TRACK_ARROW_SCHEMA = pa.schema(
    [
        pa.field("frame_idx", pa.int64()),
        pa.field("time_s", pa.float64()),
        pa.field("entity_type", pa.string()),
        pa.field("track_id", pa.int64()),
        pa.field("raw_team_id", pa.int64()),
        pa.field("x_raw", pa.float64()),
        pa.field("y_raw", pa.float64()),
        pa.field("px_x", pa.float64()),
        pa.field("px_y", pa.float64()),
        pa.field("conf", pa.float64()),
        pa.field("homography_valid", pa.bool_()),
        pa.field("is_interpolated", pa.bool_()),
    ]
)


def _is_speed_consistent(
    frames: np.ndarray,
    xy: np.ndarray,
    idx_a: int,
    idx_b: int,
    fps: float,
    max_speed_mps: float,
) -> bool:
    dt = float(frames[idx_b] - frames[idx_a]) / fps
    if dt <= 0.0:
        return False
    dist = float(np.hypot(xy[idx_b, 0] - xy[idx_a, 0], xy[idx_b, 1] - xy[idx_a, 1]))
    return dist <= max_speed_mps * dt * (1.0 + _SPEED_EPS_REL)


def _select_initial_anchor(
    frames: np.ndarray,
    xy: np.ndarray,
    indices: np.ndarray,
    fps: float,
    max_speed_mps: float,
) -> int:
    """Choose the starting anchor offset within a valid-detection run.

    Rejects an uncorroborated leading outlier (e.g., frame 0 jumping > max_speed_mps
    from the next two mutually consistent frames) while preserving a valid frame 0
    when frame 1 is an isolated spike.
    """
    m = len(indices)
    if m <= 1:
        return 0

    first_pair: int | None = None
    for p in range(m - 1):
        if _is_speed_consistent(
            frames, xy, int(indices[p]), int(indices[p + 1]), fps, max_speed_mps
        ):
            first_pair = p
            break

    if first_pair is None:
        for q in range(m - 1):
            for r in range(q + 2, m):
                if _is_speed_consistent(
                    frames, xy, int(indices[q]), int(indices[r]), fps, max_speed_mps
                ):
                    return q
        return 0

    if first_pair == 0:
        return 0

    if first_pair >= 2:
        p_idx = int(indices[first_pair])
        p1_idx = int(indices[first_pair + 1])
        for q in range(max(0, first_pair - 3), first_pair - 1):
            q_idx = int(indices[q])
            if _is_speed_consistent(
                frames, xy, q_idx, p_idx, fps, max_speed_mps
            ) and _is_speed_consistent(frames, xy, q_idx, p1_idx, fps, max_speed_mps):
                return q

    return first_pair


def _reject_speed_outliers(
    frames: np.ndarray,
    xy: np.ndarray,
    fps: float,
    max_speed_mps: float,
    max_gap_frames: int,
) -> np.ndarray:
    """Return a copy of xy with speed-violating spikes replaced by NaN."""
    cleaned = xy.copy()
    valid_indices = np.flatnonzero(np.all(np.isfinite(cleaned), axis=1))
    n_valid = len(valid_indices)
    if n_valid <= 1:
        return cleaned

    pos = 0
    while pos < n_valid:
        seg_end = pos + 1
        while (
            seg_end < n_valid
            and (frames[valid_indices[seg_end]] - frames[valid_indices[seg_end - 1]] - 1.0)
            <= max_gap_frames
        ):
            seg_end += 1

        sub_pos = pos
        while sub_pos < seg_end:
            sub_indices = valid_indices[sub_pos:seg_end]
            anchor_offset = _select_initial_anchor(frames, cleaned, sub_indices, fps, max_speed_mps)
            if anchor_offset > 0:
                cleaned[sub_indices[:anchor_offset]] = np.nan

            last_idx = int(sub_indices[anchor_offset])
            reanchor_at: int | None = None
            for k in range(anchor_offset + 1, len(sub_indices)):
                curr_idx = int(sub_indices[k])
                if (frames[curr_idx] - frames[last_idx] - 1.0) > max_gap_frames:
                    reanchor_at = sub_pos + k
                    break
                if _is_speed_consistent(frames, cleaned, last_idx, curr_idx, fps, max_speed_mps):
                    last_idx = curr_idx
                else:
                    cleaned[curr_idx] = np.nan

            if reanchor_at is not None:
                sub_pos = reanchor_at
            else:
                break

        pos = seg_end

    return cleaned


def clean_ball_trajectory(
    frames: np.ndarray,
    ball_xy_m: np.ndarray,
    fps: float,
    max_speed_mps: float = _DEFAULT_CONFIG.ball_max_speed_mps,
    max_gap_frames: int = _DEFAULT_CONFIG.ball_max_gap_frames,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reject ball teleport outliers, interpolate short interior gaps, and compute speed.

    Returns ``(cleaned_xy_m, is_interpolated_mask, speed_mps)`` with ``NaN`` across
    unbridged gaps (> ``max_gap_frames``) and at segment starts.
    """
    if not np.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"fps must be finite and > 0, got {fps}")
    if not np.isfinite(max_speed_mps) or max_speed_mps <= 0.0:
        raise ValueError(f"max_speed_mps must be finite and > 0, got {max_speed_mps}")
    if isinstance(max_gap_frames, bool) or not isinstance(max_gap_frames, (int, np.integer)):
        raise ValueError(f"max_gap_frames must be a non-negative integer, got {max_gap_frames!r}")
    max_gap = int(max_gap_frames)
    if max_gap < 0:
        raise ValueError(f"max_gap_frames must be >= 0, got {max_gap}")

    frames_arr = np.asarray(frames, dtype=np.float64)
    if frames_arr.ndim != 1:
        raise ValueError(f"frames must be 1D, got shape {frames_arr.shape}")
    if frames_arr.size > 0 and not np.all(np.isfinite(frames_arr)):
        raise ValueError("frames must contain only finite values")
    if frames_arr.size > 1 and np.any(np.diff(frames_arr) <= 0.0):
        raise ValueError("frames must be strictly increasing")

    xy_arr = np.asarray(ball_xy_m, dtype=np.float64)
    n = frames_arr.shape[0]
    if xy_arr.ndim != 2 or xy_arr.shape != (n, 2):
        raise ValueError(f"ball_xy_m must have shape ({n}, 2), got {xy_arr.shape}")

    if n == 0:
        return (
            np.empty((0, 2), dtype=np.float64),
            np.empty((0,), dtype=bool),
            np.empty((0,), dtype=np.float64),
        )

    sanitized = xy_arr.copy()
    invalid_rows = ~np.all(np.isfinite(sanitized), axis=1)
    sanitized[invalid_rows] = np.nan

    cleaned = _reject_speed_outliers(
        frames=frames_arr,
        xy=sanitized,
        fps=float(fps),
        max_speed_mps=float(max_speed_mps),
        max_gap_frames=max_gap,
    )

    interp_mask = np.zeros(n, dtype=bool)
    valid_indices = np.flatnonzero(np.all(np.isfinite(cleaned), axis=1))
    for k in range(len(valid_indices) - 1):
        left = int(valid_indices[k])
        right = int(valid_indices[k + 1])
        if right - left <= 1:
            continue
        frame_gap = frames_arr[right] - frames_arr[left] - 1.0
        if frame_gap <= max_gap:
            total_df = frames_arr[right] - frames_arr[left]
            weights = (frames_arr[left + 1 : right] - frames_arr[left]) / total_df
            cleaned[left + 1 : right, 0] = cleaned[left, 0] + weights * (
                cleaned[right, 0] - cleaned[left, 0]
            )
            cleaned[left + 1 : right, 1] = cleaned[left, 1] + weights * (
                cleaned[right, 1] - cleaned[left, 1]
            )
            interp_mask[left + 1 : right] = True

    speed_mps = np.full(n, np.nan, dtype=np.float64)
    if n >= 2:
        is_valid = np.all(np.isfinite(cleaned), axis=1)
        pair_valid = (
            is_valid[:-1]
            & is_valid[1:]
            & ((frames_arr[1:] - frames_arr[:-1] - 1.0) <= max_gap)
        )
        if np.any(pair_valid):
            dt = (frames_arr[1:][pair_valid] - frames_arr[:-1][pair_valid]) / float(fps)
            deltas = cleaned[1:][pair_valid] - cleaned[:-1][pair_valid]
            speed_mps[1:][pair_valid] = np.hypot(deltas[:, 0], deltas[:, 1]) / dt

    return cleaned, interp_mask, speed_mps


def _coerce_tracks_for_arrow(tracks_df: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in TRACK_COLUMNS if col not in tracks_df.columns]
    if missing:
        raise ValueError(f"Missing required track columns: {missing}")

    if len(tracks_df) == 0:
        data: dict[str, pd.Series] = {}
        for col in TRACK_COLUMNS:
            if col in _INT_TRACK_COLUMNS:
                data[col] = pd.Series(dtype="int64")
            elif col in _FLOAT_TRACK_COLUMNS:
                data[col] = pd.Series(dtype="float64")
            elif col in _BOOL_TRACK_COLUMNS:
                data[col] = pd.Series(dtype="bool")
            else:
                data[col] = pd.Series(dtype="object")
        return pd.DataFrame(data, columns=TRACK_COLUMNS)

    coerced: dict[str, pd.Series] = {}
    for col in TRACK_COLUMNS:
        series = tracks_df[col]
        if col in _NON_NULL_TRACK_COLUMNS and series.isna().any():
            raise ValueError(f"Track column '{col}' cannot contain NaN/null values")
        if col in _INT_TRACK_COLUMNS:
            coerced[col] = series.astype("int64")
        elif col in _FLOAT_TRACK_COLUMNS:
            coerced[col] = series.astype("float64")
        elif col in _BOOL_TRACK_COLUMNS:
            coerced[col] = series.astype("bool")
        else:
            coerced[col] = series.astype(str).astype("object")

    return pd.DataFrame(coerced, columns=TRACK_COLUMNS).reset_index(drop=True)


def save_tracks(tracks_df: pd.DataFrame, path: str | Path) -> Path:
    """Validate ``TRACK_COLUMNS`` schema and persist frame-level tracks as Parquet."""
    normalized = _coerce_tracks_for_arrow(tracks_df)
    table = pa.Table.from_pandas(normalized, schema=_TRACK_ARROW_SCHEMA, preserve_index=False)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out_path)
    return out_path


def load_tracks(path: str | Path) -> pd.DataFrame:
    """Load frame-level tracks from Parquet and enforce exact ``TRACK_COLUMNS`` schema."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(in_path)

    table = pq.read_table(in_path)
    missing = [col for col in TRACK_COLUMNS if col not in table.column_names]
    if missing:
        raise ValueError(f"Missing required track columns: {missing}")

    table = table.select(TRACK_COLUMNS).cast(_TRACK_ARROW_SCHEMA)
    for col in _NON_NULL_TRACK_COLUMNS:
        if table[col].null_count > 0:
            raise ValueError(f"Track column '{col}' cannot contain NaN/null values")

    return table.to_pandas().reset_index(drop=True)
