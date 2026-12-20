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
    max_gap_frames: int,
) -> tuple[int, int]:
    """Choose the starting anchor offset and longest chain length via bounded DAG DP.

    Evaluates the first ``W = min(len(indices), max(2 * max_gap_frames + 2, 6))``
    detections, adding directed edge ``i -> j`` iff the missing-frame gap is
    ``<= max_gap_frames`` and the implied speed is ``<= max_speed_mps``.
    Returns ``(anchor_offset, chain_len)`` with earliest-index tie-breaking.
    """
    m = len(indices)
    if m == 0:
        return 0, 0
    if m == 1:
        return 0, 1

    window = min(m, max(2 * max_gap_frames + 2, 6))
    dp = np.ones(window, dtype=np.int64)
    for i in range(window - 2, -1, -1):
        idx_i = int(indices[i])
        best = 1
        for j in range(i + 1, window):
            idx_j = int(indices[j])
            if (frames[idx_j] - frames[idx_i] - 1.0) > max_gap_frames:
                break
            if _is_speed_consistent(frames, xy, idx_i, idx_j, fps, max_speed_mps):
                cand = 1 + int(dp[j])
                if cand > best:
                    best = cand
        dp[i] = best

    anchor = int(np.argmax(dp))
    return anchor, int(dp[anchor])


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
        prev_last_idx: int | None = None
        while sub_pos < seg_end:
            sub_indices = valid_indices[sub_pos:seg_end]
            anchor_offset, chain_len = _select_initial_anchor(
                frames, cleaned, sub_indices, fps, max_speed_mps, max_gap_frames
            )
            if anchor_offset > 0:
                cleaned[sub_indices[:anchor_offset]] = np.nan

            anchor_idx = int(sub_indices[anchor_offset])
            if prev_last_idx is not None and chain_len < 2:
                if not _is_speed_consistent(
                    frames, cleaned, prev_last_idx, anchor_idx, fps, max_speed_mps
                ):
                    cleaned[anchor_idx] = np.nan
                    sub_pos += anchor_offset + 1
                    continue

            last_idx = anchor_idx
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
                prev_last_idx = last_idx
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

    raw_frames = np.asarray(frames)
    if raw_frames.ndim != 1:
        raise ValueError(f"frames must be 1D, got shape {raw_frames.shape}")
    if raw_frames.dtype == np.bool_ or not (
        np.issubdtype(raw_frames.dtype, np.integer) or np.issubdtype(raw_frames.dtype, np.floating)
    ):
        raise ValueError("frames must contain integer frame indices")
    frames_arr = raw_frames.astype(np.float64, copy=False)
    if frames_arr.size > 0 and not np.all(np.isfinite(frames_arr)):
        raise ValueError("frames must contain only finite values")
    if frames_arr.size > 0 and not np.all(np.floor(frames_arr) == frames_arr):
        raise ValueError("frames must contain integer frame indices")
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


def _coerce_int_column(series: pd.Series, col: str) -> pd.Series:
    if series.isna().any():
        raise ValueError(f"Track column '{col}' cannot contain NaN/null values")
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(f"Track column '{col}' must contain integer values, got boolean")
    if pd.api.types.is_integer_dtype(series.dtype):
        return series.astype("int64")
    if pd.api.types.is_float_dtype(series.dtype):
        arr = series.to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(arr)) or not np.all(np.floor(arr) == arr):
            raise ValueError(f"Track column '{col}' must contain integer values without fractions")
        return pd.Series(arr.astype(np.int64), index=series.index, dtype="int64")

    coerced_vals: list[int] = []
    for val in series.tolist():
        if isinstance(val, (bool, np.bool_)):
            raise ValueError(f"Track column '{col}' must contain integer values, got boolean")
        if isinstance(val, (int, np.integer)):
            coerced_vals.append(int(val))
        elif isinstance(val, (float, np.floating)):
            if not np.isfinite(val) or np.floor(val) != val:
                raise ValueError(
                    f"Track column '{col}' must contain integer values without fractions"
                )
            coerced_vals.append(int(val))
        else:
            raise ValueError(
                f"Track column '{col}' must contain integer values, got {type(val).__name__}"
            )
    return pd.Series(coerced_vals, index=series.index, dtype="int64")


def _coerce_bool_column(series: pd.Series, col: str) -> pd.Series:
    if series.isna().any():
        raise ValueError(f"Track column '{col}' cannot contain NaN/null values")
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.astype("bool")
    if series.dtype == object:
        vals = series.tolist()
        if all(isinstance(v, (bool, np.bool_)) for v in vals):
            return pd.Series([bool(v) for v in vals], index=series.index, dtype="bool")
    raise ValueError(f"Track column '{col}' must contain boolean values")


def _coerce_tracks_for_arrow(tracks_df: pd.DataFrame) -> pd.DataFrame:
    if tracks_df.columns.has_duplicates:
        dupes = list(dict.fromkeys(tracks_df.columns[tracks_df.columns.duplicated()].tolist()))
        raise ValueError(f"Duplicate track columns are not allowed: {dupes}")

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
        if col in _INT_TRACK_COLUMNS:
            coerced[col] = _coerce_int_column(series, col)
        elif col in _FLOAT_TRACK_COLUMNS:
            coerced[col] = series.astype("float64")
        elif col in _BOOL_TRACK_COLUMNS:
            coerced[col] = _coerce_bool_column(series, col)
        else:
            if series.isna().any():
                raise ValueError(f"Track column '{col}' cannot contain NaN/null values")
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
