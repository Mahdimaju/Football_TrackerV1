from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from football_tracker.config import PitchGeometry

ZONE_SECTOR_LABELS: list[str] = [
    "Forward",
    "Forward-Left",
    "Left",
    "Back-Left",
    "Backward",
    "Back-Right",
    "Right",
    "Forward-Right",
]

DISTANCE_SECTOR_LABELS: list[str] = [
    "Toward Goal",
    "Goal-Inside",
    "Inside/Center",
    "Back-Inside",
    "Away from Goal",
    "Back-Outside",
    "Outside/Wide",
    "Goal-Outside",
]

DISTANCE_BAND_EDGES: list[float] = [0.0, 15.0, 25.0, 35.0, 50.0, float("inf")]
DISTANCE_BAND_LABELS: list[str] = ["0-15m", "15-25m", "25-35m", "35-50m", "50m+"]

ZONE_PRESETS: dict[str, tuple[int, int]] = {
    "6x3": (6, 3),
    "3x3": (3, 3),
}

_METRIC_COLUMNS: list[str] = [
    "n_events",
    "shot_share_pct",
    "mean_angle_deg",
    "resultant_length_r",
    "normalized_entropy",
    "dominant_direction",
    "dominant_share_pct",
    "consistency_label",
    "reliability_flag",
]

ZONE_SUMMARY_COLUMNS: list[str] = ["zone_id", "zone_col", "zone_row", *_METRIC_COLUMNS]
DISTANCE_SUMMARY_COLUMNS: list[str] = ["distance_band", *_METRIC_COLUMNS]

_INT_SUMMARY_COLUMNS: frozenset[str] = frozenset({"zone_col", "zone_row", "n_events"})
_FLOAT_SUMMARY_COLUMNS: frozenset[str] = frozenset(
    {
        "shot_share_pct",
        "mean_angle_deg",
        "resultant_length_r",
        "normalized_entropy",
        "dominant_share_pct",
    }
)

_HIGH_CONSISTENCY_R: float = 0.70
_MODERATE_CONSISTENCY_R: float = 0.40
_ZERO_RESULTANT_TOL: float = 1e-12
_NEG_DIST_NOISE_TOL: float = -1e-9
_DISTANCE_BAND_ORDER: dict[str, int] = {
    label: idx for idx, label in enumerate(DISTANCE_BAND_LABELS)
}


def _clean_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _validate_sector_labels(sector_labels: Sequence[str]) -> list[str]:
    if isinstance(sector_labels, (str, bytes)) or not isinstance(sector_labels, Sequence):
        raise ValueError("sector_labels must be a sequence of exactly 8 sector names.")
    if len(sector_labels) != 8:
        raise ValueError(f"sector_labels must have length 8, got {len(sector_labels)}.")
    labels: list[str] = []
    for lbl in sector_labels:
        if not isinstance(lbl, str) or not lbl.strip():
            raise ValueError(f"Each sector label must be a non-empty string, got {lbl!r}.")
        labels.append(lbl)
    if len(set(labels)) != 8:
        raise ValueError("sector_labels must contain 8 unique labels.")
    return labels


def _validate_min_events(min_events: int) -> int:
    if (
        isinstance(min_events, (bool, np.bool_))
        or not isinstance(min_events, (int, np.integer))
        or int(min_events) < 1
    ):
        raise ValueError(f"min_events must be an integer >= 1, got {min_events!r}.")
    return int(min_events)


def _validate_preset(preset: str) -> tuple[int, int]:
    if not isinstance(preset, str) or preset not in ZONE_PRESETS:
        raise ValueError(
            f"Unknown zone preset {preset!r}; expected one of {sorted(ZONE_PRESETS)}."
        )
    return ZONE_PRESETS[preset]


def _check_no_duplicate_columns(df: pd.DataFrame) -> None:
    if df.columns.has_duplicates:
        dupes = list(dict.fromkeys(df.columns[df.columns.duplicated()].tolist()))
        raise ValueError(f"Duplicate columns are not allowed: {dupes}")


def _to_float_1d(values: np.ndarray | Sequence[float]) -> np.ndarray:
    if values is None:
        raise ValueError("angles_deg cannot be None.")
    if isinstance(values, (pd.Series, pd.Index)) and pd.api.types.is_bool_dtype(values.dtype):
        raise ValueError("angles_deg must contain numeric angle values, not booleans.")
    arr = np.asarray(values)
    if arr.dtype == np.bool_:
        raise ValueError("angles_deg must contain numeric angle values, not booleans.")
    if arr.ndim == 0:
        arr = arr.reshape(1)
    elif arr.ndim > 1:
        arr = arr.ravel()
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.float64, copy=False)
    return pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)


def _empty_summary_df(columns: list[str]) -> pd.DataFrame:
    data: dict[str, pd.Series] = {}
    for col in columns:
        if col in _INT_SUMMARY_COLUMNS:
            data[col] = pd.Series(dtype="int64")
        elif col in _FLOAT_SUMMARY_COLUMNS:
            data[col] = pd.Series(dtype="float64")
        else:
            data[col] = pd.Series(dtype="object")
    return pd.DataFrame(data, columns=columns)


def _format_summary_df(rows: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    if not rows:
        return _empty_summary_df(columns)
    df = pd.DataFrame(rows, columns=columns)
    for col in columns:
        if col in _INT_SUMMARY_COLUMNS:
            df[col] = df[col].astype(np.int64)
        elif col in _FLOAT_SUMMARY_COLUMNS:
            df[col] = df[col].astype(np.float64)
        else:
            df[col] = df[col].astype(object)
    return df.reset_index(drop=True)


def assign_pitch_zones(
    df: pd.DataFrame,
    preset: str = "6x3",
    pitch: PitchGeometry | None = None,
) -> pd.DataFrame:
    """Assign each event to a 2D pitch grid zone (zone_col, zone_row, zone_id)."""
    n_cols, n_rows = _validate_preset(preset)
    pitch_geom = pitch if pitch is not None else PitchGeometry()
    length_m = float(pitch_geom.length_m)
    width_m = float(pitch_geom.width_m)
    if not (np.isfinite(length_m) and length_m > 0.0 and np.isfinite(width_m) and width_m > 0.0):
        raise ValueError(
            f"PitchGeometry dimensions must be finite and positive, got {length_m} x {width_m}."
        )

    _check_no_duplicate_columns(df)
    out = df.copy()
    if out.empty:
        out["zone_col"] = pd.Series(dtype="int64", index=out.index)
        out["zone_row"] = pd.Series(dtype="int64", index=out.index)
        out["zone_id"] = pd.Series(dtype="object", index=out.index)
        return out

    missing = [col for col in ("x_start", "y_start") if col not in out.columns]
    if missing:
        raise ValueError(f"Missing required columns for pitch zone assignment: {missing}")

    x = pd.to_numeric(out["x_start"], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    y = pd.to_numeric(out["y_start"], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    valid = np.isfinite(x) & np.isfinite(y)

    zone_col = np.full(len(out), -1, dtype=np.int64)
    zone_row = np.full(len(out), -1, dtype=np.int64)
    zone_id = np.full(len(out), "", dtype=object)

    if bool(np.any(valid)):
        x_clamped = np.clip(x[valid], 0.0, length_m)
        y_clamped = np.clip(y[valid], 0.0, width_m)
        cols = np.clip(np.floor(x_clamped * n_cols / length_m).astype(np.int64), 0, n_cols - 1)
        rows = np.clip(np.floor(y_clamped * n_rows / width_m).astype(np.int64), 0, n_rows - 1)
        zone_col[valid] = cols
        zone_row[valid] = rows
        valid_indices = np.flatnonzero(valid)
        for pos, c_idx, r_idx in zip(valid_indices.tolist(), cols.tolist(), rows.tolist()):
            zone_id[pos] = f"Z_C{c_idx}_R{r_idx}"

    out["zone_col"] = zone_col
    out["zone_row"] = zone_row
    out["zone_id"] = pd.Series(zone_id, index=out.index, dtype="object")
    return out


def assign_distance_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Assign each event to a canonical distance-to-goal band."""
    _check_no_duplicate_columns(df)
    out = df.copy()
    if out.empty:
        out["distance_band"] = pd.Series(dtype="object", index=out.index)
        return out

    if "dist_to_goal_m" not in out.columns:
        raise ValueError("Missing required column 'dist_to_goal_m' for distance band assignment.")

    dist = pd.to_numeric(out["dist_to_goal_m"], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    finite = np.isfinite(dist)
    tiny_neg = finite & (dist < 0.0) & (dist >= _NEG_DIST_NOISE_TOL)
    dist_adj = np.where(tiny_neg, 0.0, dist)
    valid = finite & (dist_adj >= 0.0)

    bands = np.full(len(out), "", dtype=object)
    if bool(np.any(valid)):
        edges = np.asarray(DISTANCE_BAND_EDGES, dtype=np.float64)
        bin_idx = np.searchsorted(edges, dist_adj[valid], side="right") - 1
        bin_idx = np.clip(bin_idx, 0, len(DISTANCE_BAND_LABELS) - 1)
        valid_indices = np.flatnonzero(valid)
        for pos, b_idx in zip(valid_indices.tolist(), bin_idx.tolist()):
            bands[pos] = DISTANCE_BAND_LABELS[b_idx]

    out["distance_band"] = pd.Series(bands, index=out.index, dtype="object")
    return out


def sector_counts_for_angles(
    angles_deg: np.ndarray | Sequence[float],
    sector_labels: Sequence[str] = ZONE_SECTOR_LABELS,
) -> np.ndarray:
    """Bucket finite angles (degrees) into 8 45-degree sectors centered on multiples of 45 degrees."""
    _validate_sector_labels(sector_labels)
    raw = _to_float_1d(angles_deg)
    finite = raw[np.isfinite(raw)]
    if finite.size == 0:
        return np.zeros(8, dtype=np.int64)
    sector_idx = np.floor(((finite % 360.0) + 22.5) / 45.0).astype(np.int64) % 8
    return np.bincount(sector_idx, minlength=8).astype(np.int64)


def compute_directional_consistency(
    angles_deg: np.ndarray | Sequence[float],
    event_types: np.ndarray | Sequence[str] | None = None,
    sector_labels: Sequence[str] = ZONE_SECTOR_LABELS,
    min_events: int = 5,
) -> dict[str, Any]:
    """Compute circular directional consistency statistics and 8-sector distribution."""
    labels = _validate_sector_labels(sector_labels)
    min_n = _validate_min_events(min_events)

    raw_angles = _to_float_1d(angles_deg)
    valid_mask = np.isfinite(raw_angles)

    valid_events: np.ndarray | None = None
    if event_types is not None:
        ev_arr = np.asarray(event_types, dtype=object)
        if ev_arr.ndim == 0:
            ev_arr = ev_arr.reshape(1)
        elif ev_arr.ndim > 1:
            ev_arr = ev_arr.ravel()
        if ev_arr.size != raw_angles.size:
            raise ValueError(
                f"event_types length ({ev_arr.size}) must match angles_deg length ({raw_angles.size})."
            )
        valid_events = ev_arr[valid_mask]

    valid_angles = raw_angles[valid_mask]
    n = int(valid_angles.size)

    if n == 0:
        return {
            "n_events": 0,
            "shot_share_pct": float("nan"),
            "mean_angle_deg": float("nan"),
            "resultant_length_r": float("nan"),
            "normalized_entropy": float("nan"),
            "dominant_direction": "",
            "dominant_share_pct": float("nan"),
            "sector_counts": {label: 0 for label in labels},
            "consistency_label": "Insufficient",
            "reliability_flag": "low_sample",
        }

    radians = np.deg2rad(valid_angles)
    c_mean = float(np.mean(np.cos(radians)))
    s_mean = float(np.mean(np.sin(radians)))
    r_raw = float(np.hypot(c_mean, s_mean))

    if r_raw < _ZERO_RESULTANT_TOL:
        resultant_r = 0.0
        mean_angle_deg = float("nan")
    else:
        resultant_r = float(np.clip(r_raw, 0.0, 1.0))
        angle_val = float(np.degrees(np.arctan2(s_mean, c_mean)))
        if angle_val <= -180.0 + _ZERO_RESULTANT_TOL:
            angle_val = 180.0
        elif abs(angle_val) <= _ZERO_RESULTANT_TOL:
            angle_val = 0.0
        mean_angle_deg = angle_val

    counts = sector_counts_for_angles(valid_angles, labels)
    probs = counts.astype(np.float64) / float(n)
    nonzero = probs > 0.0
    entropy = -float(np.sum(probs[nonzero] * np.log(probs[nonzero])))
    normalized_entropy = float(np.clip(entropy / np.log(8.0), 0.0, 1.0))
    if normalized_entropy == 0.0:
        normalized_entropy = 0.0

    dom_idx = int(np.argmax(counts))
    dominant_direction = labels[dom_idx]
    dominant_share_pct = float(100.0 * counts[dom_idx] / float(n))
    sector_counts = {label: int(cnt) for label, cnt in zip(labels, counts.tolist())}

    if valid_events is None:
        shot_share_pct = 0.0
    else:
        shot_count = sum(1 for ev in valid_events if _clean_str(ev).lower() == "shot")
        shot_share_pct = float(100.0 * shot_count / float(n))

    if resultant_r >= _HIGH_CONSISTENCY_R:
        consistency_label = "High"
    elif resultant_r >= _MODERATE_CONSISTENCY_R:
        consistency_label = "Moderate"
    else:
        consistency_label = "Low"

    reliability_flag = "reliable" if n >= min_n else "low_sample"

    return {
        "n_events": n,
        "shot_share_pct": shot_share_pct,
        "mean_angle_deg": mean_angle_deg,
        "resultant_length_r": resultant_r,
        "normalized_entropy": normalized_entropy,
        "dominant_direction": dominant_direction,
        "dominant_share_pct": dominant_share_pct,
        "sector_counts": sector_counts,
        "consistency_label": consistency_label,
        "reliability_flag": reliability_flag,
    }


def summarize_by_zone(
    normalized_df: pd.DataFrame,
    preset: str = "6x3",
    min_events: int = 5,
    group_by_team: bool = False,
    pitch: PitchGeometry | None = None,
) -> pd.DataFrame:
    """Aggregate directional consistency metrics per pitch zone using pitch_angle_deg."""
    _validate_preset(preset)
    min_n = _validate_min_events(min_events)
    _check_no_duplicate_columns(normalized_df)

    columns = ["team_label", *ZONE_SUMMARY_COLUMNS] if group_by_team else list(ZONE_SUMMARY_COLUMNS)
    if normalized_df.empty:
        return _empty_summary_df(columns)

    required = ["x_start", "y_start", "pitch_angle_deg"]
    if group_by_team:
        required.append("team_label")
    missing = [col for col in required if col not in normalized_df.columns]
    if missing:
        raise ValueError(f"Missing required columns for zone summary: {missing}")

    work = assign_pitch_zones(normalized_df, preset=preset, pitch=pitch)
    angles = pd.to_numeric(work["pitch_angle_deg"], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    valid_mask = (work["zone_col"].to_numpy() >= 0) & (work["zone_row"].to_numpy() >= 0) & np.isfinite(angles)

    if group_by_team:
        team_clean = work["team_label"].map(_clean_str)
        work["team_label"] = team_clean
        valid_mask = valid_mask & (team_clean.to_numpy() != "")

    work = work.loc[valid_mask].copy()
    if work.empty:
        return _empty_summary_df(columns)

    work["_angle_num"] = angles[valid_mask]
    has_event_type = "event_type" in work.columns
    group_cols = ["team_label", "zone_col", "zone_row", "zone_id"] if group_by_team else ["zone_col", "zone_row", "zone_id"]

    rows: list[dict[str, Any]] = []
    for keys, group in work.groupby(group_cols, sort=True):
        ev_arr = group["event_type"].to_numpy(dtype=object) if has_event_type else None
        stats = compute_directional_consistency(
            group["_angle_num"].to_numpy(dtype=np.float64),
            event_types=ev_arr,
            sector_labels=ZONE_SECTOR_LABELS,
            min_events=min_n,
        )
        if stats["n_events"] == 0:
            continue
        row: dict[str, Any] = {}
        if group_by_team:
            team_lbl, z_col, z_row, z_id = keys
            row["team_label"] = str(team_lbl)
        else:
            z_col, z_row, z_id = keys
        row["zone_id"] = str(z_id)
        row["zone_col"] = int(z_col)
        row["zone_row"] = int(z_row)
        for metric_col in _METRIC_COLUMNS:
            row[metric_col] = stats[metric_col]
        rows.append(row)

    sort_keys = ["team_label", "zone_col", "zone_row"] if group_by_team else ["zone_col", "zone_row"]
    rows.sort(key=lambda r: tuple(r[k] for k in sort_keys))
    return _format_summary_df(rows, columns)


def summarize_by_distance_band(
    normalized_df: pd.DataFrame,
    min_events: int = 5,
    group_by_team: bool = False,
) -> pd.DataFrame:
    """Aggregate directional consistency metrics per distance-to-goal band using goal_relative_folded_deg."""
    min_n = _validate_min_events(min_events)
    _check_no_duplicate_columns(normalized_df)

    columns = (
        ["team_label", *DISTANCE_SUMMARY_COLUMNS]
        if group_by_team
        else list(DISTANCE_SUMMARY_COLUMNS)
    )
    if normalized_df.empty:
        return _empty_summary_df(columns)

    required = ["dist_to_goal_m", "goal_relative_folded_deg"]
    if group_by_team:
        required.append("team_label")
    missing = [col for col in required if col not in normalized_df.columns]
    if missing:
        raise ValueError(f"Missing required columns for distance-band summary: {missing}")

    work = assign_distance_bands(normalized_df)
    angles = pd.to_numeric(work["goal_relative_folded_deg"], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    valid_mask = (work["distance_band"].to_numpy() != "") & np.isfinite(angles)

    if group_by_team:
        team_clean = work["team_label"].map(_clean_str)
        work["team_label"] = team_clean
        valid_mask = valid_mask & (team_clean.to_numpy() != "")

    work = work.loc[valid_mask].copy()
    if work.empty:
        return _empty_summary_df(columns)

    work["_angle_num"] = angles[valid_mask]
    has_event_type = "event_type" in work.columns
    group_by: list[str] | str = ["team_label", "distance_band"] if group_by_team else "distance_band"

    rows: list[dict[str, Any]] = []
    for keys, group in work.groupby(group_by, sort=False):
        ev_arr = group["event_type"].to_numpy(dtype=object) if has_event_type else None
        stats = compute_directional_consistency(
            group["_angle_num"].to_numpy(dtype=np.float64),
            event_types=ev_arr,
            sector_labels=DISTANCE_SECTOR_LABELS,
            min_events=min_n,
        )
        if stats["n_events"] == 0:
            continue
        row: dict[str, Any] = {}
        if group_by_team:
            team_lbl, band = keys
            row["team_label"] = str(team_lbl)
        else:
            band = keys
        row["distance_band"] = str(band)
        for metric_col in _METRIC_COLUMNS:
            row[metric_col] = stats[metric_col]
        rows.append(row)

    if group_by_team:
        rows.sort(key=lambda r: (r["team_label"], _DISTANCE_BAND_ORDER[r["distance_band"]]))
    else:
        rows.sort(key=lambda r: _DISTANCE_BAND_ORDER[r["distance_band"]])
    return _format_summary_df(rows, columns)
