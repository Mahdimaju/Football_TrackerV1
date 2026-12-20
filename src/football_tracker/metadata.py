from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from football_tracker.config import PitchGeometry
from football_tracker.events import RAW_EVENT_COLUMNS
from football_tracker.team import VALID_ATTACK_DIRS, AttackDirectionInference

METADATA_COLUMNS: list[str] = [
    "clip_id",
    "team_0_hex",
    "team_1_hex",
    "team_0_label",
    "team_1_label",
    "team_0_attack_dir",
    "direction_confidence",
    "direction_reason",
    "verified_by_user",
]

NORMALIZED_EVENT_COLUMNS: list[str] = RAW_EVENT_COLUMNS + [
    "team_label",
    "attack_dir",
    "direction_confidence",
    "verified_by_user",
    "x_start",
    "y_start",
    "x_end",
    "y_end",
    "dist_to_goal_m",
    "event_length_m",
    "pitch_angle_deg",
    "goal_relative_angle_deg",
    "goal_relative_folded_deg",
]

VALID_CONFIDENCE_LEVELS: frozenset[str] = frozenset({"high", "low"})
VALID_MIN_QUALITIES: frozenset[str] = frozenset({"high", "low", "all"})

_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_FALLBACK_SWATCH_HEX = "#808080"

_TRUE_STRINGS: frozenset[str] = frozenset({"true", "1", "1.0", "yes", "y", "t"})

_RAW_FLOAT_EVENT_COLUMNS: tuple[str, ...] = (
    "start_time_s",
    "end_time_s",
    "nearest_opponent_m",
    "ball_peak_speed_mps",
    "interpolated_ratio",
)

_INT_NORMALIZED_COLUMNS: frozenset[str] = frozenset(
    {
        "event_idx",
        "raw_team_id",
        "passer_track_id",
        "receiver_track_id",
        "start_frame",
        "end_frame",
    }
)
_FLOAT_NORMALIZED_COLUMNS: frozenset[str] = frozenset(
    {
        "start_time_s",
        "end_time_s",
        "x_start_raw",
        "y_start_raw",
        "x_end_raw",
        "y_end_raw",
        "nearest_opponent_m",
        "ball_peak_speed_mps",
        "interpolated_ratio",
        "x_start",
        "y_start",
        "x_end",
        "y_end",
        "dist_to_goal_m",
        "event_length_m",
        "pitch_angle_deg",
        "goal_relative_angle_deg",
        "goal_relative_folded_deg",
    }
)
_BOOL_NORMALIZED_COLUMNS: frozenset[str] = frozenset({"is_restart", "verified_by_user"})


def _parse_bool(value: Any) -> bool:
    """Safely parse boolean flags from Python, NumPy, Pandas, Excel, or Google Sheets CSV cells."""
    if value is None:
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value) != 0
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return False
        return float(value) != 0.0
    if isinstance(value, str):
        return value.strip().lower() in _TRUE_STRINGS
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return False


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


def _validate_hex_color(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Invalid hex color {value!r}; expected '#RRGGBB'.")
    cleaned = value.strip()
    if not _HEX_COLOR_RE.match(cleaned):
        raise ValueError(f"Invalid hex color {value!r}; expected '#RRGGBB'.")
    return cleaned.upper()


def _safe_hex_color(value: Any, fallback: str = _FALLBACK_SWATCH_HEX) -> str:
    if isinstance(value, str):
        cleaned = value.strip()
        if _HEX_COLOR_RE.match(cleaned):
            return cleaned.upper()
    return fallback


def _opposite_attack_dir(attack_dir: str) -> str:
    return "right_to_left" if attack_dir == "left_to_right" else "left_to_right"


def _empty_metadata_df() -> pd.DataFrame:
    data: dict[str, pd.Series] = {}
    for col in METADATA_COLUMNS:
        if col == "verified_by_user":
            data[col] = pd.Series(dtype="bool")
        else:
            data[col] = pd.Series(dtype="object")
    return pd.DataFrame(data, columns=METADATA_COLUMNS)


def _empty_normalized_events_df() -> pd.DataFrame:
    data: dict[str, pd.Series] = {}
    for col in NORMALIZED_EVENT_COLUMNS:
        if col in _INT_NORMALIZED_COLUMNS:
            data[col] = pd.Series(dtype="int64")
        elif col in _FLOAT_NORMALIZED_COLUMNS:
            data[col] = pd.Series(dtype="float64")
        elif col in _BOOL_NORMALIZED_COLUMNS:
            data[col] = pd.Series(dtype="bool")
        else:
            data[col] = pd.Series(dtype="object")
    return pd.DataFrame(data, columns=NORMALIZED_EVENT_COLUMNS)


def _read_existing_metadata(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return _empty_metadata_df()
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        return _empty_metadata_df()

    if df.empty and len(df.columns) == 0:
        return _empty_metadata_df()

    for col in METADATA_COLUMNS:
        if col not in df.columns:
            df[col] = False if col == "verified_by_user" else ""

    df = df[METADATA_COLUMNS].copy()
    df["clip_id"] = df["clip_id"].map(_clean_str)
    df["verified_by_user"] = df["verified_by_user"].map(_parse_bool).astype(bool)
    return df.reset_index(drop=True)


def _write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            df.to_csv(tmp_file, index=False)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def upsert_clip_metadata(
    metadata_path: str | Path,
    clip_id: str,
    team_hex: tuple[str, str],
    inference: AttackDirectionInference,
    overwrite_verified: bool = False,
) -> pd.DataFrame:
    """Insert or update a clip's metadata row atomically while preserving verified rows and custom labels."""
    if not isinstance(clip_id, str) or not clip_id.strip():
        raise ValueError(f"clip_id must be a non-empty string, got {clip_id!r}.")
    clip_id_clean = clip_id.strip()

    if isinstance(team_hex, (str, bytes)) or not isinstance(team_hex, Sequence) or len(team_hex) != 2:
        raise ValueError(f"team_hex must be a 2-tuple of '#RRGGBB' hex strings, got {team_hex!r}.")
    hex0 = _validate_hex_color(team_hex[0])
    hex1 = _validate_hex_color(team_hex[1])

    attack_dir = _clean_str(inference.team_0_attack_dir)
    if attack_dir not in VALID_ATTACK_DIRS:
        raise ValueError(
            f"team_0_attack_dir must be one of {sorted(VALID_ATTACK_DIRS)}, got {inference.team_0_attack_dir!r}."
        )

    confidence = _clean_str(inference.direction_confidence)
    if confidence not in VALID_CONFIDENCE_LEVELS:
        raise ValueError(
            f"direction_confidence must be one of {sorted(VALID_CONFIDENCE_LEVELS)}, got {inference.direction_confidence!r}."
        )

    reason = _clean_str(inference.direction_reason)
    default_t0_label = f"{clip_id_clean}_team_0"
    default_t1_label = f"{clip_id_clean}_team_1"

    path = Path(metadata_path)
    df = _read_existing_metadata(path)

    matches = df.index[df["clip_id"] == clip_id_clean].tolist()
    if matches:
        verified_matches = [idx for idx in matches if bool(df.at[idx, "verified_by_user"])]
        keep_idx = verified_matches[-1] if verified_matches else matches[-1]
        existing_row = df.loc[keep_idx].to_dict()
        existing_verified = bool(existing_row["verified_by_user"])

        if existing_verified and not overwrite_verified:
            new_row = {col: existing_row[col] for col in METADATA_COLUMNS}
            new_row["verified_by_user"] = True
        elif not overwrite_verified:
            existing_t0 = _clean_str(existing_row.get("team_0_label", ""))
            existing_t1 = _clean_str(existing_row.get("team_1_label", ""))
            t0_label = existing_t0 if (existing_t0 and existing_t0 != default_t0_label) else default_t0_label
            t1_label = existing_t1 if (existing_t1 and existing_t1 != default_t1_label) else default_t1_label
            new_row = {
                "clip_id": clip_id_clean,
                "team_0_hex": hex0,
                "team_1_hex": hex1,
                "team_0_label": t0_label,
                "team_1_label": t1_label,
                "team_0_attack_dir": attack_dir,
                "direction_confidence": confidence,
                "direction_reason": reason,
                "verified_by_user": False,
            }
        else:
            new_row = {
                "clip_id": clip_id_clean,
                "team_0_hex": hex0,
                "team_1_hex": hex1,
                "team_0_label": default_t0_label,
                "team_1_label": default_t1_label,
                "team_0_attack_dir": attack_dir,
                "direction_confidence": confidence,
                "direction_reason": reason,
                "verified_by_user": False,
            }

        target_idx = matches[0]
        for col in METADATA_COLUMNS:
            df.at[target_idx, col] = new_row[col]
        if len(matches) > 1:
            df = df.drop(index=matches[1:]).reset_index(drop=True)
    else:
        new_row_df = pd.DataFrame(
            [
                {
                    "clip_id": clip_id_clean,
                    "team_0_hex": hex0,
                    "team_1_hex": hex1,
                    "team_0_label": default_t0_label,
                    "team_1_label": default_t1_label,
                    "team_0_attack_dir": attack_dir,
                    "direction_confidence": confidence,
                    "direction_reason": reason,
                    "verified_by_user": False,
                }
            ],
            columns=METADATA_COLUMNS,
        )
        if df.empty:
            df = new_row_df
        else:
            df = pd.concat([df, new_row_df], ignore_index=True)

    df = df[METADATA_COLUMNS].reset_index(drop=True)
    df["verified_by_user"] = df["verified_by_user"].map(_parse_bool).astype(bool)
    _write_csv_atomic(df, path)
    return df


def _truncate_label(text: str, max_len: int = 24) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 1] + "…"


def _direction_arrow(attack_dir: str) -> str:
    if attack_dir == "left_to_right":
        return "→"
    if attack_dir == "right_to_left":
        return "←"
    return "?"


def render_team_swatches(
    metadata_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Render a compact PNG summary sheet of per-clip jersey colors, attack arrows, and review status."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    title = "Ringkasan Warna Jersey & Arah Serang per Klip (clip_metadata.csv)"

    if metadata_df is None or metadata_df.empty:
        fig = Figure(figsize=(10.0, 2.8))
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        try:
            fig.patch.set_facecolor("white")
            ax.set_facecolor("#F8FAFC")
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            ax.axis("off")
            ax.set_title(title, fontsize=12, fontweight="bold", color="#0F172A", pad=12, parse_math=False)
            ax.add_patch(
                FancyBboxPatch(
                    (0.05, 0.2),
                    0.90,
                    0.60,
                    boxstyle="round,pad=0.02,rounding_size=0.04",
                    facecolor="#F1F5F9",
                    edgecolor="#CBD5E1",
                    linewidth=1.2,
                )
            )
            ax.text(
                0.5,
                0.5,
                "Belum ada klip di clip_metadata.csv",
                ha="center",
                va="center",
                fontsize=11,
                color="#475569",
                parse_math=False,
            )
            fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
        finally:
            fig.clear()
        return out_path

    n_rows = len(metadata_df)
    fig_height = max(3.0, 1.45 + 0.62 * n_rows)
    fig = Figure(figsize=(12.2, fig_height))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    try:
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")
        ax.set_xlim(0.0, 12.2)
        ax.set_ylim(0.0, float(n_rows) + 1.15)
        ax.axis("off")

        ax.set_title(title, fontsize=13, fontweight="bold", color="#0F172A", pad=14, parse_math=False)

        header_y = float(n_rows) + 0.55
        ax.add_patch(
            FancyBboxPatch(
                (0.05, float(n_rows) + 0.15),
                12.10,
                0.80,
                boxstyle="round,pad=0.0,rounding_size=0.08",
                facecolor="#1E293B",
                edgecolor="none",
            )
        )
        headers = [
            (0.25, "Klip", "left"),
            (2.75, "Tim 0 & Arah Serang", "left"),
            (6.40, "Tim 1 & Arah Serang", "left"),
            (10.15, "Kepercayaan", "center"),
            (11.35, "Verifikasi", "center"),
        ]
        for x_pos, label, align in headers:
            ax.text(
                x_pos,
                header_y,
                label,
                ha=align,
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color="white",
            )

        for idx, (_, row) in enumerate(metadata_df.iterrows()):
            y_bottom = float(n_rows - 1 - idx) + 0.08
            y_mid = y_bottom + 0.42
            bg_color = "#FFFFFF" if idx % 2 == 0 else "#F8FAFC"
            ax.add_patch(
                FancyBboxPatch(
                    (0.05, y_bottom),
                    12.10,
                    0.84,
                    boxstyle="round,pad=0.0,rounding_size=0.04",
                    facecolor=bg_color,
                    edgecolor="#E2E8F0",
                    linewidth=0.8,
                )
            )

            clip_id = _clean_str(row.get("clip_id", "")) or f"clip_{idx}"
            t0_hex = _safe_hex_color(row.get("team_0_hex"))
            t1_hex = _safe_hex_color(row.get("team_1_hex"))
            t0_label = _clean_str(row.get("team_0_label", "")) or f"{clip_id}_team_0"
            t1_label = _clean_str(row.get("team_1_label", "")) or f"{clip_id}_team_1"
            t0_dir = _clean_str(row.get("team_0_attack_dir", "")).lower()
            t1_dir = _opposite_attack_dir(t0_dir) if t0_dir in VALID_ATTACK_DIRS else ""
            conf = _clean_str(row.get("direction_confidence", "")).lower()
            verified = _parse_bool(row.get("verified_by_user", False))

            ax.text(
                0.25,
                y_mid,
                _truncate_label(clip_id, 20),
                ha="left",
                va="center",
                fontsize=9.2,
                fontweight="bold",
                color="#0F172A",
                parse_math=False,
            )

            # Team 0 swatch + label + arrow
            ax.add_patch(
                FancyBboxPatch(
                    (2.75, y_mid - 0.24),
                    0.48,
                    0.48,
                    boxstyle="round,pad=0.0,rounding_size=0.08",
                    facecolor=t0_hex,
                    edgecolor="#334155",
                    linewidth=1.0,
                )
            )
            ax.text(
                3.38,
                y_mid + 0.11,
                f"{_truncate_label(t0_label, 20)}  {_direction_arrow(t0_dir)}",
                ha="left",
                va="center",
                fontsize=9.0,
                fontweight="semibold",
                color="#0F172A",
                parse_math=False,
            )
            ax.text(
                3.38,
                y_mid - 0.15,
                t0_hex,
                ha="left",
                va="center",
                fontsize=7.8,
                color="#64748B",
                family="monospace",
                parse_math=False,
            )

            # Team 1 swatch + label + arrow
            ax.add_patch(
                FancyBboxPatch(
                    (6.40, y_mid - 0.24),
                    0.48,
                    0.48,
                    boxstyle="round,pad=0.0,rounding_size=0.08",
                    facecolor=t1_hex,
                    edgecolor="#334155",
                    linewidth=1.0,
                )
            )
            ax.text(
                7.03,
                y_mid + 0.11,
                f"{_truncate_label(t1_label, 20)}  {_direction_arrow(t1_dir)}",
                ha="left",
                va="center",
                fontsize=9.0,
                fontweight="semibold",
                color="#0F172A",
                parse_math=False,
            )
            ax.text(
                7.03,
                y_mid - 0.15,
                t1_hex,
                ha="left",
                va="center",
                fontsize=7.8,
                color="#64748B",
                family="monospace",
                parse_math=False,
            )

            # Confidence badge
            if conf == "high":
                conf_bg, conf_fg, conf_text = "#DCFCE7", "#166534", "high"
            elif conf == "low":
                conf_bg, conf_fg, conf_text = "#FEF3C7", "#92400E", "low"
            else:
                conf_bg, conf_fg, conf_text = "#E2E8F0", "#475569", conf or "?"

            ax.add_patch(
                FancyBboxPatch(
                    (9.65, y_mid - 0.20),
                    1.00,
                    0.40,
                    boxstyle="round,pad=0.0,rounding_size=0.14",
                    facecolor=conf_bg,
                    edgecolor="none",
                )
            )
            ax.text(
                10.15,
                y_mid,
                conf_text,
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color=conf_fg,
                parse_math=False,
            )

            # Verification badge
            if verified:
                ver_bg, ver_fg, ver_text = "#DBEAFE", "#1D4ED8", "Terverifikasi"
            else:
                ver_bg, ver_fg, ver_text = "#F1F5F9", "#64748B", "Belum"

            ax.add_patch(
                FancyBboxPatch(
                    (10.80, y_mid - 0.20),
                    1.15,
                    0.40,
                    boxstyle="round,pad=0.0,rounding_size=0.14",
                    facecolor=ver_bg,
                    edgecolor="none",
                )
            )
            ax.text(
                11.375,
                y_mid,
                ver_text,
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="bold",
                color=ver_fg,
            )

        fig.text(
            0.5,
            0.01,
            "Keterangan: → = Kiri ke Kanan | ← = Kanan ke Kiri | Klip berstatus 'low' & 'Belum' dilewati default di Notebook 2",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#475569",
        )
        fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    finally:
        fig.clear()

    return out_path


def _normalize_angles_deg(angles: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    out = np.asarray(angles, dtype=np.float64).copy()
    if valid_mask is not None:
        out = np.where(valid_mask, out, np.nan)
    finite = np.isfinite(out)
    out = np.where(finite & (out <= -180.0), 180.0, out)
    out = np.where(finite & (out == 0.0), 0.0, out)
    return out


def normalize_events_with_metadata(
    raw_events_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    pitch: PitchGeometry | None = None,
    include_unverified_low_conf: bool = False,
    include_restarts: bool = False,
    min_quality: str = "high",
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Join raw events with clip_metadata, apply filtering and attack-direction mirroring, and compute dual angles."""
    min_quality_norm = _clean_str(min_quality).lower()
    if min_quality_norm not in VALID_MIN_QUALITIES:
        raise ValueError(
            f"min_quality must be one of {sorted(VALID_MIN_QUALITIES)}, got {min_quality!r}."
        )

    pitch_geom = pitch if pitch is not None else PitchGeometry()
    audit_report: dict[str, list[str]] = {
        "included_clips": [],
        "filtered_out_clips": [],
        "skipped_low_conf_clips": [],
        "missing_metadata_clips": [],
        "invalid_metadata_clips": [],
    }

    if raw_events_df.columns.has_duplicates:
        dupes = list(dict.fromkeys(raw_events_df.columns[raw_events_df.columns.duplicated()].tolist()))
        raise ValueError(f"Duplicate raw event columns are not allowed: {dupes}")
    if metadata_df is not None and metadata_df.columns.has_duplicates:
        dupes = list(dict.fromkeys(metadata_df.columns[metadata_df.columns.duplicated()].tolist()))
        raise ValueError(f"Duplicate metadata columns are not allowed: {dupes}")

    if raw_events_df.empty:
        return _empty_normalized_events_df(), audit_report

    missing_raw_cols = [col for col in RAW_EVENT_COLUMNS if col not in raw_events_df.columns]
    if missing_raw_cols:
        raise ValueError(f"Missing required raw event columns: {missing_raw_cols}")

    work = raw_events_df[RAW_EVENT_COLUMNS].copy()
    work["clip_id"] = work["clip_id"].map(_clean_str)
    unique_raw_clips = sorted(set(work["clip_id"].tolist()))

    meta_lookup: dict[str, dict[str, Any]] = {}
    if metadata_df is not None and not metadata_df.empty and "clip_id" in metadata_df.columns:
        for _, mrow in metadata_df.iterrows():
            cid = _clean_str(mrow.get("clip_id", ""))
            if not cid:
                continue
            row_dict = mrow.to_dict()
            existing = meta_lookup.get(cid)
            if (
                existing is None
                or _parse_bool(row_dict.get("verified_by_user", False))
                or not _parse_bool(existing.get("verified_by_user", False))
            ):
                meta_lookup[cid] = row_dict

    if not meta_lookup:
        audit_report["missing_metadata_clips"] = unique_raw_clips
        return _empty_normalized_events_df(), audit_report

    eligible_meta: dict[str, tuple[str, str, bool, str, str]] = {}
    eligible_clips: list[str] = []
    skipped_low_conf: list[str] = []
    missing_clips: list[str] = []
    invalid_clips: list[str] = []

    for cid in unique_raw_clips:
        mrow = meta_lookup.get(cid)
        if mrow is None:
            missing_clips.append(cid)
            continue

        t0_dir = _clean_str(mrow.get("team_0_attack_dir", "")).lower()
        conf = _clean_str(mrow.get("direction_confidence", "")).lower()
        verified = _parse_bool(mrow.get("verified_by_user", False))

        if t0_dir not in VALID_ATTACK_DIRS or conf not in VALID_CONFIDENCE_LEVELS:
            invalid_clips.append(cid)
            continue

        if conf == "low" and not verified and not include_unverified_low_conf:
            skipped_low_conf.append(cid)
            continue

        t0_label = _clean_str(mrow.get("team_0_label", "")) or f"{cid}_team_0"
        t1_label = _clean_str(mrow.get("team_1_label", "")) or f"{cid}_team_1"
        eligible_meta[cid] = (t0_dir, conf, verified, t0_label, t1_label)
        eligible_clips.append(cid)

    audit_report["skipped_low_conf_clips"] = sorted(skipped_low_conf)
    audit_report["missing_metadata_clips"] = sorted(missing_clips)
    audit_report["invalid_metadata_clips"] = sorted(invalid_clips)

    if not eligible_meta:
        return _empty_normalized_events_df(), audit_report

    work = work[work["clip_id"].isin(eligible_meta)].copy()

    # Validate raw_team_id in {0, 1}
    team_num = pd.to_numeric(work["raw_team_id"], errors="coerce").to_numpy(dtype=np.float64)
    valid_team = np.isfinite(team_num) & ((team_num == 0.0) | (team_num == 1.0))
    work = work.loc[valid_team].copy()
    if not work.empty:
        work["raw_team_id"] = team_num[valid_team].astype(np.int64)

        # Filter restarts safely (handles CSV strings like "True"/"False")
        work["is_restart"] = work["is_restart"].map(_parse_bool).astype(bool)
        if not include_restarts:
            work = work.loc[~work["is_restart"]].copy()

    if not work.empty:
        # Filter quality flag
        q_norm = work["quality_flag"].map(lambda v: _clean_str(v).lower())
        if min_quality_norm == "high":
            work = work.loc[q_norm == "high"].copy()
        elif min_quality_norm == "low":
            work = work.loc[q_norm.isin({"high", "low"})].copy()

    surviving_clips = sorted(set(work["clip_id"].tolist()))
    audit_report["included_clips"] = surviving_clips
    audit_report["filtered_out_clips"] = sorted(set(eligible_clips) - set(surviving_clips))

    if work.empty:
        return _empty_normalized_events_df(), audit_report

    # Attach clip metadata & team-specific attack direction
    team_labels: list[str] = []
    attack_dirs: list[str] = []
    confidences: list[str] = []
    verified_flags: list[bool] = []
    for cid, tid in zip(work["clip_id"].tolist(), work["raw_team_id"].tolist()):
        t0_dir, conf, verified, t0_label, t1_label = eligible_meta[cid]
        if tid == 0:
            team_labels.append(t0_label)
            attack_dirs.append(t0_dir)
        else:
            team_labels.append(t1_label)
            attack_dirs.append(_opposite_attack_dir(t0_dir))
        confidences.append(conf)
        verified_flags.append(verified)

    work["team_label"] = team_labels
    work["attack_dir"] = attack_dirs
    work["direction_confidence"] = confidences
    work["verified_by_user"] = np.asarray(verified_flags, dtype=bool)

    # Mirror right_to_left coordinates by 180-degree rotation around pitch center
    L = float(pitch_geom.length_m)
    W = float(pitch_geom.width_m)
    half_w = W / 2.0

    x_start_raw = pd.to_numeric(work["x_start_raw"], errors="coerce").to_numpy(dtype=np.float64)
    y_start_raw = pd.to_numeric(work["y_start_raw"], errors="coerce").to_numpy(dtype=np.float64)
    x_end_raw = pd.to_numeric(work["x_end_raw"], errors="coerce").to_numpy(dtype=np.float64)
    y_end_raw = pd.to_numeric(work["y_end_raw"], errors="coerce").to_numpy(dtype=np.float64)

    is_rtl = (work["attack_dir"] == "right_to_left").to_numpy(dtype=bool)
    x_start = np.where(is_rtl, L - x_start_raw, x_start_raw)
    y_start = np.where(is_rtl, W - y_start_raw, y_start_raw)
    x_end = np.where(is_rtl, L - x_end_raw, x_end_raw)
    y_end = np.where(is_rtl, W - y_end_raw, y_end_raw)

    gx = L - x_start
    gy = half_w - y_start
    dx = x_end - x_start
    dy = y_end - y_start

    dist_to_goal = np.hypot(gx, gy)
    event_length = np.hypot(dx, dy)

    valid_disp = np.isfinite(dx) & np.isfinite(dy) & ((dx != 0.0) | (dy != 0.0))
    pitch_angle_deg = _normalize_angles_deg(np.degrees(np.arctan2(-dy, dx)), valid_disp)

    valid_goal_vec = np.isfinite(gx) & np.isfinite(gy) & ((gx != 0.0) | (gy != 0.0))
    valid_goal_rel = valid_disp & valid_goal_vec
    cross = gx * dy - gy * dx
    dot = gx * dx + gy * dy
    goal_relative_angle_deg = _normalize_angles_deg(
        np.degrees(np.arctan2(cross, dot)),
        valid_goal_rel,
    )

    folded_raw = np.where(y_start > half_w, -goal_relative_angle_deg, goal_relative_angle_deg)
    goal_relative_folded_deg = _normalize_angles_deg(folded_raw, valid_goal_rel)

    work["x_start_raw"] = x_start_raw
    work["y_start_raw"] = y_start_raw
    work["x_end_raw"] = x_end_raw
    work["y_end_raw"] = y_end_raw
    work["x_start"] = x_start
    work["y_start"] = y_start
    work["x_end"] = x_end
    work["y_end"] = y_end
    work["dist_to_goal_m"] = dist_to_goal
    work["event_length_m"] = event_length
    work["pitch_angle_deg"] = pitch_angle_deg
    work["goal_relative_angle_deg"] = goal_relative_angle_deg
    work["goal_relative_folded_deg"] = goal_relative_folded_deg

    for col in _RAW_FLOAT_EVENT_COLUMNS:
        work[col] = pd.to_numeric(work[col], errors="coerce").astype(np.float64)

    for col in _INT_NORMALIZED_COLUMNS:
        if col != "raw_team_id":
            vals = pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=np.float64)
            if bool(np.all(np.isfinite(vals))) and bool(np.all(np.floor(vals) == vals)):
                work[col] = vals.astype(np.int64)

    work = work[NORMALIZED_EVENT_COLUMNS].reset_index(drop=True)
    return work, audit_report
