from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, Rectangle

from football_tracker.analytics import (
    DISTANCE_BAND_LABELS,
    DISTANCE_SECTOR_LABELS,
    ZONE_PRESETS,
    ZONE_SECTOR_LABELS,
    assign_distance_bands,
    assign_pitch_zones,
    sector_counts_for_angles,
)
from football_tracker.config import PitchGeometry

_EMPTY_MESSAGE = "Belum ada event yang memenuhi filter"

_EVENT_STYLES: dict[str, dict[str, Any]] = {
    "pass_completed": {
        "label": "Operan Sukses",
        "color": "#00E5FF",
        "lw": 1.6,
        "alpha": 0.85,
        "ls": "-",
        "zorder": 3,
    },
    "pass_incomplete": {
        "label": "Operan Gagal",
        "color": "#FFB300",
        "lw": 1.6,
        "alpha": 0.85,
        "ls": "-",
        "zorder": 3,
    },
    "shot": {
        "label": "Tendangan",
        "color": "#FF1744",
        "lw": 2.3,
        "alpha": 0.95,
        "ls": "-",
        "zorder": 4,
    },
    "unresolved": {
        "label": "Belum Pasti",
        "color": "#CFD8DC",
        "lw": 1.2,
        "alpha": 0.65,
        "ls": "--",
        "zorder": 2,
    },
}

_LOW_SAMPLE_COLOR = "#B0BEC5"
_LOW_SAMPLE_EDGE = "#455A64"
_ROSE_COLOR = "#00897B"

_BGR_TEAM_0 = (0, 110, 255)
_BGR_TEAM_1 = (255, 220, 60)
_BGR_REFEREE = (0, 215, 255)
_BGR_UNKNOWN = (220, 220, 220)
_BGR_BALL_FILL = (255, 255, 255)
_BGR_BALL_EDGE = (0, 0, 255)
_BGR_TRAIL = (0, 255, 255)
_BGR_RADAR_PITCH = (38, 92, 34)


def _create_figure(figsize: tuple[float, float], facecolor: str = "#FFFFFF") -> Figure:
    fig = Figure(figsize=figsize, facecolor=facecolor)
    FigureCanvasAgg(fig)
    return fig


def _save_figure(fig: Figure, save_path: str | Path | None) -> None:
    if save_path is None:
        return
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")


def _placeholder_figure(
    title: str,
    message: str = _EMPTY_MESSAGE,
    *,
    with_pitch: bool = False,
    preset: str | None = None,
    pitch: PitchGeometry | None = None,
) -> Figure:
    fig = _create_figure((10.0, 6.2) if with_pitch else (9.0, 4.5))
    ax = fig.add_subplot(111)
    if with_pitch:
        pitch_geom = pitch if pitch is not None else PitchGeometry()
        draw_pitch_2d(ax, pitch=pitch_geom)
        if preset is not None and preset in ZONE_PRESETS:
            _draw_zone_grid_lines(ax, preset=preset, pitch=pitch_geom)
        ax.text(
            pitch_geom.length_m / 2.0,
            pitch_geom.width_m / 2.0,
            message,
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color="#FFFFFF",
            parse_math=False,
            zorder=10,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#1B5E20", edgecolor="#FFFFFF", alpha=0.92),
        )
    else:
        ax.set_facecolor("#F5F7F9")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#CFD8DC")
        ax.text(
            0.5,
            0.5,
            message,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color="#37474F",
            parse_math=False,
        )
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12, parse_math=False)
    return fig


def _draw_zone_grid_lines(ax: Axes, preset: str, pitch: PitchGeometry) -> None:
    n_cols, n_rows = ZONE_PRESETS[preset]
    cell_w = pitch.length_m / n_cols
    cell_h = pitch.width_m / n_rows
    for c in range(1, n_cols):
        ax.plot(
            [c * cell_w, c * cell_w],
            [0.0, pitch.width_m],
            color="#FFFFFF",
            alpha=0.45,
            linewidth=0.9,
            linestyle="--",
            zorder=3,
        )
    for r in range(1, n_rows):
        ax.plot(
            [0.0, pitch.length_m],
            [r * cell_h, r * cell_h],
            color="#FFFFFF",
            alpha=0.45,
            linewidth=0.9,
            linestyle="--",
            zorder=3,
        )


def _unique_team_labels(df: pd.DataFrame) -> list[str]:
    if "team_label" not in df.columns or df.empty:
        return []
    cleaned = [_safe_str(v) for v in df["team_label"].tolist()]
    return list(dict.fromkeys(c for c in cleaned if c))


def _single_team_label(df: pd.DataFrame) -> str | None:
    unique = _unique_team_labels(df)
    return unique[0] if len(unique) == 1 else None


def _check_single_group_summary(df: pd.DataFrame, key_cols: list[str], name: str) -> None:
    teams = _unique_team_labels(df)
    if len(teams) > 1:
        raise ValueError(
            f"{name} contains multiple team_label values ({sorted(teams)}); "
            "filter to a single team before plotting."
        )
    if df.duplicated(subset=key_cols).any():
        raise ValueError(
            f"Duplicate {tuple(key_cols)} rows detected in {name}; "
            "filter to a single team/group before plotting."
        )


def _check_matching_single_team(
    normalized_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    summary_name: str,
) -> None:
    norm_teams = _unique_team_labels(normalized_df)
    if len(norm_teams) > 1:
        raise ValueError(
            f"normalized_df contains multiple team_label values ({sorted(norm_teams)}); "
            "filter to a single team before plotting."
        )
    sum_teams = _unique_team_labels(summary_df)
    if len(sum_teams) == 1 and len(norm_teams) == 1 and sum_teams[0] != norm_teams[0]:
        raise ValueError(
            f"team_label mismatch between {summary_name} ({sum_teams[0]!r}) "
            f"and normalized_df ({norm_teams[0]!r})."
        )


def _validate_preset(preset: str) -> tuple[int, int]:
    if not isinstance(preset, str) or preset not in ZONE_PRESETS:
        raise ValueError(
            f"Unknown zone preset {preset!r}; expected one of {sorted(ZONE_PRESETS)}."
        )
    return ZONE_PRESETS[preset]


def _format_polar_title(
    header: str,
    n_events: int,
    resultant_r: float | None,
    shot_share_pct: float | None,
    dominant_direction: Any,
    reliability_flag: Any,
) -> str:
    low_tag = " [low_sample]" if _safe_str(reliability_flag).lower() == "low_sample" else ""
    r_str = f"{resultant_r:.2f}" if (resultant_r is not None and np.isfinite(resultant_r)) else "-"
    shot_str = f"{shot_share_pct:.0f}%" if (shot_share_pct is not None and np.isfinite(shot_share_pct)) else "-"
    dom_str = _safe_str(dominant_direction) or "-"
    return f"{header}{low_tag}\nn={n_events} | R={r_str} | Shot={shot_str}\nDom: {dom_str}"


def _draw_polar_rose(
    ax: Axes,
    counts: np.ndarray,
    sector_labels: list[str],
    *,
    theta_zero: str,
    is_low_sample: bool,
    title: str,
) -> None:
    ax.set_theta_zero_location(theta_zero)
    ax.set_theta_direction(1)
    theta = np.deg2rad(np.arange(8, dtype=np.float64) * 45.0)
    width = np.deg2rad(45.0) * 0.90

    facecolor = _LOW_SAMPLE_COLOR if is_low_sample else _ROSE_COLOR
    edgecolor = _LOW_SAMPLE_EDGE if is_low_sample else "#004D40"
    hatch = "///" if is_low_sample else None

    ax.bar(
        theta,
        counts,
        width=width,
        align="center",
        color=facecolor,
        edgecolor=edgecolor,
        linewidth=0.8,
        alpha=0.85,
        hatch=hatch,
    )
    ax.set_xticks(theta)
    ax.set_xticklabels(sector_labels, fontsize=7.5)
    max_count = int(np.max(counts)) if counts.size else 0
    if max_count > 0:
        ax.set_ylim(0, max_count * 1.18)
        ticks = sorted({max(1, int(round(max_count * f))) for f in (0.5, 1.0)})
        ax.set_yticks(ticks)
        ax.tick_params(axis="y", labelsize=7)
    else:
        ax.set_ylim(0, 1)
        ax.set_yticks([])
    ax.set_title(title, fontsize=9, pad=14, parse_math=False)


def _infer_zone_preset(normalized_df: pd.DataFrame, zone_summary_df: pd.DataFrame) -> str:
    if "zone_col" in zone_summary_df.columns and not zone_summary_df.empty:
        cols = pd.to_numeric(zone_summary_df["zone_col"], errors="coerce").dropna()
        if not cols.empty and int(cols.max()) >= 3:
            return "6x3"

    if (
        not normalized_df.empty
        and {"x_start", "y_start"}.issubset(normalized_df.columns)
        and {"zone_id", "n_events"}.issubset(zone_summary_df.columns)
    ):
        expected: dict[str, int] = {}
        for r in zone_summary_df.to_dict("records"):
            n_val = _safe_int(r.get("n_events"))
            z_id = _safe_str(r.get("zone_id"))
            if z_id and n_val is not None and n_val > 0:
                expected[z_id] = n_val
        if expected:
            best_preset = "6x3"
            best_error = float("inf")
            for candidate in ("6x3", "3x3"):
                zoned = assign_pitch_zones(normalized_df, preset=candidate)
                if "pitch_angle_deg" in zoned.columns:
                    valid_ang = np.isfinite(
                        pd.to_numeric(zoned["pitch_angle_deg"], errors="coerce").to_numpy(
                            dtype=np.float64, na_value=np.nan
                        )
                    )
                    zoned = zoned.loc[valid_ang]
                actual_counts = zoned.loc[zoned["zone_id"] != "", "zone_id"].value_counts().to_dict()
                all_ids = set(expected) | set(actual_counts)
                error = sum(abs(expected.get(z, 0) - int(actual_counts.get(z, 0))) for z in all_ids)
                if error < best_error:
                    best_error = error
                    best_preset = candidate
            return best_preset

    return "6x3"


def draw_pitch_2d(
    ax: Axes,
    pitch: PitchGeometry | None = None,
    line_color: str = "#FFFFFF",
    pitch_color: str = "#2E7D32",
) -> Axes:
    """Draw a FIFA pitch with x in [0, length_m] left->right and y=0 at top (+90 deg points up)."""
    p = pitch if pitch is not None else PitchGeometry()
    L = float(p.length_m)
    W = float(p.width_m)
    PBL = float(p.penalty_box_length_m)
    PBW = float(p.penalty_box_width_m)
    GBL = float(p.goal_box_length_m)
    GBW = float(p.goal_box_width_m)
    CCR = float(p.centre_circle_radius_m)
    PSD = float(p.penalty_spot_distance_m)
    GW = float(p.goal_width_m)

    ax.set_facecolor(pitch_color)
    lw = 1.4

    # Outer boundary, halfway line, and boxes
    ax.add_patch(Rectangle((0.0, 0.0), L, W, fill=False, edgecolor=line_color, lw=lw, zorder=1))
    ax.plot([L / 2.0, L / 2.0], [0.0, W], color=line_color, lw=lw, zorder=1)
    ax.add_patch(Circle((L / 2.0, W / 2.0), CCR, fill=False, edgecolor=line_color, lw=lw, zorder=1))
    ax.add_patch(Circle((L / 2.0, W / 2.0), 0.45, facecolor=line_color, edgecolor=line_color, zorder=1))

    for x_pb in (0.0, L - PBL):
        ax.add_patch(
            Rectangle(
                (x_pb, (W - PBW) / 2.0), PBL, PBW, fill=False, edgecolor=line_color, lw=lw, zorder=1
            )
        )
    for x_gb in (0.0, L - GBL):
        ax.add_patch(
            Rectangle(
                (x_gb, (W - GBW) / 2.0), GBL, GBW, fill=False, edgecolor=line_color, lw=lw, zorder=1
            )
        )

    for x_spot in (PSD, L - PSD):
        ax.add_patch(Circle((x_spot, W / 2.0), 0.38, facecolor=line_color, edgecolor=line_color, zorder=1))

    if CCR > 0.0:
        ratio = (PBL - PSD) / CCR
        if abs(ratio) < 1.0:
            half_deg = math.degrees(math.acos(ratio))
            ax.add_patch(
                Arc(
                    (PSD, W / 2.0),
                    2.0 * CCR,
                    2.0 * CCR,
                    angle=0.0,
                    theta1=-half_deg,
                    theta2=half_deg,
                    color=line_color,
                    lw=lw,
                    zorder=1,
                )
            )
            ax.add_patch(
                Arc(
                    (L - PSD, W / 2.0),
                    2.0 * CCR,
                    2.0 * CCR,
                    angle=0.0,
                    theta1=180.0 - half_deg,
                    theta2=180.0 + half_deg,
                    color=line_color,
                    lw=lw,
                    zorder=1,
                )
            )

    goal_depth = 2.0
    ax.add_patch(
        Rectangle(
            (-goal_depth, (W - GW) / 2.0),
            goal_depth,
            GW,
            fill=False,
            edgecolor=line_color,
            lw=lw,
            zorder=1,
        )
    )
    ax.add_patch(
        Rectangle(
            (L, (W - GW) / 2.0),
            goal_depth,
            GW,
            fill=False,
            edgecolor=line_color,
            lw=lw,
            zorder=1,
        )
    )

    pad_x = max(3.5, 0.035 * L)
    pad_y = max(3.0, 0.045 * W)
    ax.set_xlim(-pad_x, L + pad_x)
    # Set bottom > top directly so y=0 stays at top even across repeated calls.
    ax.set_ylim(W + pad_y, -pad_y)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def plot_event_vector_map(
    normalized_df: pd.DataFrame,
    save_path: str | Path | None = None,
    title: str = "Peta Arah Operan & Tendangan (Ternormalisasi Kiri -> Kanan)",
) -> Figure:
    """Plot normalized left->right pass and shot vectors colored by event_type."""
    if normalized_df.empty:
        fig = _placeholder_figure(title=title, with_pitch=True)
        _save_figure(fig, save_path)
        return fig

    required = ("x_start", "y_start", "x_end", "y_end")
    missing = [col for col in required if col not in normalized_df.columns]
    if missing:
        raise ValueError(f"Missing required columns for event vector map: {missing}")

    xs = pd.to_numeric(normalized_df["x_start"], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    ys = pd.to_numeric(normalized_df["y_start"], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    xe = pd.to_numeric(normalized_df["x_end"], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    ye = pd.to_numeric(normalized_df["y_end"], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    valid = np.isfinite(xs) & np.isfinite(ys) & np.isfinite(xe) & np.isfinite(ye)

    if not bool(np.any(valid)):
        fig = _placeholder_figure(title=title, with_pitch=True)
        _save_figure(fig, save_path)
        return fig

    fig = _create_figure((11.0, 7.0))
    ax = fig.add_subplot(111)
    draw_pitch_2d(ax)

    raw_types = (
        normalized_df["event_type"].to_numpy(dtype=object)
        if "event_type" in normalized_df.columns
        else np.full(len(normalized_df), "unresolved", dtype=object)
    )
    mapped_types = [
        t if (t := _safe_str(val).lower()) in _EVENT_STYLES else "unresolved" for val in raw_types
    ]

    counts: dict[str, int] = {key: 0 for key in _EVENT_STYLES}
    for idx in np.flatnonzero(valid):
        ev_type = mapped_types[idx]
        style = _EVENT_STYLES[ev_type]
        counts[ev_type] += 1
        x0, y0, x1, y1 = float(xs[idx]), float(ys[idx]), float(xe[idx]), float(ye[idx])
        if math.hypot(x1 - x0, y1 - y0) < 1e-6:
            ax.scatter(
                [x0],
                [y0],
                s=22,
                color=style["color"],
                alpha=style["alpha"],
                zorder=style["zorder"],
            )
        else:
            ax.annotate(
                "",
                xy=(x1, y1),
                xytext=(x0, y0),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=style["color"],
                    lw=style["lw"],
                    alpha=style["alpha"],
                    linestyle=style["ls"],
                    shrinkA=0,
                    shrinkB=0,
                    mutation_scale=11,
                ),
                zorder=style["zorder"],
            )

    handles = [
        Line2D(
            [0],
            [0],
            color=style["color"],
            lw=style["lw"],
            linestyle=style["ls"],
            label=f"{style['label']} ({counts[ev_key]})",
        )
        for ev_key, style in _EVENT_STYLES.items()
    ]
    legend = ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        frameon=True,
        facecolor="#F5F7F9",
        edgecolor="#CFD8DC",
        fontsize=9.5,
    )
    for txt in legend.get_texts():
        txt.set_parse_math(False)

    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12, parse_math=False)
    _save_figure(fig, save_path)
    return fig


def plot_zone_consistency_map(
    zone_summary_df: pd.DataFrame,
    preset: str = "6x3",
    save_path: str | Path | None = None,
) -> Figure:
    """Plot pitch-zone directional consistency heatmap (R) with mean-direction arrows."""
    n_cols, n_rows = _validate_preset(preset)
    pitch = PitchGeometry()
    base_title = f"Peta Konsistensi Arah per Zona ({preset})"

    if zone_summary_df.empty:
        fig = _placeholder_figure(title=base_title, with_pitch=True, preset=preset, pitch=pitch)
        _save_figure(fig, save_path)
        return fig

    required = (
        "zone_col",
        "zone_row",
        "n_events",
        "resultant_length_r",
        "mean_angle_deg",
        "reliability_flag",
    )
    missing = [col for col in required if col not in zone_summary_df.columns]
    if missing:
        raise ValueError(f"Missing required columns for zone consistency map: {missing}")

    _check_single_group_summary(zone_summary_df, ["zone_col", "zone_row"], "zone_summary_df")

    populated = zone_summary_df.loc[
        pd.to_numeric(zone_summary_df["n_events"], errors="coerce").fillna(0) > 0
    ]
    if populated.empty:
        fig = _placeholder_figure(title=base_title, with_pitch=True, preset=preset, pitch=pitch)
        _save_figure(fig, save_path)
        return fig

    team_lbl = _single_team_label(populated)
    title = f"{base_title} - {team_lbl}" if team_lbl else base_title

    fig = _create_figure((11.6, 7.0))
    ax = fig.add_subplot(111)
    draw_pitch_2d(ax, pitch=pitch)
    _draw_zone_grid_lines(ax, preset=preset, pitch=pitch)

    cell_w = pitch.length_m / n_cols
    cell_h = pitch.width_m / n_rows
    cmap = matplotlib.colormaps["YlGn"]
    norm = Normalize(vmin=0.0, vmax=1.0)
    max_arrow = 0.34 * min(cell_w, cell_h)
    has_low_sample = False

    cell_map: dict[tuple[int, int], dict[str, Any]] = {}
    for row in populated.to_dict("records"):
        c_val = _safe_int(row.get("zone_col"))
        r_val = _safe_int(row.get("zone_row"))
        if c_val is None or r_val is None or not (0 <= c_val < n_cols and 0 <= r_val < n_rows):
            raise ValueError(
                f"Zone ({c_val}, {r_val}) is out of bounds for preset {preset!r} "
                f"({n_cols} cols x {n_rows} rows); check that zone_summary_df matches preset."
            )
        cell_map[(c_val, r_val)] = row

    for col in range(n_cols):
        for row_idx in range(n_rows):
            record = cell_map.get((col, row_idx))
            if record is None:
                continue
            n_ev = _safe_int(record.get("n_events")) or 0
            r_num = _safe_float(record.get("resultant_length_r"))
            mean_deg = _safe_float(record.get("mean_angle_deg"))
            is_low = _safe_str(record.get("reliability_flag")).lower() == "low_sample"

            x0 = col * cell_w
            y0 = row_idx * cell_h
            cx = x0 + cell_w / 2.0
            cy = y0 + cell_h / 2.0

            if is_low:
                has_low_sample = True
                ax.add_patch(
                    Rectangle(
                        (x0, y0),
                        cell_w,
                        cell_h,
                        facecolor=_LOW_SAMPLE_COLOR,
                        edgecolor=_LOW_SAMPLE_EDGE,
                        linewidth=1.0,
                        hatch="///",
                        alpha=0.80,
                        zorder=2,
                    )
                )
                fg_color = "#1C2833"
            else:
                r_clamped = float(np.clip(r_num, 0.0, 1.0)) if r_num is not None else 0.0
                facecolor = cmap(norm(r_clamped)) if r_num is not None else _LOW_SAMPLE_COLOR
                ax.add_patch(
                    Rectangle(
                        (x0, y0),
                        cell_w,
                        cell_h,
                        facecolor=facecolor,
                        edgecolor="#FFFFFF",
                        linewidth=1.0,
                        alpha=0.78,
                        zorder=2,
                    )
                )
                fg_color = "#FFFFFF" if (r_num is not None and r_clamped >= 0.65) else "#111111"

            if mean_deg is not None and r_num is not None and r_num > 1e-6:
                arrow_len = max_arrow * float(np.clip(r_num, 0.0, 1.0))
                rad = math.radians(mean_deg)
                # Inverted y-axis: positive pitch angle (+90 deg Left) points toward smaller y.
                dx = arrow_len * math.cos(rad)
                dy = -arrow_len * math.sin(rad)
                ay = cy - 0.10 * cell_h
                ax.annotate(
                    "",
                    xy=(cx + 0.5 * dx, ay + 0.5 * dy),
                    xytext=(cx - 0.5 * dx, ay - 0.5 * dy),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=fg_color,
                        lw=2.0,
                        shrinkA=0,
                        shrinkB=0,
                        mutation_scale=12,
                    ),
                    zorder=4,
                )

            r_text = f"{r_num:.2f}" if r_num is not None else "-"
            ax.text(
                cx,
                cy + 0.25 * cell_h,
                f"n={n_ev}\nR={r_text}",
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="bold",
                color=fg_color,
                parse_math=False,
                zorder=5,
            )

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.030, pad=0.025)
    cbar.set_label("Skor Konsistensi Arah (R)", fontsize=10, parse_math=False)

    if has_low_sample:
        legend = ax.legend(
            handles=[
                Rectangle(
                    (0, 0),
                    1,
                    1,
                    facecolor=_LOW_SAMPLE_COLOR,
                    edgecolor=_LOW_SAMPLE_EDGE,
                    hatch="///",
                    label="Sampel rendah (low_sample)",
                )
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.02),
            frameon=True,
            facecolor="#F5F7F9",
            edgecolor="#CFD8DC",
            fontsize=9,
        )
        for txt in legend.get_texts():
            txt.set_parse_math(False)

    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12, parse_math=False)
    _save_figure(fig, save_path)
    return fig


def plot_zone_rose_grid(
    normalized_df: pd.DataFrame,
    zone_summary_df: pd.DataFrame,
    top_k: int = 6,
    save_path: str | Path | None = None,
    preset: str | None = None,
) -> Figure:
    """Plot polar directional rose charts for the top_k most populated pitch zones."""
    if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or int(top_k) < 1:
        raise ValueError(f"top_k must be an integer >= 1, got {top_k!r}.")
    if preset is not None:
        _validate_preset(preset)

    base_title = f"Distribusi Arah per Zona (Top {int(top_k)})"
    if normalized_df.empty or zone_summary_df.empty:
        fig = _placeholder_figure(title=base_title, with_pitch=False)
        _save_figure(fig, save_path)
        return fig

    missing = [col for col in ("zone_id", "n_events") if col not in zone_summary_df.columns]
    if missing:
        raise ValueError(f"Missing required columns for zone rose grid: {missing}")

    _check_single_group_summary(zone_summary_df, ["zone_id"], "zone_summary_df")
    _check_matching_single_team(normalized_df, zone_summary_df, "zone_summary_df")

    summary = zone_summary_df.copy()
    n_num = pd.to_numeric(summary["n_events"], errors="coerce")
    summary["_n_num"] = n_num
    summary = summary.loc[np.isfinite(n_num.to_numpy(dtype=np.float64, na_value=np.nan)) & (n_num > 0)].copy()
    if summary.empty:
        fig = _placeholder_figure(title=base_title, with_pitch=False)
        _save_figure(fig, save_path)
        return fig

    chosen_preset = preset if preset is not None else _infer_zone_preset(normalized_df, summary)
    zoned_df = assign_pitch_zones(normalized_df, preset=chosen_preset)

    summary = summary.sort_values(
        by=["_n_num", "zone_id"], ascending=[False, True], kind="mergesort"
    ).head(int(top_k))

    n_plots = len(summary)
    ncols = min(3, n_plots)
    nrows = math.ceil(n_plots / ncols)
    fig = _create_figure((4.6 * ncols, 4.4 * nrows))

    for idx, row in enumerate(summary.to_dict("records")):
        ax = fig.add_subplot(nrows, ncols, idx + 1, projection="polar")
        z_id = str(row["zone_id"])
        sub = zoned_df.loc[zoned_df["zone_id"] == z_id]
        angles = sub["pitch_angle_deg"] if "pitch_angle_deg" in sub.columns else []
        counts = sector_counts_for_angles(angles, ZONE_SECTOR_LABELS)
        sub_title = _format_polar_title(
            z_id,
            int(row["_n_num"]),
            _safe_float(row.get("resultant_length_r")),
            _safe_float(row.get("shot_share_pct")),
            row.get("dominant_direction", ""),
            row.get("reliability_flag", ""),
        )
        _draw_polar_rose(
            ax,
            counts,
            ZONE_SECTOR_LABELS,
            theta_zero="E",
            is_low_sample=_safe_str(row.get("reliability_flag")).lower() == "low_sample",
            title=sub_title,
        )

    team_lbl = _single_team_label(summary)
    sup_title = f"{base_title} ({chosen_preset}) - {team_lbl}" if team_lbl else f"{base_title} ({chosen_preset})"
    fig.suptitle(sup_title, fontsize=13, fontweight="bold", y=0.98, parse_math=False)
    fig.subplots_adjust(hspace=0.58, wspace=0.45, top=0.82 if nrows == 1 else 0.86, bottom=0.06, left=0.07, right=0.93)
    _save_figure(fig, save_path)
    return fig


def plot_distance_band_roses(
    normalized_df: pd.DataFrame,
    dist_summary_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> Figure:
    """Plot polar directional rose charts across canonical distance-to-goal bands."""
    base_title = "Distribusi Arah per Jarak ke Gawang (Terlipat Terhadap Gawang)"
    if normalized_df.empty or dist_summary_df.empty:
        fig = _placeholder_figure(title=base_title, with_pitch=False)
        _save_figure(fig, save_path)
        return fig

    missing = [col for col in ("distance_band", "n_events") if col not in dist_summary_df.columns]
    if missing:
        raise ValueError(f"Missing required columns for distance-band roses: {missing}")

    _check_single_group_summary(dist_summary_df, ["distance_band"], "dist_summary_df")
    _check_matching_single_team(normalized_df, dist_summary_df, "dist_summary_df")

    summary_map: dict[str, dict[str, Any]] = {}
    for row in dist_summary_df.to_dict("records"):
        band = _safe_str(row.get("distance_band"))
        n_val = _safe_int(row.get("n_events"))
        if band in DISTANCE_BAND_LABELS and n_val is not None and n_val > 0:
            summary_map[band] = row

    if not summary_map:
        fig = _placeholder_figure(title=base_title, with_pitch=False)
        _save_figure(fig, save_path)
        return fig

    banded_df = assign_distance_bands(normalized_df)
    team_lbl = _single_team_label(dist_summary_df) or _single_team_label(normalized_df)
    sup_title = f"{base_title} - {team_lbl}" if team_lbl else base_title

    fig = _create_figure((14.5, 9.2))
    for idx, band in enumerate(DISTANCE_BAND_LABELS):
        ax = fig.add_subplot(2, 3, idx + 1, projection="polar")
        row = summary_map.get(band)
        if row is None:
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(1)
            theta = np.deg2rad(np.arange(8, dtype=np.float64) * 45.0)
            ax.set_xticks(theta)
            ax.set_xticklabels(DISTANCE_SECTOR_LABELS, fontsize=7.5)
            ax.set_ylim(0, 1)
            ax.set_yticks([])
            ax.text(
                0.5,
                0.5,
                "n=0 (kosong)",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=9.5,
                color="#607D8B",
                fontweight="bold",
                parse_math=False,
            )
            ax.set_title(f"{band}\nn=0 (kosong)", fontsize=9.5, pad=14, parse_math=False)
            continue

        sub = banded_df.loc[banded_df["distance_band"] == band]
        angles = sub["goal_relative_folded_deg"] if "goal_relative_folded_deg" in sub.columns else []
        counts = sector_counts_for_angles(angles, DISTANCE_SECTOR_LABELS)
        sub_title = _format_polar_title(
            band,
            _safe_int(row.get("n_events")) or 0,
            _safe_float(row.get("resultant_length_r")),
            _safe_float(row.get("shot_share_pct")),
            row.get("dominant_direction", ""),
            row.get("reliability_flag", ""),
        )
        _draw_polar_rose(
            ax,
            counts,
            DISTANCE_SECTOR_LABELS,
            theta_zero="N",
            is_low_sample=_safe_str(row.get("reliability_flag")).lower() == "low_sample",
            title=sub_title,
        )

    fig.suptitle(sup_title, fontsize=13.5, fontweight="bold", y=0.97, parse_math=False)
    fig.subplots_adjust(hspace=0.52, wspace=0.45, top=0.86, bottom=0.06, left=0.06, right=0.94)
    _save_figure(fig, save_path)
    return fig


def _is_na(value: Any) -> bool:
    if value is None:
        return True
    try:
        na_res = pd.isna(value)
        if isinstance(na_res, (bool, np.bool_)):
            return bool(na_res)
    except (TypeError, ValueError):
        pass
    return False


def _safe_float(value: Any) -> float | None:
    if _is_na(value) or isinstance(value, (bool, np.bool_)):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _safe_int(value: Any) -> int | None:
    num = _safe_float(value)
    if num is None:
        return None
    return int(round(num))


def _safe_bool(value: Any) -> bool:
    if _is_na(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _safe_str(value: Any) -> str:
    if _is_na(value):
        return ""
    return str(value).strip()


def _marker_color(entity_type: str, raw_team_id: int | None) -> tuple[int, int, int]:
    if entity_type == "referee" or raw_team_id in (-1, 3):
        return _BGR_REFEREE
    if raw_team_id == 0:
        return _BGR_TEAM_0
    if raw_team_id == 1:
        return _BGR_TEAM_1
    return _BGR_UNKNOWN


def _draw_radar_overlay(
    canvas: np.ndarray,
    records: list[dict[str, Any]],
    pitch: PitchGeometry,
) -> None:
    h, w = canvas.shape[:2]
    if w < 80 or h < 60:
        return

    aspect = pitch.width_m / pitch.length_m
    radar_w = int(np.clip(w * 0.28, 60, 360))
    radar_h = int(round(radar_w * aspect))
    max_h = max(36, h // 3)
    if radar_h > max_h:
        radar_h = max_h
        radar_w = max(54, int(round(radar_h / aspect)))
    if radar_w >= w - 4 or radar_h >= h - 4:
        return

    margin = max(4, min(12, h // 40))
    x0 = (w - radar_w) // 2
    y0 = h - radar_h - margin

    roi = canvas[y0 : y0 + radar_h, x0 : x0 + radar_w]
    bg = np.full_like(roi, _BGR_RADAR_PITCH)
    cv2.addWeighted(bg, 0.68, roi, 0.32, 0.0, dst=roi)

    def to_px(xm: float, ym: float) -> tuple[int, int]:
        px = x0 + int(round(float(np.clip(xm / pitch.length_m, 0.0, 1.0)) * (radar_w - 1)))
        py = y0 + int(round(float(np.clip(ym / pitch.width_m, 0.0, 1.0)) * (radar_h - 1)))
        return (px, py)

    line_col = (240, 240, 240)
    cv2.rectangle(canvas, (x0, y0), (x0 + radar_w - 1, y0 + radar_h - 1), line_col, 1)
    mid_x = x0 + radar_w // 2
    cv2.line(canvas, (mid_x, y0), (mid_x, y0 + radar_h - 1), line_col, 1)
    cc_r = max(2, int(round(pitch.centre_circle_radius_m / pitch.width_m * radar_h)))
    cv2.circle(canvas, (mid_x, y0 + radar_h // 2), cc_r, line_col, 1)

    pb_top = (pitch.width_m - pitch.penalty_box_width_m) / 2.0
    pb_bot = (pitch.width_m + pitch.penalty_box_width_m) / 2.0
    cv2.rectangle(canvas, to_px(0.0, pb_top), to_px(pitch.penalty_box_length_m, pb_bot), line_col, 1)
    cv2.rectangle(
        canvas,
        to_px(pitch.length_m - pitch.penalty_box_length_m, pb_top),
        to_px(pitch.length_m, pb_bot),
        line_col,
        1,
    )

    dot_r = max(2, min(4, radar_h // 22))
    for row in records:
        if not _safe_bool(row.get("homography_valid")):
            continue
        xm = _safe_float(row.get("x_raw"))
        ym = _safe_float(row.get("y_raw"))
        if xm is None or ym is None:
            continue
        pt = to_px(xm, ym)
        entity = _safe_str(row.get("entity_type")).lower()
        if entity == "ball":
            cv2.circle(canvas, pt, max(2, dot_r), _BGR_BALL_FILL, -1)
            cv2.circle(canvas, pt, max(2, dot_r), _BGR_BALL_EDGE, 1)
        else:
            col = _marker_color(entity, _safe_int(row.get("raw_team_id")))
            cv2.circle(canvas, pt, dot_r, col, -1)
            cv2.circle(canvas, pt, dot_r, (20, 20, 20), 1)


def annotate_qa_frame(
    frame_bgr: np.ndarray,
    frame_tracks_df: pd.DataFrame,
    ball_trail_px: list[tuple[float, float]],
    active_event_label: str | None = None,
    pitch: PitchGeometry | None = None,
) -> np.ndarray:
    """Annotate a single BGR video frame with tracks, ball trail, banner, and 2D radar."""
    canvas = frame_bgr.copy()
    if canvas.ndim < 2 or canvas.shape[0] == 0 or canvas.shape[1] == 0:
        return canvas

    h, w = canvas.shape[:2]
    pitch_geom = pitch if pitch is not None else PitchGeometry()

    # Break polyline segments at non-finite points so NaN/Inf gaps never draw stray lines.
    if ball_trail_px:
        prev_pt: tuple[int, int] | None = None
        total = max(1, len(ball_trail_px) - 1)
        for idx, pt in enumerate(ball_trail_px):
            if pt is None or len(pt) != 2:
                prev_pt = None
                continue
            bx = _safe_float(pt[0])
            by = _safe_float(pt[1])
            if bx is None or by is None:
                prev_pt = None
                continue
            curr_pt = (int(round(bx)), int(round(by)))
            if prev_pt is not None:
                thickness = 1 if idx < total // 2 else 2
                cv2.line(canvas, prev_pt, curr_pt, _BGR_TRAIL, thickness, lineType=cv2.LINE_AA)
            prev_pt = curr_pt

    records = (
        frame_tracks_df.to_dict("records")
        if frame_tracks_df is not None and not frame_tracks_df.empty
        else []
    )
    marker_r = max(3, min(7, min(w, h) // 80))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.32, min(0.50, min(w, h) / 900.0))

    for row in records:
        px = _safe_float(row.get("px_x"))
        py = _safe_float(row.get("px_y"))
        if px is None or py is None:
            continue
        cx, cy = int(round(px)), int(round(py))
        entity = _safe_str(row.get("entity_type")).lower()
        if entity == "ball":
            cv2.circle(canvas, (cx, cy), max(3, marker_r), _BGR_BALL_FILL, -1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), max(3, marker_r), _BGR_BALL_EDGE, 1, lineType=cv2.LINE_AA)
            continue

        col = _marker_color(entity, _safe_int(row.get("raw_team_id")))
        cv2.circle(canvas, (cx, cy), marker_r, col, -1, lineType=cv2.LINE_AA)
        cv2.circle(
            canvas,
            (cx, cy),
            marker_r + (2 if entity == "goalkeeper" else 0),
            (255, 255, 255) if entity == "goalkeeper" else (20, 20, 20),
            1,
            lineType=cv2.LINE_AA,
        )
        tid = _safe_int(row.get("track_id"))
        if tid is not None and w >= 64 and h >= 48:
            tx = int(np.clip(cx + marker_r + 2, 0, max(0, w - 24)))
            ty = int(np.clip(cy - marker_r - 2, 10, max(10, h - 2)))
            cv2.putText(canvas, str(tid), (tx, ty), font, font_scale, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(canvas, str(tid), (tx, ty), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

    label_text = _safe_str(active_event_label)
    if label_text and w >= 64 and h >= 40:
        b_scale = max(0.38, min(0.65, w / 1100.0))
        (tw, th), baseline = cv2.getTextSize(label_text, font, b_scale, 1)
        pad = max(4, min(10, h // 45))
        bx1 = min(w - 1, pad + tw + 2 * pad)
        by1 = min(h - 1, pad + th + baseline + 2 * pad)
        roi = canvas[pad:by1, pad:bx1]
        if roi.size > 0:
            bg = np.full_like(roi, (25, 32, 38))
            cv2.addWeighted(bg, 0.78, roi, 0.22, 0.0, dst=roi)
            cv2.rectangle(canvas, (pad, pad), (bx1, by1), (0, 215, 255), 1)
            cv2.putText(
                canvas,
                label_text,
                (pad * 2, pad + th + pad // 2),
                font,
                b_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    _draw_radar_overlay(canvas, records, pitch_geom)
    return canvas
