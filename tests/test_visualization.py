from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

import football_tracker as ft
from football_tracker.analytics import (
    DISTANCE_BAND_LABELS,
    DISTANCE_SECTOR_LABELS,
    ZONE_SECTOR_LABELS,
    summarize_by_distance_band,
    summarize_by_zone,
)
from football_tracker.config import PitchGeometry
from football_tracker.visualization import (
    annotate_qa_frame,
    draw_pitch_2d,
    plot_distance_band_roses,
    plot_event_vector_map,
    plot_zone_consistency_map,
    plot_zone_rose_grid,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _make_sample_events(team_label: str = "Team A") -> pd.DataFrame:
    rows = [
        # Zone C1_R1 in 6x3 (x=25, y=34) -> Forward (0 deg), dist=80m
        {
            "event_type": "pass_completed",
            "team_label": team_label,
            "x_start": 25.0,
            "y_start": 34.0,
            "x_end": 40.0,
            "y_end": 34.0,
            "pitch_angle_deg": 0.0,
            "dist_to_goal_m": 80.0,
            "goal_relative_folded_deg": 0.0,
        },
        {
            "event_type": "pass_completed",
            "team_label": team_label,
            "x_start": 26.0,
            "y_start": 33.0,
            "x_end": 41.0,
            "y_end": 33.0,
            "pitch_angle_deg": 5.0,
            "dist_to_goal_m": 79.0,
            "goal_relative_folded_deg": 5.0,
        },
        {
            "event_type": "pass_incomplete",
            "team_label": team_label,
            "x_start": 27.0,
            "y_start": 35.0,
            "x_end": 42.0,
            "y_end": 32.0,
            "pitch_angle_deg": 11.3,
            "dist_to_goal_m": 78.0,
            "goal_relative_folded_deg": 12.0,
        },
        {
            "event_type": "pass_completed",
            "team_label": team_label,
            "x_start": 28.0,
            "y_start": 34.0,
            "x_end": 43.0,
            "y_end": 35.0,
            "pitch_angle_deg": -3.8,
            "dist_to_goal_m": 77.0,
            "goal_relative_folded_deg": 4.0,
        },
        {
            "event_type": "unresolved",
            "team_label": team_label,
            "x_start": 29.0,
            "y_start": 34.0,
            "x_end": 44.0,
            "y_end": 34.0,
            "pitch_angle_deg": 0.0,
            "dist_to_goal_m": 76.0,
            "goal_relative_folded_deg": 0.0,
        },
        # Zone C4_R1 in 6x3 (x=78..85, y=34), dist 20..27m
        {
            "event_type": "pass_completed",
            "team_label": team_label,
            "x_start": 78.0,
            "y_start": 34.0,
            "x_end": 88.0,
            "y_end": 24.0,
            "pitch_angle_deg": 45.0,
            "dist_to_goal_m": 27.0,
            "goal_relative_folded_deg": 40.0,
        },
        {
            "event_type": "shot",
            "team_label": team_label,
            "x_start": 94.0,
            "y_start": 34.0,
            "x_end": 105.0,
            "y_end": 34.0,
            "pitch_angle_deg": 0.0,
            "dist_to_goal_m": 11.0,
            "goal_relative_folded_deg": 0.0,
        },
        {
            "event_type": "shot",
            "team_label": team_label,
            "x_start": 95.0,
            "y_start": 30.0,
            "x_end": 105.0,
            "y_end": 33.0,
            "pitch_angle_deg": -16.7,
            "dist_to_goal_m": 10.8,
            "goal_relative_folded_deg": 5.0,
        },
        # Zero-length event to test edge case
        {
            "event_type": "unresolved",
            "team_label": team_label,
            "x_start": 50.0,
            "y_start": 20.0,
            "x_end": 50.0,
            "y_end": 20.0,
            "pitch_angle_deg": np.nan,
            "dist_to_goal_m": 56.8,
            "goal_relative_folded_deg": np.nan,
        },
    ]
    return pd.DataFrame(rows)


def _assert_valid_png(path: Path) -> None:
    assert path.exists()
    data = path.read_bytes()
    assert len(data) > 500
    assert data.startswith(PNG_MAGIC)


def test_package_exports() -> None:
    expected = [
        "draw_pitch_2d",
        "plot_event_vector_map",
        "plot_zone_consistency_map",
        "plot_zone_rose_grid",
        "plot_distance_band_roses",
        "annotate_qa_frame",
    ]
    for name in expected:
        assert hasattr(ft, name), f"Missing export {name}"
        assert name in ft.__all__


def test_draw_pitch_2d_geometry_and_inverted_y() -> None:
    fig = Figure(figsize=(8, 5))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    pitch = PitchGeometry()

    returned_ax = draw_pitch_2d(ax, pitch=pitch)
    assert returned_ax is ax
    assert ax.yaxis_inverted()
    y_bottom, y_top = ax.get_ylim()
    assert y_bottom > pitch.width_m
    assert y_top < 0.0
    x_left, x_right = ax.get_xlim()
    assert x_left < 0.0
    assert x_right > pitch.length_m
    # Pitch retains orientation even if drawn again
    draw_pitch_2d(ax, pitch=pitch)
    assert ax.yaxis_inverted()


def test_plot_event_vector_map_saves_png_and_indonesian_labels(tmp_path: Path) -> None:
    df = _make_sample_events("Tim $A$ vs $B$")
    out = tmp_path / "nested" / "events.png"
    fig = plot_event_vector_map(
        df,
        save_path=out,
        title="Peta Tim $A$ (Kiri -> Kanan)",
    )
    assert isinstance(fig, Figure)
    _assert_valid_png(out)
    ax = fig.axes[0]
    assert ax.yaxis_inverted()
    assert ax.get_title() == "Peta Tim $A$ (Kiri -> Kanan)"
    legend = ax.get_legend()
    assert legend is not None
    legend_text = " ".join(t.get_text() for t in legend.get_texts())
    assert "Operan Sukses" in legend_text
    assert "Operan Gagal" in legend_text
    assert "Tendangan" in legend_text
    assert "Belum Pasti" in legend_text


def test_plot_event_vector_map_empty_and_all_nan(tmp_path: Path) -> None:
    empty_fig = plot_event_vector_map(pd.DataFrame())
    assert isinstance(empty_fig, Figure)
    texts_empty = " ".join(t.get_text() for t in empty_fig.axes[0].texts)
    assert "Belum ada event yang memenuhi filter" in texts_empty

    nan_df = pd.DataFrame(
        [
            {
                "event_type": "pass_completed",
                "x_start": np.nan,
                "y_start": np.nan,
                "x_end": np.nan,
                "y_end": np.nan,
            }
        ]
    )
    out = tmp_path / "empty_nan.png"
    nan_fig = plot_event_vector_map(nan_df, save_path=out)
    assert isinstance(nan_fig, Figure)
    _assert_valid_png(out)
    texts_nan = " ".join(t.get_text() for t in nan_fig.axes[0].texts)
    assert "Belum ada event yang memenuhi filter" in texts_nan


def test_plot_zone_consistency_map_presets_hatching_and_nan_angle(tmp_path: Path) -> None:
    df = _make_sample_events()
    zsum_6x3 = summarize_by_zone(df, preset="6x3", min_events=5)
    out_6x3 = tmp_path / "zone_6x3.png"
    fig_6x3 = plot_zone_consistency_map(zsum_6x3, preset="6x3", save_path=out_6x3)
    assert isinstance(fig_6x3, Figure)
    _assert_valid_png(out_6x3)

    ax = fig_6x3.axes[0]
    assert ax.yaxis_inverted()
    hatches = [p.get_hatch() for p in ax.patches if isinstance(p, Rectangle)]
    assert "///" in hatches
    # Check colorbar label
    all_ylabels = [a.get_ylabel() for a in fig_6x3.axes]
    assert "Skor Konsistensi Arah (R)" in all_ylabels
    # Cell annotations include n= and R=
    cell_text = " ".join(t.get_text() for t in ax.texts)
    assert "n=5" in cell_text
    assert "R=" in cell_text

    # 3x3 preset and NaN mean_angle_deg
    zsum_3x3 = summarize_by_zone(df, preset="3x3", min_events=5)
    zsum_3x3_nan = zsum_3x3.copy()
    zsum_3x3_nan.loc[0, "mean_angle_deg"] = np.nan
    zsum_3x3_nan.loc[0, "resultant_length_r"] = 0.0
    out_3x3 = tmp_path / "zone_3x3.png"
    fig_3x3 = plot_zone_consistency_map(zsum_3x3_nan, preset="3x3", save_path=out_3x3)
    assert isinstance(fig_3x3, Figure)
    _assert_valid_png(out_3x3)


def test_plot_zone_consistency_map_empty_and_validation() -> None:
    empty_fig = plot_zone_consistency_map(pd.DataFrame(), preset="6x3")
    assert isinstance(empty_fig, Figure)
    texts = " ".join(t.get_text() for t in empty_fig.axes[0].texts)
    assert "Belum ada event yang memenuhi filter" in texts

    with pytest.raises(ValueError, match="preset"):
        plot_zone_consistency_map(pd.DataFrame(), preset="4x4")

    df_two_teams = pd.concat(
        [_make_sample_events("Team A"), _make_sample_events("Team B")],
        ignore_index=True,
    )
    zsum_teams = summarize_by_zone(df_two_teams, preset="6x3", group_by_team=True)
    with pytest.raises(ValueError):
        plot_zone_consistency_map(zsum_teams, preset="6x3")


def test_plot_zone_rose_grid_presets_topk_and_empty(tmp_path: Path) -> None:
    df = _make_sample_events()
    zsum_6x3 = summarize_by_zone(df, preset="6x3", min_events=5)
    out_6x3 = tmp_path / "rose_6x3.png"
    fig_6x3 = plot_zone_rose_grid(df, zsum_6x3, top_k=2, save_path=out_6x3)
    assert isinstance(fig_6x3, Figure)
    _assert_valid_png(out_6x3)
    polar_axes = [ax for ax in fig_6x3.axes if ax.name == "polar"]
    assert len(polar_axes) == 2
    assert polar_axes[0].get_theta_direction() == 1
    titles = " ".join(ax.get_title() for ax in polar_axes)
    assert "Z_C1_R1" in titles
    assert "n=" in titles and "R=" in titles
    # Sector labels match ZONE_SECTOR_LABELS
    tick_labels = [lbl.get_text() for lbl in polar_axes[0].get_xticklabels()]
    assert tick_labels == ZONE_SECTOR_LABELS

    # Works for 3x3 preset where zone_col <= 2 (without passing preset explicitly)
    zsum_3x3 = summarize_by_zone(df, preset="3x3", min_events=5)
    assert int(zsum_3x3["zone_col"].max()) <= 2
    out_3x3 = tmp_path / "rose_3x3.png"
    fig_3x3 = plot_zone_rose_grid(df, zsum_3x3, top_k=6, save_path=out_3x3)
    assert isinstance(fig_3x3, Figure)
    _assert_valid_png(out_3x3)
    polar_3x3 = [ax for ax in fig_3x3.axes if ax.name == "polar"]
    assert len(polar_3x3) == len(zsum_3x3)
    # Explicit preset keyword works too
    fig_3x3_exp = plot_zone_rose_grid(df, zsum_3x3, top_k=2, preset="3x3")
    assert len([ax for ax in fig_3x3_exp.axes if ax.name == "polar"]) == 2

    # Empty input renders placeholder without raising
    empty_fig = plot_zone_rose_grid(pd.DataFrame(), pd.DataFrame())
    assert isinstance(empty_fig, Figure)
    empty_texts = " ".join(t.get_text() for t in empty_fig.axes[0].texts)
    assert "Belum ada event yang memenuhi filter" in empty_texts


def test_plot_distance_band_roses_partial_dollar_and_empty(tmp_path: Path) -> None:
    df = _make_sample_events("Tim $A$")
    dsum = summarize_by_distance_band(df, min_events=5)
    out = tmp_path / "dist_roses.png"
    fig = plot_distance_band_roses(df, dsum, save_path=out)
    assert isinstance(fig, Figure)
    _assert_valid_png(out)

    polar_axes = [ax for ax in fig.axes if ax.name == "polar"]
    assert len(polar_axes) == len(DISTANCE_BAND_LABELS)
    assert polar_axes[0].get_theta_direction() == 1
    assert [lbl.get_text() for lbl in polar_axes[0].get_xticklabels()] == DISTANCE_SECTOR_LABELS
    all_titles = " ".join(ax.get_title() for ax in polar_axes)
    for band in DISTANCE_BAND_LABELS:
        assert band in all_titles
    # Unpopulated bands explicitly annotated
    assert "n=0 (kosong)" in all_titles

    # Empty input
    empty_fig = plot_distance_band_roses(pd.DataFrame(), pd.DataFrame())
    assert isinstance(empty_fig, Figure)
    texts = " ".join(t.get_text() for t in empty_fig.axes[0].texts)
    assert "Belum ada event yang memenuhi filter" in texts

    # Summary with only n_events == 0 rows renders placeholder
    zero_dsum = dsum.copy()
    zero_dsum["n_events"] = 0
    zero_fig = plot_distance_band_roses(df, zero_dsum)
    assert isinstance(zero_fig, Figure)
    zero_texts = " ".join(t.get_text() for t in zero_fig.axes[0].texts)
    assert "Belum ada event yang memenuhi filter" in zero_texts


def test_annotate_qa_frame_immutability_and_edge_cases() -> None:
    frame = np.full((360, 640, 3), 60, dtype=np.uint8)
    original = frame.copy()

    tracks = pd.DataFrame(
        {
            "entity_type": pd.Series(["player", "goalkeeper", "referee", "ball", "player"], dtype="string"),
            "track_id": pd.Series([10, 1, 99, pd.NA, 7], dtype="Int64"),
            "raw_team_id": pd.Series([0, 1, -1, pd.NA, 0], dtype="Int64"),
            "px_x": [120.0, 40.0, 320.0, 200.0, np.nan],
            "px_y": [180.0, 190.0, 160.0, 210.0, 100.0],
            "x_raw": [25.0, 5.0, 52.5, 40.0, 60.0],
            "y_raw": [30.0, 34.0, 34.0, 35.0, 20.0],
            "homography_valid": pd.Series([True, True, True, pd.NA, False], dtype="boolean"),
        }
    )
    trail = [(180.0, 200.0), (np.nan, 205.0), (195.0, float("inf")), (200.0, 210.0), (210.0, 215.0)]

    annotated = annotate_qa_frame(
        frame,
        tracks,
        trail,
        active_event_label="PASS COMPLETED -> #10",
        pitch=PitchGeometry(),
    )
    assert annotated.shape == frame.shape
    assert annotated.dtype == frame.dtype
    assert np.array_equal(frame, original)
    assert not np.array_equal(annotated, frame)
    # Radar area at bottom-center should be modified
    bottom_center = annotated[300:350, 260:380]
    assert not np.array_equal(bottom_center, frame[300:350, 260:380])
    # Top-left banner should be modified
    top_left = annotated[0:40, 0:200]
    assert not np.array_equal(top_left, frame[0:40, 0:200])

    # Empty tracks and empty trail without banner
    clean_out = annotate_qa_frame(frame, pd.DataFrame(), [], active_event_label=None)
    assert np.array_equal(frame, original)
    assert clean_out.shape == frame.shape

    # Tiny frame must not crash
    tiny = np.zeros((24, 32, 3), dtype=np.uint8)
    tiny_out = annotate_qa_frame(tiny, tracks, trail, active_event_label="SHOT")
    assert tiny_out.shape == tiny.shape
    assert np.array_equal(tiny, np.zeros((24, 32, 3), dtype=np.uint8))


def test_matplotlib_backend_not_forced() -> None:
    backend_before = matplotlib.get_backend()
    _ = plot_event_vector_map(_make_sample_events())
    assert matplotlib.get_backend() == backend_before


def test_rose_plots_nullable_metrics_uppercase_low_sample_and_unknown_band() -> None:
    df = _make_sample_events("Team A")

    zsum = pd.DataFrame(
        [
            {
                "zone_id": "Z_C1_R1",
                "zone_col": 1,
                "zone_row": 1,
                "n_events": 5,
                "resultant_length_r": pd.NA,
                "shot_share_pct": None,
                "dominant_direction": pd.NA,
                "reliability_flag": "LOW_SAMPLE",
            }
        ]
    )
    zfig = plot_zone_rose_grid(df, zsum, top_k=1, preset="6x3")
    zax = [ax for ax in zfig.axes if ax.name == "polar"][0]
    assert "[low_sample]" in zax.get_title()
    assert "R=-" in zax.get_title()
    assert "Shot=-" in zax.get_title()

    dsum = pd.DataFrame(
        [
            {
                "distance_band": "50m+",
                "n_events": 5,
                "resultant_length_r": None,
                "shot_share_pct": pd.NA,
                "dominant_direction": None,
                "reliability_flag": "LOW_SAMPLE",
            }
        ]
    )
    dfig = plot_distance_band_roses(df, dsum)
    dax = [ax for ax in dfig.axes if ax.name == "polar"][-1]
    assert "[low_sample]" in dax.get_title()
    assert "R=-" in dax.get_title()
    assert "Shot=-" in dax.get_title()

    unknown_dsum = pd.DataFrame([{"distance_band": "999m+", "n_events": 3}])
    unk_fig = plot_distance_band_roses(df, unknown_dsum)
    assert [ax for ax in unk_fig.axes if ax.name == "polar"] == []
    assert "Belum ada event yang memenuhi filter" in " ".join(t.get_text() for t in unk_fig.axes[0].texts)


def test_rose_plots_reject_multi_team_mismatch_and_missing_columns() -> None:
    df_a = _make_sample_events("Team A")
    df_b = _make_sample_events("Team B")
    df_two = pd.concat([df_a, df_b], ignore_index=True)

    zsum_a = summarize_by_zone(df_a, preset="6x3", group_by_team=True)
    dsum_a = summarize_by_distance_band(df_a, group_by_team=True)

    # Multi-team normalized_df rejected
    with pytest.raises(ValueError, match="team_label"):
        plot_zone_rose_grid(df_two, zsum_a, preset="6x3")
    with pytest.raises(ValueError, match="team_label"):
        plot_distance_band_roses(df_two, dsum_a)

    # Mismatched single team_label rejected
    with pytest.raises(ValueError, match="team_label"):
        plot_zone_rose_grid(df_b, zsum_a, preset="6x3")
    with pytest.raises(ValueError, match="team_label"):
        plot_distance_band_roses(df_b, dsum_a)

    # Missing required summary columns raise ValueError, not KeyError
    with pytest.raises(ValueError, match="Missing required columns"):
        plot_zone_rose_grid(df_a, pd.DataFrame([{"foo": 1}]))
    with pytest.raises(ValueError, match="Missing required columns"):
        plot_distance_band_roses(df_a, pd.DataFrame([{"foo": 1}]))


def test_zone_consistency_map_out_of_bounds_and_arrow_orientation() -> None:
    df = _make_sample_events()
    zsum_6x3 = summarize_by_zone(df, preset="6x3", min_events=5)
    # Z_C4_R1 has zone_col=4, out of bounds for preset="3x3"
    with pytest.raises(ValueError, match="out of bounds"):
        plot_zone_consistency_map(zsum_6x3, preset="3x3")

    # Verify arrow orientation: +90 deg points UP (dy < 0), 0 deg points RIGHT (dx > 0)
    orient_df = pd.DataFrame(
        [
            {
                "zone_col": 0,
                "zone_row": 1,
                "n_events": 10,
                "resultant_length_r": 1.0,
                "mean_angle_deg": 90.0,
                "reliability_flag": "reliable",
            },
            {
                "zone_col": 2,
                "zone_row": 1,
                "n_events": 10,
                "resultant_length_r": 1.0,
                "mean_angle_deg": 0.0,
                "reliability_flag": "reliable",
            },
        ]
    )
    fig = plot_zone_consistency_map(orient_df, preset="3x3")
    arrows = [t for t in fig.axes[0].texts if hasattr(t, "xyann")]
    assert len(arrows) == 2
    # First arrow (+90 deg): dy = xy[1] - xyann[1] < 0, dx ~= 0
    up_arrow, right_arrow = arrows[0], arrows[1]
    assert up_arrow.xy[1] - up_arrow.xyann[1] < 0.0
    assert abs(up_arrow.xy[0] - up_arrow.xyann[0]) < 1e-6
    # Second arrow (0 deg): dx = xy[0] - xyann[0] > 0, dy ~= 0
    assert right_arrow.xy[0] - right_arrow.xyann[0] > 0.0
    assert abs(right_arrow.xy[1] - right_arrow.xyann[1]) < 1e-6


def test_annotate_qa_frame_radar_filtering_origin_and_trail_breaks() -> None:
    frame = np.full((360, 640, 3), 60, dtype=np.uint8)
    # Match radar geometry for 640x360 frame and standard 105x68 pitch.
    x0, y0, radar_w, radar_h = 230, 235, 179, 116
    baseline = annotate_qa_frame(frame, pd.DataFrame(), [], active_event_label=None)

    # Invalid homography_valid values (False and pd.NA) must NOT be plotted on radar
    invalid_tracks = pd.DataFrame(
        {
            "entity_type": pd.Series(["player", "player"], dtype="string"),
            "track_id": pd.Series([1, 2], dtype="Int64"),
            "raw_team_id": pd.Series([0, 1], dtype="Int64"),
            "px_x": [np.nan, np.nan],
            "px_y": [np.nan, np.nan],
            "x_raw": [52.5, 25.0],
            "y_raw": [34.0, 15.0],
            "homography_valid": pd.Series([False, pd.NA], dtype="boolean"),
        }
    )
    out_invalid = annotate_qa_frame(frame, invalid_tracks, [], active_event_label=None)
    assert np.array_equal(
        out_invalid[y0 : y0 + radar_h, x0 : x0 + radar_w],
        baseline[y0 : y0 + radar_h, x0 : x0 + radar_w],
    )

    # Valid (0, 0) maps to radar top-left corner (x0, y0)
    origin_track = pd.DataFrame(
        {
            "entity_type": pd.Series(["player"], dtype="string"),
            "track_id": pd.Series([5], dtype="Int64"),
            "raw_team_id": pd.Series([0], dtype="Int64"),
            "px_x": [np.nan],
            "px_y": [np.nan],
            "x_raw": [0.0],
            "y_raw": [0.0],
            "homography_valid": pd.Series([True], dtype="boolean"),
        }
    )
    out_origin = annotate_qa_frame(frame, origin_track, [], active_event_label=None)
    assert not np.array_equal(out_origin[y0, x0], baseline[y0, x0])
    # Bottom-right corner of radar should remain unchanged
    assert np.array_equal(
        out_origin[y0 + radar_h - 3, x0 + radar_w - 3],
        baseline[y0 + radar_h - 3, x0 + radar_w - 3],
    )

    # Trail breaks across NaN and Inf without bridging the gap
    trail = [
        (100.0, 100.0),
        (140.0, 100.0),
        (np.nan, 100.0),
        (220.0, 100.0),
        (float("inf"), 100.0),
        (300.0, 100.0),
        (340.0, 100.0),
    ]
    out_trail = annotate_qa_frame(frame, pd.DataFrame(), trail, active_event_label=None)
    assert not np.array_equal(out_trail[100, 120], frame[100, 120])
    assert not np.array_equal(out_trail[100, 320], frame[100, 320])
    assert np.array_equal(out_trail[100, 180], frame[100, 180])
    assert np.array_equal(out_trail[100, 260], frame[100, 260])
