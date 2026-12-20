from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import football_tracker
from football_tracker.analytics import (
    DISTANCE_BAND_EDGES,
    DISTANCE_BAND_LABELS,
    DISTANCE_SECTOR_LABELS,
    DISTANCE_SUMMARY_COLUMNS,
    ZONE_PRESETS,
    ZONE_SECTOR_LABELS,
    ZONE_SUMMARY_COLUMNS,
    assign_distance_bands,
    assign_pitch_zones,
    compute_directional_consistency,
    sector_counts_for_angles,
    summarize_by_distance_band,
    summarize_by_zone,
)
from football_tracker.config import PitchGeometry
from football_tracker.metadata import NORMALIZED_EVENT_COLUMNS, normalize_events_with_metadata


def test_circular_stats_handle_180_degree_wraparound():
    # Review Focus #4: +175° and -175° average to ±180° (Backward), NOT 0° (Forward)
    angles = np.array([175.0, -175.0, 178.0, -178.0, 180.0])
    stats = compute_directional_consistency(angles, min_events=5)
    assert stats["n_events"] == 5
    assert abs(abs(stats["mean_angle_deg"]) - 180.0) < 1.0
    assert stats["resultant_length_r"] > 0.99
    assert stats["dominant_direction"] == "Backward"
    assert np.isclose(stats["dominant_share_pct"], 100.0)
    assert np.isclose(stats["normalized_entropy"], 0.0)
    assert stats["consistency_label"] == "High"
    assert stats["reliability_flag"] == "reliable"
    assert stats["shot_share_pct"] == 0.0
    assert stats["sector_counts"]["Backward"] == 5
    assert sum(stats["sector_counts"].values()) == 5


def test_uniform_8_directions_yield_low_r_and_high_entropy():
    angles = np.array([0.0, 45.0, 90.0, 135.0, 180.0, -135.0, -90.0, -45.0])
    stats = compute_directional_consistency(angles, min_events=5)
    assert stats["n_events"] == 8
    assert stats["resultant_length_r"] < 0.05
    assert np.isnan(stats["mean_angle_deg"])
    assert np.isclose(stats["normalized_entropy"], 1.0, atol=1e-6)
    assert stats["consistency_label"] == "Low"
    assert stats["reliability_flag"] == "reliable"
    assert stats["dominant_direction"] == ZONE_SECTOR_LABELS[0]
    assert np.isclose(stats["dominant_share_pct"], 12.5)
    assert all(count == 1 for count in stats["sector_counts"].values())


def test_low_sample_flag_and_shot_share_in_distance_summary():
    df = pd.DataFrame(
        [
            {
                "x_start": 88.0,
                "y_start": 34.0,
                "dist_to_goal_m": 17.0,
                "pitch_angle_deg": 0.0,
                "goal_relative_folded_deg": 5.0,
                "event_type": "shot",
                "team_label": "T0",
            },
            {
                "x_start": 88.0,
                "y_start": 34.0,
                "dist_to_goal_m": 17.0,
                "pitch_angle_deg": 10.0,
                "goal_relative_folded_deg": 8.0,
                "event_type": "pass_completed",
                "team_label": "T0",
            },
        ]
    )
    dist_tbl = summarize_by_distance_band(df, min_events=5)
    assert list(dist_tbl.columns) == DISTANCE_SUMMARY_COLUMNS
    assert len(dist_tbl) == 1
    row = dist_tbl[dist_tbl["distance_band"] == "15-25m"].iloc[0]
    assert row["n_events"] == 2
    assert row["reliability_flag"] == "low_sample"
    assert np.isclose(row["shot_share_pct"], 50.0)
    assert row["dominant_direction"] == DISTANCE_SECTOR_LABELS[0]


def test_summarize_empty_events_returns_typed_schema():
    # Review Focus #3: empty filtered DataFrame does not crash
    empty = pd.DataFrame(columns=NORMALIZED_EVENT_COLUMNS)
    z_tbl = summarize_by_zone(empty, preset="6x3", min_events=5)
    d_tbl = summarize_by_distance_band(empty, min_events=5)
    z_team = summarize_by_zone(empty, preset="3x3", min_events=5, group_by_team=True)
    d_team = summarize_by_distance_band(empty, min_events=5, group_by_team=True)

    assert len(z_tbl) == 0
    assert list(z_tbl.columns) == ZONE_SUMMARY_COLUMNS
    assert z_tbl["zone_col"].dtype == np.int64
    assert z_tbl["zone_row"].dtype == np.int64
    assert z_tbl["n_events"].dtype == np.int64
    assert z_tbl["resultant_length_r"].dtype == np.float64

    assert len(d_tbl) == 0
    assert list(d_tbl.columns) == DISTANCE_SUMMARY_COLUMNS
    assert d_tbl["n_events"].dtype == np.int64
    assert d_tbl["resultant_length_r"].dtype == np.float64

    assert len(z_team) == 0
    assert list(z_team.columns) == ["team_label", *ZONE_SUMMARY_COLUMNS]
    assert len(d_team) == 0
    assert list(d_team.columns) == ["team_label", *DISTANCE_SUMMARY_COLUMNS]


def test_wing_folded_symmetric_cutbacks_yield_high_r_in_distance_summary():
    # Review Focus #4: symmetric left-wing (y=5m) and right-wing (y=63m) inward cutbacks
    # at equal distance from opponent goal (105, 34) share identical folded angles and R ≈ 1.0
    meta = pd.DataFrame(
        [
            {
                "clip_id": "c1",
                "team_0_hex": "#FF0000",
                "team_1_hex": "#0000FF",
                "team_0_label": "Bayern",
                "team_1_label": "BVB",
                "team_0_attack_dir": "left_to_right",
                "direction_confidence": "high",
                "direction_reason": "gk_and_backline",
                "verified_by_user": True,
            }
        ]
    )
    raw_rows = []
    for idx in range(6):
        is_left = idx % 2 == 0
        raw_rows.append(
            {
                "clip_id": "c1",
                "event_idx": idx,
                "event_type": "pass_completed",
                "play_context": "open_play",
                "is_restart": False,
                "raw_team_id": 0,
                "passer_track_id": 1 + idx,
                "receiver_track_id": 10 + idx,
                "start_frame": idx * 10,
                "end_frame": idx * 10 + 8,
                "start_time_s": idx * 0.4,
                "end_time_s": idx * 0.4 + 0.32,
                "x_start_raw": 85.0,
                "y_start_raw": 5.0 if is_left else 63.0,
                "x_end_raw": 90.0,
                "y_end_raw": 20.0 if is_left else 48.0,
                "nearest_opponent_m": 4.0,
                "ball_peak_speed_mps": 16.0,
                "interpolated_ratio": 0.0,
                "quality_flag": "high",
            }
        )
    norm, _ = normalize_events_with_metadata(pd.DataFrame(raw_rows), meta)
    assert len(norm) == 6
    # Distance from (85, 5) or (85, 63) to (105, 34) is hypot(20, 29) ≈ 35.23m -> "35-50m"
    dist_tbl = summarize_by_distance_band(norm, min_events=5)
    assert len(dist_tbl) == 1
    row = dist_tbl.iloc[0]
    assert row["distance_band"] == "35-50m"
    assert row["n_events"] == 6
    assert np.isclose(row["resultant_length_r"], 1.0, atol=1e-6)
    assert np.isclose(row["normalized_entropy"], 0.0, atol=1e-6)
    assert row["mean_angle_deg"] > 0.0
    assert row["consistency_label"] == "High"
    assert row["reliability_flag"] == "reliable"


def test_sector_bucketing_boundaries_and_wraparound():
    boundary_cases = [
        (-22.5, 0),
        (-1e-16, 0),
        (0.0, 0),
        (22.4999, 0),
        (22.5, 1),
        (67.4999, 1),
        (67.5, 2),
        (112.4999, 2),
        (112.5, 3),
        (157.4999, 3),
        (157.5, 4),
        (180.0, 4),
        (-180.0, 4),
        (-157.5001, 4),
        (-157.5, 5),
        (-112.5001, 5),
        (-112.5, 6),
        (-67.5001, 6),
        (-67.5, 7),
        (-22.5001, 7),
        (360.0, 0),
        (-360.0, 0),
        (405.0, 1),
    ]
    for angle, expected_sector in boundary_cases:
        counts = sector_counts_for_angles(np.array([angle]), ZONE_SECTOR_LABELS)
        assert counts.dtype == np.int64
        assert counts.shape == (8,)
        assert int(np.argmax(counts)) == expected_sector, f"angle={angle} got {counts}"
        assert int(counts.sum()) == 1


def test_consistency_thresholds_canonical_angles_and_nan_event_alignment():
    # Exact R = 0.70 (17 at 0°, 3 at 180° -> mean cos = 14/20 = 0.70)
    r_070 = np.array([0.0] * 17 + [180.0] * 3)
    s_high = compute_directional_consistency(r_070, min_events=5)
    assert np.isclose(s_high["resultant_length_r"], 0.70)
    assert s_high["consistency_label"] == "High"

    # Just below 0.70 -> Moderate
    theta_below_070 = float(np.degrees(np.arccos(0.699)))
    s_mod_hi = compute_directional_consistency(np.array([theta_below_070, -theta_below_070]))
    assert s_mod_hi["consistency_label"] == "Moderate"

    # Exact R = 0.40 (7 at 0°, 3 at 180° -> mean cos = 4/10 = 0.40)
    r_040 = np.array([0.0] * 7 + [180.0] * 3)
    s_mod = compute_directional_consistency(r_040, min_events=5)
    assert np.isclose(s_mod["resultant_length_r"], 0.40)
    assert s_mod["consistency_label"] == "Moderate"

    # Just below 0.40 -> Low
    theta_below_040 = float(np.degrees(np.arccos(0.399)))
    s_low = compute_directional_consistency(np.array([theta_below_040, -theta_below_040]))
    assert s_low["consistency_label"] == "Low"

    # Canonicalize -180.0 -> +180.0 and -0.0 -> +0.0
    s_neg180 = compute_directional_consistency(np.array([-180.0, -180.0]), min_events=1)
    assert s_neg180["mean_angle_deg"] == 180.0

    s_neg0 = compute_directional_consistency(np.array([-0.0]), min_events=1)
    assert s_neg0["mean_angle_deg"] == 0.0
    assert math.copysign(1.0, s_neg0["mean_angle_deg"]) > 0.0

    # NaN/Inf angles filtered cleanly while keeping event_types aligned
    angles = np.array([10.0, np.nan, np.inf, -np.inf, 12.0])
    events = np.array([" Shot ", "shot", "shot", "pass_completed", "pass_completed"])
    s_filtered = compute_directional_consistency(angles, event_types=events, min_events=2)
    assert s_filtered["n_events"] == 2
    assert np.isclose(s_filtered["shot_share_pct"], 50.0)
    assert s_filtered["reliability_flag"] == "reliable"

    # Empty or all-NaN angles -> Insufficient
    for empty_angles in [np.array([], dtype=float), np.array([np.nan, np.inf, -np.inf])]:
        s_empty = compute_directional_consistency(empty_angles, sector_labels=DISTANCE_SECTOR_LABELS)
        assert s_empty["n_events"] == 0
        assert np.isnan(s_empty["shot_share_pct"])
        assert np.isnan(s_empty["mean_angle_deg"])
        assert np.isnan(s_empty["resultant_length_r"])
        assert np.isnan(s_empty["normalized_entropy"])
        assert s_empty["dominant_direction"] == ""
        assert np.isnan(s_empty["dominant_share_pct"])
        assert s_empty["sector_counts"] == {label: 0 for label in DISTANCE_SECTOR_LABELS}
        assert s_empty["consistency_label"] == "Insufficient"
        assert s_empty["reliability_flag"] == "low_sample"


def test_compute_directional_consistency_validates_inputs():
    with pytest.raises(ValueError, match="8"):
        compute_directional_consistency(np.array([0.0]), sector_labels=["A", "B"])
    with pytest.raises(ValueError, match="unique"):
        compute_directional_consistency(np.array([0.0]), sector_labels=["A"] * 8)
    with pytest.raises(ValueError, match="min_events"):
        compute_directional_consistency(np.array([0.0]), min_events=0)
    with pytest.raises(ValueError, match="min_events"):
        compute_directional_consistency(np.array([0.0]), min_events=True)
    with pytest.raises(ValueError, match="length"):
        compute_directional_consistency(np.array([0.0, 10.0]), event_types=np.array(["shot"]))


def test_assign_pitch_zones_presets_clamping_boundaries_and_non_finite():
    df = pd.DataFrame(
        {
            "x_start": [0.0, 17.5, 52.5, 105.0, -3.0, 108.0, np.nan, 40.0],
            "y_start": [0.0, 22.66, 22.67, 68.0, -2.0, 72.0, 34.0, np.inf],
        },
        index=[10, 20, 30, 40, 50, 60, 70, 80],
    )
    original_cols = list(df.columns)

    z6 = assign_pitch_zones(df, preset="6x3")
    assert list(df.columns) == original_cols  # input not mutated
    assert list(z6.index) == [10, 20, 30, 40, 50, 60, 70, 80]
    assert z6["zone_col"].tolist() == [0, 1, 3, 5, 0, 5, -1, -1]
    assert z6["zone_row"].tolist() == [0, 0, 1, 2, 0, 2, -1, -1]
    assert z6["zone_id"].tolist() == [
        "Z_C0_R0",
        "Z_C1_R0",
        "Z_C3_R1",
        "Z_C5_R2",
        "Z_C0_R0",
        "Z_C5_R2",
        "",
        "",
    ]

    z3 = assign_pitch_zones(df, preset="3x3")
    assert z3["zone_col"].tolist() == [0, 0, 1, 2, 0, 2, -1, -1]
    assert z3["zone_row"].tolist() == [0, 0, 1, 2, 0, 2, -1, -1]
    assert z3["zone_id"].iloc[3] == "Z_C2_R2"

    # Custom pitch geometry
    custom_pitch = PitchGeometry(length_m=100.0, width_m=60.0)
    z_custom = assign_pitch_zones(pd.DataFrame({"x_start": [100.0], "y_start": [60.0]}), preset="3x3", pitch=custom_pitch)
    assert z_custom["zone_id"].tolist() == ["Z_C2_R2"]

    # Empty DataFrame
    z_empty = assign_pitch_zones(pd.DataFrame(columns=["x_start", "y_start"]), preset="6x3")
    assert len(z_empty) == 0
    assert z_empty["zone_col"].dtype == np.int64
    assert z_empty["zone_row"].dtype == np.int64
    assert "zone_id" in z_empty.columns

    # Unknown preset raises clear ValueError
    with pytest.raises(ValueError, match="preset"):
        assign_pitch_zones(df, preset="4x4")


def test_assign_distance_bands_boundaries_noise_and_invalid_values():
    df = pd.DataFrame(
        {
            "dist_to_goal_m": [
                -1e-12,
                -1e-9,
                0.0,
                14.999,
                15.0,
                24.999,
                25.0,
                34.999,
                35.0,
                49.999,
                50.0,
                110.0,
                -1e-6,
                -5.0,
                np.nan,
                np.inf,
                -np.inf,
            ]
        }
    )
    banded = assign_distance_bands(df)
    assert "distance_band" not in df.columns  # input not mutated
    assert banded["distance_band"].tolist() == [
        "0-15m",
        "0-15m",
        "0-15m",
        "0-15m",
        "15-25m",
        "15-25m",
        "25-35m",
        "25-35m",
        "35-50m",
        "35-50m",
        "50m+",
        "50m+",
        "",
        "",
        "",
        "",
        "",
    ]

    empty_banded = assign_distance_bands(pd.DataFrame(columns=["dist_to_goal_m"]))
    assert len(empty_banded) == 0
    assert "distance_band" in empty_banded.columns


def test_summarize_by_zone_and_distance_sorting_group_by_team_and_all_nan_rows():
    df = pd.DataFrame(
        [
            # Put bands/zones intentionally out of order
            {
                "x_start": 95.0,
                "y_start": 50.0,
                "dist_to_goal_m": 60.0,
                "pitch_angle_deg": 0.0,
                "goal_relative_folded_deg": 5.0,
                "event_type": "pass_completed",
                "team_label": "BVB",
            },
            {
                "x_start": 10.0,
                "y_start": 10.0,
                "dist_to_goal_m": 10.0,
                "pitch_angle_deg": 90.0,
                "goal_relative_folded_deg": 0.0,
                "event_type": "shot",
                "team_label": "Bayern",
            },
            {
                "x_start": 10.0,
                "y_start": 55.0,
                "dist_to_goal_m": 30.0,
                "pitch_angle_deg": -90.0,
                "goal_relative_folded_deg": 45.0,
                "event_type": "pass_incomplete",
                "team_label": "Bayern",
            },
            {
                "x_start": 50.0,
                "y_start": 34.0,
                "dist_to_goal_m": 20.0,
                "pitch_angle_deg": 180.0,
                "goal_relative_folded_deg": 180.0,
                "event_type": "pass_completed",
                "team_label": "BVB",
            },
            {
                "x_start": 50.0,
                "y_start": 34.0,
                "dist_to_goal_m": 40.0,
                "pitch_angle_deg": np.nan,
                "goal_relative_folded_deg": np.nan,
                "event_type": "shot",
                "team_label": "BVB",
            },
        ]
    )

    z_overall = summarize_by_zone(df, preset="6x3", min_events=1, group_by_team=False)
    assert list(z_overall["zone_id"]) == ["Z_C0_R0", "Z_C0_R2", "Z_C2_R1", "Z_C5_R2"]
    assert z_overall["n_events"].tolist() == [1, 1, 1, 1]

    z_team = summarize_by_zone(df, preset="6x3", min_events=1, group_by_team=True)
    assert list(zip(z_team["team_label"], z_team["zone_id"])) == [
        ("BVB", "Z_C2_R1"),
        ("BVB", "Z_C5_R2"),
        ("Bayern", "Z_C0_R0"),
        ("Bayern", "Z_C0_R2"),
    ]

    d_overall = summarize_by_distance_band(df, min_events=1, group_by_team=False)
    assert d_overall["distance_band"].tolist() == ["0-15m", "15-25m", "25-35m", "50m+"]

    d_team = summarize_by_distance_band(df, min_events=1, group_by_team=True)
    assert list(zip(d_team["team_label"], d_team["distance_band"])) == [
        ("BVB", "15-25m"),
        ("BVB", "50m+"),
        ("Bayern", "0-15m"),
        ("Bayern", "25-35m"),
    ]

    # Review Focus #3: all-NaN angle rows return empty typed DataFrames without crashing
    all_nan = df.copy()
    all_nan["pitch_angle_deg"] = np.nan
    all_nan["goal_relative_folded_deg"] = np.nan
    assert len(summarize_by_zone(all_nan, preset="6x3")) == 0
    assert list(summarize_by_zone(all_nan, preset="6x3").columns) == ZONE_SUMMARY_COLUMNS
    assert len(summarize_by_distance_band(all_nan)) == 0
    assert list(summarize_by_distance_band(all_nan).columns) == DISTANCE_SUMMARY_COLUMNS


def test_top_level_package_exports_analytics_symbols():
    assert DISTANCE_BAND_EDGES == [0.0, 15.0, 25.0, 35.0, 50.0, float("inf")]
    assert DISTANCE_BAND_LABELS == ["0-15m", "15-25m", "25-35m", "35-50m", "50m+"]
    assert ZONE_PRESETS == {"6x3": (6, 3), "3x3": (3, 3)}
    for symbol in [
        "ZONE_SECTOR_LABELS",
        "DISTANCE_SECTOR_LABELS",
        "DISTANCE_BAND_EDGES",
        "DISTANCE_BAND_LABELS",
        "ZONE_PRESETS",
        "ZONE_SUMMARY_COLUMNS",
        "DISTANCE_SUMMARY_COLUMNS",
        "assign_pitch_zones",
        "assign_distance_bands",
        "sector_counts_for_angles",
        "compute_directional_consistency",
        "summarize_by_zone",
        "summarize_by_distance_band",
    ]:
        assert hasattr(football_tracker, symbol), f"Missing export {symbol}"
        assert symbol in football_tracker.__all__


def test_nullable_dtypes_optional_event_type_rezoning_and_error_guards():
    # Nullable pandas Float64 & string with pd.NA, plus missing optional event_type
    df = pd.DataFrame(
        {
            "x_start": pd.Series([20.0, 30.0, pd.NA], dtype="Float64"),
            "y_start": pd.Series([10.0, 12.0, 34.0], dtype="Float64"),
            "dist_to_goal_m": pd.Series([12.0, 14.0, pd.NA], dtype="Float64"),
            "pitch_angle_deg": pd.Series([0.0, 10.0, pd.NA], dtype="Float64"),
            "goal_relative_folded_deg": pd.Series([0.0, 5.0, pd.NA], dtype="Float64"),
            "team_label": pd.Series([" Bayern ", "Bayern", pd.NA], dtype="string"),
        }
    )

    z6 = assign_pitch_zones(df, preset="6x3")
    # Re-summarizing a pre-zoned 6x3 DataFrame with 3x3 must recompute 3x3 cleanly
    z3_sum = summarize_by_zone(z6, preset="3x3", min_events=2, group_by_team=True)
    assert len(z3_sum) == 1
    assert z3_sum.iloc[0]["team_label"] == "Bayern"
    assert z3_sum.iloc[0]["zone_id"] == "Z_C0_R0"
    assert z3_sum.iloc[0]["n_events"] == 2
    assert z3_sum.iloc[0]["shot_share_pct"] == 0.0
    assert z3_sum.iloc[0]["reliability_flag"] == "reliable"

    d_sum = summarize_by_distance_band(df, min_events=2, group_by_team=True)
    assert len(d_sum) == 1
    assert d_sum.iloc[0]["distance_band"] == "0-15m"
    assert d_sum.iloc[0]["n_events"] == 2
    assert d_sum.iloc[0]["shot_share_pct"] == 0.0

    # Opposing angles cancel exactly -> R == 0.0, mean_angle_deg is NaN; imbalanced [-180, 0, -180] -> +180.0
    s_opp = compute_directional_consistency(np.array([0.0, 180.0]), min_events=1)
    assert s_opp["resultant_length_r"] == 0.0
    assert np.isnan(s_opp["mean_angle_deg"])
    assert s_opp["consistency_label"] == "Low"

    s_back = compute_directional_consistency(np.array([-180.0, 0.0, -180.0]), min_events=1)
    assert s_back["mean_angle_deg"] == 180.0
    assert np.isclose(s_back["resultant_length_r"], 1.0 / 3.0)

    # Guard errors
    with pytest.raises(ValueError, match="boolean"):
        compute_directional_consistency(pd.Series([True, False], dtype="boolean"))
    with pytest.raises(ValueError, match="Duplicate"):
        bad_dup = pd.DataFrame([[1.0, 2.0]], columns=["x_start", "x_start"])
        assign_pitch_zones(bad_dup)
    with pytest.raises(ValueError, match="Missing"):
        summarize_by_zone(pd.DataFrame({"x_start": [10.0], "y_start": [10.0]}))
    with pytest.raises(ValueError, match="Missing"):
        summarize_by_distance_band(pd.DataFrame({"dist_to_goal_m": [10.0]}))

