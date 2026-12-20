from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from football_tracker.config import PitchGeometry
from football_tracker.events import RAW_EVENT_COLUMNS
from football_tracker.metadata import (
    METADATA_COLUMNS,
    NORMALIZED_EVENT_COLUMNS,
    normalize_events_with_metadata,
    render_team_swatches,
    upsert_clip_metadata,
)
from football_tracker.team import AttackDirectionInference


def _raw_event(**overrides) -> dict:
    row = {
        "clip_id": "c1",
        "event_idx": 0,
        "event_type": "pass_completed",
        "play_context": "open_play",
        "is_restart": False,
        "raw_team_id": 0,
        "passer_track_id": 1,
        "receiver_track_id": 2,
        "start_frame": 10,
        "end_frame": 25,
        "start_time_s": 0.4,
        "end_time_s": 1.0,
        "x_start_raw": 50.0,
        "y_start_raw": 34.0,
        "x_end_raw": 60.0,
        "y_end_raw": 34.0,
        "nearest_opponent_m": 3.5,
        "ball_peak_speed_mps": 15.0,
        "interpolated_ratio": 0.0,
        "quality_flag": "high",
    }
    row.update(overrides)
    return row


def _meta_row(**overrides) -> dict:
    row = {
        "clip_id": "c1",
        "team_0_hex": "#FF0000",
        "team_1_hex": "#0000FF",
        "team_0_label": "c1_team_0",
        "team_1_label": "c1_team_1",
        "team_0_attack_dir": "left_to_right",
        "direction_confidence": "high",
        "direction_reason": "gk_and_backline",
        "verified_by_user": False,
    }
    row.update(overrides)
    return row


def test_upsert_preserves_user_verified_rows_and_custom_labels(tmp_path: Path):
    # Review Focus #1: re-running Notebook 1 never clobbers verified user edits
    meta_path = tmp_path / "clip_metadata.csv"
    inf1 = AttackDirectionInference("left_to_right", "low", "midfield_heuristic")
    df = upsert_clip_metadata(meta_path, "clip_a", ("#FF0000", "#0000FF"), inf1)
    assert list(df.columns) == METADATA_COLUMNS

    # User edits clip_a in Drive CSV
    df.loc[df["clip_id"] == "clip_a", "team_0_label"] = "Bayern"
    df.loc[df["clip_id"] == "clip_a", "team_0_attack_dir"] = "right_to_left"
    df.loc[df["clip_id"] == "clip_a", "verified_by_user"] = True
    df.to_csv(meta_path, index=False)

    # Notebook 1 re-runs clip_a and adds clip_b
    updated = upsert_clip_metadata(meta_path, "clip_a", ("#EE0000", "#0000EE"), inf1)
    updated = upsert_clip_metadata(
        meta_path,
        "clip_b",
        ("#FFFFFF", "#111111"),
        AttackDirectionInference("left_to_right", "high", "gk_and_backline"),
    )
    row_a = updated[updated["clip_id"] == "clip_a"].iloc[0]
    assert row_a["team_0_label"] == "Bayern"
    assert row_a["team_0_attack_dir"] == "right_to_left"
    assert row_a["team_0_hex"] == "#FF0000"
    assert row_a["team_1_hex"] == "#0000FF"
    assert bool(row_a["verified_by_user"]) is True
    assert len(updated) == 2

    # Atomic write must not leave stray temp files behind
    assert [p.name for p in tmp_path.iterdir()] == ["clip_metadata.csv"]


def test_upsert_preserves_custom_labels_even_when_unverified(tmp_path: Path):
    meta_path = tmp_path / "clip_metadata.csv"
    inf_low = AttackDirectionInference("left_to_right", "low", "midfield_heuristic")
    df = upsert_clip_metadata(meta_path, "clip_a", ("#112233", "#445566"), inf_low)

    # User renames team_0_label and team_1_label without flipping verified_by_user
    df.loc[df["clip_id"] == "clip_a", "team_0_label"] = "Dortmund"
    df.loc[df["clip_id"] == "clip_a", "team_1_label"] = "Leipzig"
    df.to_csv(meta_path, index=False)

    inf_high = AttackDirectionInference("right_to_left", "high", "gk_and_backline")
    updated = upsert_clip_metadata(meta_path, "clip_a", ("#aabbcc", "#ddeeff"), inf_high)
    row = updated.iloc[0]
    assert row["team_0_label"] == "Dortmund"
    assert row["team_1_label"] == "Leipzig"
    assert row["team_0_hex"] == "#AABBCC"
    assert row["team_1_hex"] == "#DDEEFF"
    assert row["team_0_attack_dir"] == "right_to_left"
    assert row["direction_confidence"] == "high"
    assert row["direction_reason"] == "gk_and_backline"
    assert bool(row["verified_by_user"]) is False


def test_upsert_overwrite_verified_replaces_existing_row(tmp_path: Path):
    meta_path = tmp_path / "clip_metadata.csv"
    inf1 = AttackDirectionInference("left_to_right", "low", "midfield_heuristic")
    df = upsert_clip_metadata(meta_path, "clip_a", ("#FF0000", "#0000FF"), inf1)
    df.loc[df["clip_id"] == "clip_a", "team_0_label"] = "Bayern"
    df.loc[df["clip_id"] == "clip_a", "team_0_attack_dir"] = "right_to_left"
    df.loc[df["clip_id"] == "clip_a", "verified_by_user"] = True
    df.to_csv(meta_path, index=False)

    inf2 = AttackDirectionInference("left_to_right", "high", "gk_and_backline")
    updated = upsert_clip_metadata(
        meta_path,
        "clip_a",
        ("#123456", "#654321"),
        inf2,
        overwrite_verified=True,
    )
    row = updated.iloc[0]
    assert row["team_0_label"] == "clip_a_team_0"
    assert row["team_1_label"] == "clip_a_team_1"
    assert row["team_0_hex"] == "#123456"
    assert row["team_1_hex"] == "#654321"
    assert row["team_0_attack_dir"] == "left_to_right"
    assert row["direction_confidence"] == "high"
    assert bool(row["verified_by_user"]) is False


def test_upsert_parses_spreadsheet_booleans_and_leading_zero_clip_ids(tmp_path: Path):
    meta_path = tmp_path / "clip_metadata.csv"
    # Simulate Excel/Google Sheets CSV edits with string booleans and leading-zero clip IDs
    csv_text = "\n".join(
        [
            ",".join(METADATA_COLUMNS),
            "00123,#FF0000,#0000FF,CustomZero,00123_team_1,right_to_left,low,midfield_heuristic,TRUE",
            "00456,#111111,#222222,00456_team_0,00456_team_1,left_to_right,low,midfield_heuristic,False",
            "00789,#333333,#444444,00789_team_0,00789_team_1,right_to_left,low,midfield_heuristic,1",
            "00999,#555555,#666666,00999_team_0,00999_team_1,left_to_right,low,midfield_heuristic,0",
        ]
    )
    meta_path.write_text(csv_text + "\n", encoding="utf-8")

    inf_new = AttackDirectionInference("left_to_right", "high", "gk_and_backline")
    # 00123 (TRUE) and 00789 (1) must stay preserved; 00456 (False) and 00999 (0) must update
    df = upsert_clip_metadata(meta_path, "00123", ("#AAAAAA", "#BBBBBB"), inf_new)
    df = upsert_clip_metadata(meta_path, "00456", ("#AAAAAA", "#BBBBBB"), inf_new)
    df = upsert_clip_metadata(meta_path, "00789", ("#AAAAAA", "#BBBBBB"), inf_new)
    df = upsert_clip_metadata(meta_path, "00999", ("#AAAAAA", "#BBBBBB"), inf_new)

    by_id = df.set_index("clip_id")
    assert set(by_id.index) == {"00123", "00456", "00789", "00999"}
    assert by_id.loc["00123", "team_0_attack_dir"] == "right_to_left"
    assert bool(by_id.loc["00123", "verified_by_user"]) is True
    assert by_id.loc["00456", "direction_confidence"] == "high"
    assert bool(by_id.loc["00456", "verified_by_user"]) is False
    assert by_id.loc["00789", "team_0_attack_dir"] == "right_to_left"
    assert bool(by_id.loc["00789", "verified_by_user"]) is True
    assert by_id.loc["00999", "direction_confidence"] == "high"
    assert bool(by_id.loc["00999", "verified_by_user"]) is False


def test_upsert_validates_inputs(tmp_path: Path):
    meta_path = tmp_path / "clip_metadata.csv"
    good_inf = AttackDirectionInference("left_to_right", "high", "gk_and_backline")

    with pytest.raises(ValueError, match="clip_id"):
        upsert_clip_metadata(meta_path, "   ", ("#FF0000", "#0000FF"), good_inf)

    with pytest.raises(ValueError, match="team_0_attack_dir"):
        upsert_clip_metadata(
            meta_path,
            "c1",
            ("#FF0000", "#0000FF"),
            AttackDirectionInference("up_to_down", "high", "gk_and_backline"),
        )

    with pytest.raises(ValueError, match="direction_confidence"):
        upsert_clip_metadata(
            meta_path,
            "c1",
            ("#FF0000", "#0000FF"),
            AttackDirectionInference("left_to_right", "medium", "gk_and_backline"),
        )

    with pytest.raises(ValueError, match="hex"):
        upsert_clip_metadata(meta_path, "c1", ("red", "#0000FF"), good_inf)

    with pytest.raises(ValueError, match="hex"):
        upsert_clip_metadata(meta_path, "c1", ("#FF0000", "#FFF"), good_inf)


def test_normalize_mirrors_right_to_left_and_filters_low_conf_and_restarts():
    meta = pd.DataFrame(
        [
            _meta_row(
                clip_id="c1",
                team_0_label="Bayern",
                team_1_label="BVB",
                team_0_attack_dir="right_to_left",
                direction_confidence="high",
            ),
            _meta_row(
                clip_id="c2",
                team_0_hex="#FFFFFF",
                team_1_hex="#000000",
                team_0_label="c2_team_0",
                team_1_label="c2_team_1",
                team_0_attack_dir="left_to_right",
                direction_confidence="low",
                direction_reason="midfield_heuristic",
                verified_by_user=False,
            ),
        ]
    )
    raw = pd.DataFrame(
        [
            _raw_event(
                clip_id="c1",
                event_idx=0,
                x_start_raw=25.0,
                y_start_raw=34.0,
                x_end_raw=15.0,
                y_end_raw=34.0,
            ),
            _raw_event(
                clip_id="c1",
                event_idx=1,
                play_context="restart_throw_in",
                is_restart=True,
                start_frame=30,
                end_frame=40,
                start_time_s=1.2,
                end_time_s=1.6,
                x_start_raw=50.0,
                y_start_raw=1.0,
                x_end_raw=50.0,
                y_end_raw=10.0,
            ),
            _raw_event(clip_id="c2", event_idx=0),
        ]
    )

    norm, audit = normalize_events_with_metadata(raw, meta)
    assert list(norm.columns) == NORMALIZED_EVENT_COLUMNS
    assert len(norm) == 1
    assert audit["included_clips"] == ["c1"]
    assert audit["skipped_low_conf_clips"] == ["c2"]
    assert audit["missing_metadata_clips"] == []
    assert audit["invalid_metadata_clips"] == []

    row = norm.iloc[0]
    assert row["team_label"] == "Bayern"
    assert row["attack_dir"] == "right_to_left"
    # Mirrored from (25, 34) -> (15, 34) to (80, 34) -> (90, 34)
    assert np.isclose(row["x_start"], 80.0) and np.isclose(row["x_end"], 90.0)
    assert np.isclose(row["y_start"], 34.0) and np.isclose(row["y_end"], 34.0)
    assert np.isclose(row["dist_to_goal_m"], 25.0)
    assert np.isclose(row["event_length_m"], 10.0)
    assert np.isclose(row["pitch_angle_deg"], 0.0, atol=1e-6)
    assert np.isclose(row["goal_relative_angle_deg"], 0.0, atol=1e-6)
    assert np.isclose(row["goal_relative_folded_deg"], 0.0, atol=1e-6)


def test_wing_folded_angle_aligns_symmetric_cutbacks(tmp_path: Path):
    # Review Focus #4: left wing (85, 10) -> (90, 25) and right wing (85, 58) -> (90, 43) are symmetric inward passes
    meta = pd.DataFrame(
        [
            _meta_row(
                clip_id="c1",
                team_0_label="T0",
                team_1_label="T1",
                team_0_attack_dir="left_to_right",
                direction_confidence="high",
                verified_by_user=True,
            ),
        ]
    )
    raw = pd.DataFrame(
        [
            _raw_event(
                clip_id="c1",
                event_idx=0,
                x_start_raw=85.0,
                y_start_raw=10.0,
                x_end_raw=90.0,
                y_end_raw=25.0,
            ),
            _raw_event(
                clip_id="c1",
                event_idx=1,
                x_start_raw=85.0,
                y_start_raw=58.0,
                x_end_raw=90.0,
                y_end_raw=43.0,
            ),
        ]
    )
    norm, _ = normalize_events_with_metadata(raw, meta)
    assert np.isclose(
        norm.iloc[0]["goal_relative_folded_deg"],
        norm.iloc[1]["goal_relative_folded_deg"],
        atol=1e-6,
    )
    assert norm.iloc[0]["goal_relative_folded_deg"] > 0.0  # inward toward center
    assert np.isclose(
        norm.iloc[0]["goal_relative_angle_deg"],
        -norm.iloc[1]["goal_relative_angle_deg"],
        atol=1e-6,
    )

    figs_before = set(plt.get_fignums())
    swatch_file = render_team_swatches(meta, tmp_path / "swatches.png")
    assert swatch_file.exists() and swatch_file.stat().st_size > 0
    assert set(plt.get_fignums()) == figs_before


def test_wing_folded_symmetry_for_outward_passes_and_180_wraparound():
    meta = pd.DataFrame([_meta_row(clip_id="c1", team_0_attack_dir="left_to_right")])
    raw = pd.DataFrame(
        [
            # Left wing (y=5) outward toward touchline
            _raw_event(event_idx=0, x_start_raw=85.0, y_start_raw=5.0, x_end_raw=95.0, y_end_raw=2.0),
            # Right wing (y=63) symmetric outward toward touchline
            _raw_event(event_idx=1, x_start_raw=85.0, y_start_raw=63.0, x_end_raw=95.0, y_end_raw=66.0),
            # Straight backward (-x) on pitch centerline -> pitch_angle_deg == +180.0 (never -180.0)
            _raw_event(event_idx=2, x_start_raw=60.0, y_start_raw=34.0, x_end_raw=50.0, y_end_raw=34.0),
            # Straight away from goal on right wing (y=54 > 34) -> folded angle must stay +180.0 (never -180.0)
            _raw_event(event_idx=3, x_start_raw=85.0, y_start_raw=54.0, x_end_raw=65.0, y_end_raw=74.0),
            # Cardinal +90 (toward y=0) and -90 (toward y=68)
            _raw_event(event_idx=4, x_start_raw=50.0, y_start_raw=34.0, x_end_raw=50.0, y_end_raw=24.0),
            _raw_event(event_idx=5, x_start_raw=50.0, y_start_raw=34.0, x_end_raw=50.0, y_end_raw=44.0),
        ]
    )
    norm, _ = normalize_events_with_metadata(raw, meta)
    assert np.isclose(norm.iloc[0]["goal_relative_folded_deg"], norm.iloc[1]["goal_relative_folded_deg"], atol=1e-6)
    assert norm.iloc[0]["goal_relative_folded_deg"] < 0.0  # wider toward near touchline

    assert norm.iloc[2]["pitch_angle_deg"] == 180.0
    assert norm.iloc[2]["goal_relative_angle_deg"] == 180.0
    assert norm.iloc[2]["goal_relative_folded_deg"] == 180.0

    assert norm.iloc[3]["goal_relative_angle_deg"] == 180.0
    assert norm.iloc[3]["goal_relative_folded_deg"] == 180.0

    assert np.isclose(norm.iloc[4]["pitch_angle_deg"], 90.0, atol=1e-6)
    assert np.isclose(norm.iloc[5]["pitch_angle_deg"], -90.0, atol=1e-6)


def test_normalize_handles_zero_length_and_goal_center_events():
    meta = pd.DataFrame([_meta_row(clip_id="c1", team_0_attack_dir="left_to_right")])
    raw = pd.DataFrame(
        [
            # Zero-length event
            _raw_event(event_idx=0, x_start_raw=50.0, y_start_raw=34.0, x_end_raw=50.0, y_end_raw=34.0),
            # Event starting exactly at opponent goal center (105, 34)
            _raw_event(event_idx=1, x_start_raw=105.0, y_start_raw=34.0, x_end_raw=95.0, y_end_raw=34.0),
        ]
    )
    norm, _ = normalize_events_with_metadata(raw, meta)
    assert len(norm) == 2

    z = norm.iloc[0]
    assert z["event_length_m"] == 0.0
    assert np.isnan(z["pitch_angle_deg"])
    assert np.isnan(z["goal_relative_angle_deg"])
    assert np.isnan(z["goal_relative_folded_deg"])

    g = norm.iloc[1]
    assert g["dist_to_goal_m"] == 0.0
    assert g["pitch_angle_deg"] == 180.0
    assert np.isnan(g["goal_relative_angle_deg"])
    assert np.isnan(g["goal_relative_folded_deg"])


def test_normalize_team_1_opposite_direction_and_filters_flags_and_csv_strings():
    meta = pd.DataFrame(
        [
            # team_0 attacks left_to_right -> team_1 attacks right_to_left; blank team_1_label falls back
            _meta_row(
                clip_id="c_ok",
                team_0_label="HomeFC",
                team_1_label="",
                team_0_attack_dir="left_to_right",
                direction_confidence="high",
                verified_by_user="False",
            ),
            # low confidence BUT verified via string "TRUE" -> included
            _meta_row(
                clip_id="c_low_verified",
                team_0_label="VerifiedTeam",
                team_1_label="OppTeam",
                team_0_attack_dir="left_to_right",
                direction_confidence="low",
                verified_by_user="TRUE",
            ),
            # low confidence with string "False" -> skipped by default
            _meta_row(
                clip_id="c_low_unverified",
                team_0_attack_dir="left_to_right",
                direction_confidence="low",
                verified_by_user="False",
            ),
            # invalid attack dir -> invalid_metadata_clips
            _meta_row(
                clip_id="c_bad_meta",
                team_0_attack_dir="diagonal",
                direction_confidence="high",
                verified_by_user="True",
            ),
        ]
    )
    raw = pd.DataFrame(
        [
            # team_1 in c_ok -> right_to_left -> mirrored (30, 10) -> (20, 20) becomes (75, 58) -> (85, 48)
            _raw_event(
                clip_id="c_ok",
                event_idx=0,
                raw_team_id=1,
                is_restart="False",
                x_start_raw=30.0,
                y_start_raw=10.0,
                x_end_raw=20.0,
                y_end_raw=20.0,
            ),
            # invalid raw_team_id=-1 -> dropped
            _raw_event(clip_id="c_ok", event_idx=1, raw_team_id=-1, is_restart="False"),
            # low quality event
            _raw_event(clip_id="c_ok", event_idx=2, raw_team_id=0, is_restart="False", quality_flag="low"),
            # restart tagged as CSV string "True"
            _raw_event(
                clip_id="c_ok",
                event_idx=3,
                raw_team_id=0,
                play_context="restart_corner",
                is_restart="True",
            ),
            # low conf verified clip
            _raw_event(clip_id="c_low_verified", event_idx=0, raw_team_id=0, is_restart="0"),
            # low conf unverified clip
            _raw_event(clip_id="c_low_unverified", event_idx=0, raw_team_id=0, is_restart="0"),
            # missing metadata clip
            _raw_event(clip_id="c_missing", event_idx=0, raw_team_id=0),
            # invalid metadata clip
            _raw_event(clip_id="c_bad_meta", event_idx=0, raw_team_id=0),
        ]
    )

    norm, audit = normalize_events_with_metadata(raw, meta)
    assert audit == {
        "included_clips": ["c_low_verified", "c_ok"],
        "filtered_out_clips": [],
        "skipped_low_conf_clips": ["c_low_unverified"],
        "missing_metadata_clips": ["c_missing"],
        "invalid_metadata_clips": ["c_bad_meta"],
    }
    assert len(norm) == 2

    t1_row = norm[norm["clip_id"] == "c_ok"].iloc[0]
    assert t1_row["team_label"] == "c_ok_team_1"
    assert t1_row["attack_dir"] == "right_to_left"
    assert np.isclose(t1_row["x_start"], 75.0)
    assert np.isclose(t1_row["y_start"], 58.0)
    assert np.isclose(t1_row["x_end"], 85.0)
    assert np.isclose(t1_row["y_end"], 48.0)

    v_row = norm[norm["clip_id"] == "c_low_verified"].iloc[0]
    assert v_row["team_label"] == "VerifiedTeam"
    assert bool(v_row["verified_by_user"]) is True
    assert bool(v_row["is_restart"]) is False

    # Now enable all toggles
    norm_all, audit_all = normalize_events_with_metadata(
        raw,
        meta,
        include_unverified_low_conf=True,
        include_restarts=True,
        min_quality="all",
    )
    assert audit_all["included_clips"] == ["c_low_unverified", "c_low_verified", "c_ok"]
    assert audit_all["skipped_low_conf_clips"] == []
    # c_ok (3 valid team rows: idx 0, 2, 3) + c_low_verified (1) + c_low_unverified (1) = 5
    assert len(norm_all) == 5
    assert norm_all["is_restart"].dtype == bool

    # min_quality="low" also retains both high and low quality rows
    norm_low_q, _ = normalize_events_with_metadata(raw, meta, min_quality="low")
    assert len(norm_low_q) == 3

    with pytest.raises(ValueError, match="min_quality"):
        normalize_events_with_metadata(raw, meta, min_quality="invalid")


def test_normalize_empty_and_all_filtered_inputs_return_typed_schema():
    empty_raw = pd.DataFrame(columns=RAW_EVENT_COLUMNS)
    empty_meta = pd.DataFrame(columns=METADATA_COLUMNS)

    norm1, audit1 = normalize_events_with_metadata(empty_raw, empty_meta)
    assert list(norm1.columns) == NORMALIZED_EVENT_COLUMNS
    assert len(norm1) == 0
    assert audit1 == {
        "included_clips": [],
        "filtered_out_clips": [],
        "skipped_low_conf_clips": [],
        "missing_metadata_clips": [],
        "invalid_metadata_clips": [],
    }

    raw_one = pd.DataFrame([_raw_event(clip_id="orphan")])
    norm2, audit2 = normalize_events_with_metadata(raw_one, empty_meta)
    assert list(norm2.columns) == NORMALIZED_EVENT_COLUMNS
    assert len(norm2) == 0
    assert audit2["missing_metadata_clips"] == ["orphan"]

    # Custom pitch dimensions respected
    custom_pitch = PitchGeometry(length_m=100.0, width_m=60.0)
    meta_c = pd.DataFrame([_meta_row(clip_id="c1", team_0_attack_dir="right_to_left")])
    raw_c = pd.DataFrame(
        [_raw_event(clip_id="c1", x_start_raw=20.0, y_start_raw=10.0, x_end_raw=10.0, y_end_raw=10.0)]
    )
    norm3, _ = normalize_events_with_metadata(raw_c, meta_c, pitch=custom_pitch)
    assert np.isclose(norm3.iloc[0]["x_start"], 80.0)
    assert np.isclose(norm3.iloc[0]["y_start"], 50.0)
    assert np.isclose(norm3.iloc[0]["dist_to_goal_m"], np.hypot(20.0, -20.0))


def test_render_team_swatches_handles_empty_and_malformed_hex(tmp_path: Path):
    backend_before = matplotlib.get_backend()
    figs_before = set(plt.get_fignums())

    empty_out = render_team_swatches(pd.DataFrame(columns=METADATA_COLUMNS), tmp_path / "sub" / "empty.png")
    assert empty_out.exists() and empty_out.stat().st_size > 0

    bad_hex_meta = pd.DataFrame(
        [
            _meta_row(
                clip_id="clip_bad_hex",
                team_0_hex="not-a-color",
                team_1_hex="#123",
                team_0_label="Tim Sangat Panjang Sekali Namanya",
                team_1_label="Tim Lawan",
                team_0_attack_dir="right_to_left",
                direction_confidence="low",
                verified_by_user="False",
            ),
            _meta_row(
                clip_id="clip_good_hex",
                team_0_hex="#D32F2F",
                team_1_hex="#1976D2",
                team_0_label="Bayern",
                team_1_label="BVB",
                team_0_attack_dir="left_to_right",
                direction_confidence="high",
                verified_by_user="True",
            ),
        ]
    )
    mixed_out = render_team_swatches(bad_hex_meta, tmp_path / "mixed.png")
    assert mixed_out.exists() and mixed_out.stat().st_size > 0
    assert matplotlib.get_backend() == backend_before
    assert set(plt.get_fignums()) == figs_before


def test_top_level_package_exports_metadata_symbols():
    import football_tracker as ft

    for name in (
        "METADATA_COLUMNS",
        "NORMALIZED_EVENT_COLUMNS",
        "upsert_clip_metadata",
        "render_team_swatches",
        "normalize_events_with_metadata",
    ):
        assert hasattr(ft, name)
        assert name in ft.__all__


def test_upsert_handles_empty_and_header_only_csv_and_blank_unverified_labels(tmp_path: Path):
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    inf = AttackDirectionInference("left_to_right", "high", "gk_and_backline")
    df_empty = upsert_clip_metadata(empty_csv, "c1", ("#112233", "#445566"), inf)
    assert len(df_empty) == 1
    assert df_empty.iloc[0]["team_0_label"] == "c1_team_0"

    header_only = tmp_path / "header_only.csv"
    header_only.write_text(",".join(METADATA_COLUMNS) + "\n", encoding="utf-8")
    df_hdr = upsert_clip_metadata(header_only, "c2", ("#112233", "#445566"), inf)
    assert len(df_hdr) == 1
    assert df_hdr.iloc[0]["clip_id"] == "c2"

    # Blank unverified label restores default label on re-upsert
    df_hdr.loc[0, "team_0_label"] = "   "
    df_hdr.to_csv(header_only, index=False)
    df_restored = upsert_clip_metadata(header_only, "c2", ("#abcdef", "#fedcba"), inf)
    assert df_restored.iloc[0]["team_0_label"] == "c2_team_0"
    assert df_restored.iloc[0]["team_0_hex"] == "#ABCDEF"


def test_normalize_handles_nan_coordinates_nan_labels_and_rejects_duplicate_columns():
    meta = pd.DataFrame(
        [
            _meta_row(
                clip_id="c1",
                team_0_label=np.nan,
                team_1_label=None,
                team_0_attack_dir="right_to_left",
                direction_confidence="high",
            )
        ]
    )
    raw = pd.DataFrame(
        [
            # team_1 when team_0 is right_to_left -> team_1 attacks left_to_right (NOT mirrored)
            _raw_event(
                clip_id="c1",
                event_idx=0,
                raw_team_id=1,
                x_start_raw=40.0,
                y_start_raw=20.0,
                x_end_raw=50.0,
                y_end_raw=20.0,
            ),
            # NaN coordinates propagate cleanly without RuntimeWarning
            _raw_event(
                clip_id="c1",
                event_idx=1,
                raw_team_id=0,
                x_start_raw=np.nan,
                y_start_raw=34.0,
                x_end_raw=60.0,
                y_end_raw=34.0,
            ),
        ]
    )

    norm, _ = normalize_events_with_metadata(raw, meta)
    assert len(norm) == 2
    assert norm.iloc[0]["team_label"] == "c1_team_1"
    assert norm.iloc[0]["attack_dir"] == "left_to_right"
    assert np.isclose(norm.iloc[0]["x_start"], 40.0)
    assert np.isclose(norm.iloc[0]["y_start"], 20.0)
    assert norm.iloc[1]["team_label"] == "c1_team_0"
    assert np.isnan(norm.iloc[1]["pitch_angle_deg"])
    assert np.isnan(norm.iloc[1]["goal_relative_angle_deg"])
    assert np.isnan(norm.iloc[1]["goal_relative_folded_deg"])

    # Duplicate columns rejected cleanly
    dup_raw = pd.concat([raw, raw[["clip_id"]]], axis=1)
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        normalize_events_with_metadata(dup_raw, meta)


def test_render_team_swatches_decodes_valid_png_and_handles_dollar_labels(tmp_path: Path):
    import cv2

    meta = pd.DataFrame(
        [
            _meta_row(
                clip_id="clip$1$bad\\",
                team_0_label="FC $100$ \\bad",
                team_1_label="Club $200$",
                team_0_hex="#FF5500",
                team_1_hex="#0055FF",
                team_0_attack_dir="left_to_right",
                direction_confidence="high",
                verified_by_user=True,
            )
        ]
    )
    out = render_team_swatches(meta, tmp_path / "dollar_swatches.png")
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    img = cv2.imread(str(out))
    assert img is not None and img.shape[0] > 100 and img.shape[1] > 400


def test_duplicate_clip_id_uses_verified_first_in_upsert_and_normalize(tmp_path: Path):
    # Case A: verified row appears BEFORE unverified duplicate
    # Case B: unverified row appears BEFORE verified duplicate
    meta_path = tmp_path / "clip_metadata.csv"
    dup_df = pd.DataFrame(
        [
            _meta_row(
                clip_id="dup_ver_first",
                team_0_hex="#AA0000",
                team_1_hex="#00AA00",
                team_0_label="VerifiedFirst",
                team_1_label="OppA",
                team_0_attack_dir="right_to_left",
                direction_confidence="low",
                direction_reason="manual_override",
                verified_by_user=True,
            ),
            _meta_row(
                clip_id="dup_ver_first",
                team_0_hex="#111111",
                team_1_hex="#222222",
                team_0_label="StaleUnverified",
                team_1_label="OppStale",
                team_0_attack_dir="left_to_right",
                direction_confidence="low",
                direction_reason="midfield_heuristic",
                verified_by_user=False,
            ),
            _meta_row(
                clip_id="dup_ver_second",
                team_0_hex="#333333",
                team_1_hex="#444444",
                team_0_label="EarlierUnverified",
                team_1_label="OppEarlier",
                team_0_attack_dir="left_to_right",
                direction_confidence="low",
                direction_reason="midfield_heuristic",
                verified_by_user=False,
            ),
            _meta_row(
                clip_id="dup_ver_second",
                team_0_hex="#0000AA",
                team_1_hex="#AAAA00",
                team_0_label="VerifiedSecond",
                team_1_label="OppB",
                team_0_attack_dir="right_to_left",
                direction_confidence="low",
                direction_reason="manual_override",
                verified_by_user=True,
            ),
        ]
    )
    dup_df.to_csv(meta_path, index=False)

    # normalize_events_with_metadata must pick the verified row regardless of row order
    raw = pd.DataFrame(
        [
            _raw_event(clip_id="dup_ver_first", event_idx=0, x_start_raw=25.0, y_start_raw=34.0, x_end_raw=15.0, y_end_raw=34.0),
            _raw_event(clip_id="dup_ver_second", event_idx=0, x_start_raw=25.0, y_start_raw=34.0, x_end_raw=15.0, y_end_raw=34.0),
        ]
    )
    norm, audit = normalize_events_with_metadata(raw, dup_df)
    assert audit["included_clips"] == ["dup_ver_first", "dup_ver_second"]
    assert audit["skipped_low_conf_clips"] == []
    by_clip = norm.set_index("clip_id")
    assert by_clip.loc["dup_ver_first", "team_label"] == "VerifiedFirst"
    assert by_clip.loc["dup_ver_first", "attack_dir"] == "right_to_left"
    assert bool(by_clip.loc["dup_ver_first", "verified_by_user"]) is True
    assert by_clip.loc["dup_ver_second", "team_label"] == "VerifiedSecond"
    assert by_clip.loc["dup_ver_second", "attack_dir"] == "right_to_left"
    assert bool(by_clip.loc["dup_ver_second", "verified_by_user"]) is True

    # upsert_clip_metadata must preserve the verified row and deduplicate both clips
    inf_new = AttackDirectionInference("left_to_right", "high", "gk_and_backline")
    up = upsert_clip_metadata(meta_path, "dup_ver_first", ("#FFFFFF", "#000000"), inf_new)
    up = upsert_clip_metadata(meta_path, "dup_ver_second", ("#FFFFFF", "#000000"), inf_new)
    assert len(up) == 2
    up_by_id = up.set_index("clip_id")
    assert up_by_id.loc["dup_ver_first", "team_0_label"] == "VerifiedFirst"
    assert up_by_id.loc["dup_ver_first", "team_0_attack_dir"] == "right_to_left"
    assert bool(up_by_id.loc["dup_ver_first", "verified_by_user"]) is True
    assert up_by_id.loc["dup_ver_second", "team_0_label"] == "VerifiedSecond"
    assert up_by_id.loc["dup_ver_second", "team_0_attack_dir"] == "right_to_left"
    assert bool(up_by_id.loc["dup_ver_second", "verified_by_user"]) is True


def test_audit_report_tracks_filtered_out_clips_across_all_event_filters():
    meta = pd.DataFrame(
        [
            _meta_row(clip_id="c_keep"),
            _meta_row(clip_id="c_only_restart"),
            _meta_row(clip_id="c_only_low_q"),
            _meta_row(clip_id="c_only_bad_team"),
        ]
    )
    raw = pd.DataFrame(
        [
            _raw_event(clip_id="c_keep", event_idx=0, receiver_track_id="inf"),
            _raw_event(clip_id="c_only_restart", event_idx=0, play_context="restart_throw_in", is_restart=True),
            _raw_event(clip_id="c_only_low_q", event_idx=0, quality_flag="low"),
            _raw_event(clip_id="c_only_bad_team", event_idx=0, raw_team_id=-1),
        ]
    )

    norm, audit = normalize_events_with_metadata(raw, meta)
    assert len(norm) == 1
    assert set(audit["included_clips"]) == set(norm["clip_id"]) == {"c_keep"}
    assert audit["filtered_out_clips"] == ["c_only_bad_team", "c_only_low_q", "c_only_restart"]
    assert audit["skipped_low_conf_clips"] == []
    assert audit["missing_metadata_clips"] == []
    assert audit["invalid_metadata_clips"] == []

    # When 100% of events from metadata-eligible clips are filtered out
    raw_all_dropped = raw[raw["clip_id"] != "c_keep"].copy()
    norm_empty, audit_empty = normalize_events_with_metadata(raw_all_dropped, meta)
    assert list(norm_empty.columns) == NORMALIZED_EVENT_COLUMNS
    assert len(norm_empty) == 0
    assert audit_empty["included_clips"] == []
    assert audit_empty["filtered_out_clips"] == ["c_only_bad_team", "c_only_low_q", "c_only_restart"]


def test_all_four_diagonal_quadrants_and_mirrored_rtl_wing_cutbacks():
    meta = pd.DataFrame(
        [
            _meta_row(clip_id="c_ltr", team_0_attack_dir="left_to_right"),
            _meta_row(clip_id="c_rtl", team_0_attack_dir="right_to_left"),
        ]
    )
    raw = pd.DataFrame(
        [
            # 4 diagonal quadrants from (50, 34) under left_to_right
            _raw_event(clip_id="c_ltr", event_idx=0, x_start_raw=50.0, y_start_raw=34.0, x_end_raw=60.0, y_end_raw=24.0),  # +45
            _raw_event(clip_id="c_ltr", event_idx=1, x_start_raw=50.0, y_start_raw=34.0, x_end_raw=40.0, y_end_raw=24.0),  # +135
            _raw_event(clip_id="c_ltr", event_idx=2, x_start_raw=50.0, y_start_raw=34.0, x_end_raw=40.0, y_end_raw=44.0),  # -135
            _raw_event(clip_id="c_ltr", event_idx=3, x_start_raw=50.0, y_start_raw=34.0, x_end_raw=60.0, y_end_raw=44.0),  # -45
            # Left-to-right left-wing & right-wing inward cutbacks
            _raw_event(clip_id="c_ltr", event_idx=4, x_start_raw=85.0, y_start_raw=10.0, x_end_raw=90.0, y_end_raw=25.0),
            _raw_event(clip_id="c_ltr", event_idx=5, x_start_raw=85.0, y_start_raw=58.0, x_end_raw=90.0, y_end_raw=43.0),
            # Exact 180-degree rotated right-to-left counterparts (mirror to (85, 10)->(90, 25) and (85, 58)->(90, 43))
            _raw_event(clip_id="c_rtl", event_idx=0, x_start_raw=20.0, y_start_raw=58.0, x_end_raw=15.0, y_end_raw=43.0),
            _raw_event(clip_id="c_rtl", event_idx=1, x_start_raw=20.0, y_start_raw=10.0, x_end_raw=15.0, y_end_raw=25.0),
        ]
    )

    norm, _ = normalize_events_with_metadata(raw, meta)
    assert np.isclose(norm.iloc[0]["pitch_angle_deg"], 45.0, atol=1e-6)
    assert np.isclose(norm.iloc[1]["pitch_angle_deg"], 135.0, atol=1e-6)
    assert np.isclose(norm.iloc[2]["pitch_angle_deg"], -135.0, atol=1e-6)
    assert np.isclose(norm.iloc[3]["pitch_angle_deg"], -45.0, atol=1e-6)

    ltr_left, ltr_right, rtl_left, rtl_right = norm.iloc[4], norm.iloc[5], norm.iloc[6], norm.iloc[7]
    for a, b in ((ltr_left, rtl_left), (ltr_right, rtl_right)):
        for col in ("x_start", "y_start", "x_end", "y_end", "dist_to_goal_m", "event_length_m", "pitch_angle_deg", "goal_relative_angle_deg", "goal_relative_folded_deg"):
            assert np.isclose(a[col], b[col], atol=1e-6), f"Mismatch in {col}: {a[col]} vs {b[col]}"

    # All 4 symmetric wing cutbacks across both wings and both attack directions yield identical positive folded angle
    folded_vals = [r["goal_relative_folded_deg"] for r in (ltr_left, ltr_right, rtl_left, rtl_right)]
    assert all(v > 0.0 for v in folded_vals)
    assert np.allclose(folded_vals, folded_vals[0], atol=1e-6)


