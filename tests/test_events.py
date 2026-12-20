from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import football_tracker
from football_tracker.config import PipelineConfig
from football_tracker.events import RAW_EVENT_COLUMNS, extract_clip_events


def _build_synthetic_clip(
    ball_xy: list[tuple[float, float]],
    players_spec: list[tuple[int, str, int, float, float]],
    fps: float = 25.0,
    interpolated_frames: set[int] | None = None,
    invalid_homography_frames: set[int] | None = None,
) -> pd.DataFrame:
    """Build synthetic frame-level tracks; players_spec items are (track_id, entity_type, team_id, x, y)."""
    interp_set = interpolated_frames or set()
    invalid_set = invalid_homography_frames or set()
    rows = []
    for f, (bx, by) in enumerate(ball_xy):
        h_valid = f not in invalid_set
        rows.append(
            {
                "frame_idx": f,
                "time_s": f / fps,
                "entity_type": "ball",
                "track_id": -1,
                "raw_team_id": -1,
                "x_raw": bx,
                "y_raw": by,
                "px_x": 0.0,
                "px_y": 0.0,
                "conf": 0.9,
                "homography_valid": h_valid,
                "is_interpolated": f in interp_set,
            }
        )
        for tid, etype, team, px, py in players_spec:
            rows.append(
                {
                    "frame_idx": f,
                    "time_s": f / fps,
                    "entity_type": etype,
                    "track_id": tid,
                    "raw_team_id": team,
                    "x_raw": px,
                    "y_raw": py,
                    "px_x": 0.0,
                    "px_y": 0.0,
                    "conf": 0.9,
                    "homography_valid": h_valid,
                    "is_interpolated": False,
                }
            )
    return pd.DataFrame(rows)


def test_extracts_open_play_completed_pass_and_nearest_opponent():
    # Frames 0-4: carrier at (50, 34); frames 5-19: ball flies to teammate at (65, 24); frames 20-25: teammate holds
    ball = (
        [(50.0, 34.0)] * 5
        + [(50.0 + (i + 1) * 1.0, 34.0 - (i + 1) * (10.0 / 15.0)) for i in range(15)]
        + [(65.0, 24.0)] * 6
    )
    players = [
        (1, "player", 0, 50.0, 34.0),  # passer
        (2, "player", 0, 65.0, 24.0),  # teammate receiver
        (3, "player", 1, 54.0, 34.0),  # opponent 4.0m away at release
    ]
    events = extract_clip_events(_build_synthetic_clip(ball, players), clip_id="c1", fps=25.0)
    assert list(events.columns) == RAW_EVENT_COLUMNS
    assert len(events) == 1
    ev = events.iloc[0]
    assert ev["clip_id"] == "c1"
    assert ev["event_idx"] == 0
    assert ev["event_type"] == "pass_completed"
    assert ev["play_context"] == "open_play"
    assert bool(ev["is_restart"]) is False
    assert ev["raw_team_id"] == 0
    assert ev["passer_track_id"] == 1
    assert ev["receiver_track_id"] == 2
    assert ev["start_frame"] == 4
    assert np.isclose(ev["x_start_raw"], 50.0, atol=0.1)
    assert np.isclose(ev["y_start_raw"], 34.0, atol=0.1)
    assert np.isclose(ev["x_end_raw"], 65.0, atol=0.1)
    assert np.isclose(ev["y_end_raw"], 24.0, atol=0.1)
    assert np.isclose(ev["nearest_opponent_m"], 4.0, atol=0.5)
    assert ev["ball_peak_speed_mps"] > 20.0
    assert np.isclose(ev["interpolated_ratio"], 0.0)
    assert ev["quality_flag"] == "high"


def test_extracts_shot_entering_goal_mouth():
    # Release from (86, 34) toward right goal mouth (104, 35) at high speed
    ball = (
        [(86.0, 34.0)] * 5
        + [(86.0 + (i + 1) * 1.2, 34.0 + (i + 1) * (1.0 / 15.0)) for i in range(15)]
        + [(104.0, 35.0)] * 4
    )
    players = [
        (1, "player", 0, 86.0, 34.0),
        (9, "goalkeeper", 1, 103.5, 35.0),
    ]
    events = extract_clip_events(_build_synthetic_clip(ball, players), clip_id="c2", fps=25.0)
    assert len(events) == 1
    ev = events.iloc[0]
    assert ev["event_type"] == "shot"
    assert ev["play_context"] == "open_play"
    assert bool(ev["is_restart"]) is False
    assert ev["raw_team_id"] == 0
    assert ev["quality_flag"] == "high"


def test_tags_touchline_throw_in_as_restart():
    # 15 frames stationary on touchline y=1.0m (>= 0.5s dwell), then thrown inward to (52, 12)
    ball = (
        [(50.0, 1.0)] * 16
        + [(50.0 + (i + 1) * 0.2, 1.0 + (i + 1) * 1.1) for i in range(10)]
        + [(52.0, 12.0)] * 5
    )
    players = [(1, "player", 0, 50.0, 1.0), (2, "player", 0, 52.0, 12.0)]
    events = extract_clip_events(_build_synthetic_clip(ball, players), clip_id="c3", fps=25.0)
    assert len(events) == 1
    ev = events.iloc[0]
    assert ev["event_type"] == "pass_completed"
    assert ev["play_context"] == "restart_throw_in"
    assert bool(ev["is_restart"]) is True


def test_events_do_not_bridge_long_ball_outage():
    # Review Focus #5: 18 NaN ball frames between possessions produce unresolved/no fake pass
    ball = [(30.0, 34.0)] * 5 + [(np.nan, np.nan)] * 18 + [(70.0, 34.0)] * 6
    players = [(1, "player", 0, 30.0, 34.0), (2, "player", 0, 70.0, 34.0)]
    events = extract_clip_events(_build_synthetic_clip(ball, players), clip_id="c4", fps=25.0)
    assert list(events.columns) == RAW_EVENT_COLUMNS
    assert not ((events["event_type"] == "pass_completed") & (events["quality_flag"] == "high")).any()
    assert not (events["event_type"] == "pass_completed").any()


def test_extracts_incomplete_pass_on_opponent_interception_and_touchline_exit():
    # Opponent interception in midfield
    ball_int = (
        [(40.0, 34.0)] * 5
        + [(40.0 + (i + 1) * 1.0, 34.0) for i in range(12)]
        + [(52.0, 34.0)] * 5
    )
    players_int = [
        (1, "player", 0, 40.0, 34.0),
        (7, "player", 1, 52.0, 34.0),
    ]
    ev_int = extract_clip_events(_build_synthetic_clip(ball_int, players_int), clip_id="int", fps=25.0)
    assert len(ev_int) == 1
    assert ev_int.iloc[0]["event_type"] == "pass_incomplete"
    assert ev_int.iloc[0]["passer_track_id"] == 1
    assert ev_int.iloc[0]["receiver_track_id"] == 7
    assert ev_int.iloc[0]["quality_flag"] == "high"

    # Pass exiting top touchline (y <= 1.0)
    ball_oob = (
        [(50.0, 12.0)] * 5
        + [(50.0 + (i + 1) * 0.4, 12.0 - (i + 1) * 1.0) for i in range(13)]
    )
    players_oob = [(1, "player", 0, 50.0, 12.0)]
    ev_oob = extract_clip_events(_build_synthetic_clip(ball_oob, players_oob), clip_id="oob", fps=25.0)
    assert len(ev_oob) == 1
    assert ev_oob.iloc[0]["event_type"] == "pass_incomplete"
    assert ev_oob.iloc[0]["receiver_track_id"] == -1
    assert ev_oob.iloc[0]["y_end_raw"] <= 1.0
    assert ev_oob.iloc[0]["quality_flag"] == "high"


def test_extracts_left_goal_shot_gk_save_and_vector_endline_shot():
    # 1. Left-goal shot into goal mouth (raw un-mirrored coordinates)
    ball_left = (
        [(22.0, 34.0)] * 5
        + [(22.0 - (i + 1) * 1.4, 34.0 - (i + 1) * 0.1) for i in range(15)]
        + [(1.0, 32.5)] * 4
    )
    players_left = [
        (11, "player", 1, 22.0, 34.0),
        (99, "goalkeeper", 0, 2.0, 33.0),
    ]
    ev_left = extract_clip_events(_build_synthetic_clip(ball_left, players_left), clip_id="left_shot", fps=25.0)
    assert len(ev_left) == 1
    assert ev_left.iloc[0]["event_type"] == "shot"
    assert ev_left.iloc[0]["raw_team_id"] == 1
    assert ev_left.iloc[0]["quality_flag"] == "high"

    # 2. Shot saved by opposing GK at edge of 6-yard box (x=96, outside x>=100 corridor but inside 16.5m)
    ball_save = (
        [(80.0, 34.0)] * 5
        + [(80.0 + (i + 1) * 1.6, 34.0) for i in range(10)]
        + [(96.0, 34.0)] * 5
    )
    players_save = [
        (1, "player", 0, 80.0, 34.0),
        (9, "goalkeeper", 1, 96.0, 34.0),
    ]
    ev_save = extract_clip_events(_build_synthetic_clip(ball_save, players_save), clip_id="gk_save", fps=25.0)
    assert len(ev_save) == 1
    assert ev_save.iloc[0]["event_type"] == "shot"
    assert ev_save.iloc[0]["receiver_track_id"] == 9
    assert ev_save.iloc[0]["quality_flag"] == "high"

    # 3. Shot whose velocity vector intersects target goal line within [28, 40] and exits near endline
    ball_vec = (
        [(84.0, 33.0)] * 5
        + [(84.0 + (i + 1) * 1.4, 33.0 + (i + 1) * 0.2) for i in range(10)]
    )
    players_vec = [(1, "player", 0, 84.0, 33.0)]
    ev_vec = extract_clip_events(_build_synthetic_clip(ball_vec, players_vec), clip_id="vec_shot", fps=25.0)
    assert len(ev_vec) == 1
    assert ev_vec.iloc[0]["event_type"] == "shot"
    assert ev_vec.iloc[0]["quality_flag"] == "high"


def test_backpass_to_own_goalkeeper_is_pass_completed_not_shot():
    # Team 0 defender at (24, 34) passes rapidly back to Team 0 GK at (4, 34)
    ball = (
        [(24.0, 34.0)] * 5
        + [(24.0 - (i + 1) * 1.0, 34.0) for i in range(20)]
        + [(4.0, 34.0)] * 5
    )
    players = [
        (4, "player", 0, 24.0, 34.0),
        (1, "goalkeeper", 0, 4.0, 34.0),
    ]
    events = extract_clip_events(_build_synthetic_clip(ball, players), clip_id="backpass", fps=25.0)
    assert len(events) == 1
    ev = events.iloc[0]
    assert ev["event_type"] == "pass_completed"
    assert ev["passer_track_id"] == 4
    assert ev["receiver_track_id"] == 1
    assert ev["quality_flag"] == "high"


def test_tags_corner_goal_kick_free_kick_gap_throw_in_and_open_play_wing_dribble():
    # 1. Corner kick (near touchline AND corner -> must be restart_corner, not throw-in)
    ball_corner = (
        [(104.0, 1.0)] * 16
        + [(104.0 - (i + 1) * 1.0, 1.0 + (i + 1) * 2.5) for i in range(12)]
        + [(92.0, 31.0)] * 5
    )
    players_corner = [(1, "player", 0, 104.0, 1.0), (2, "player", 0, 92.0, 31.0)]
    ev_corner = extract_clip_events(_build_synthetic_clip(ball_corner, players_corner), clip_id="corner", fps=25.0)
    assert len(ev_corner) == 1
    assert ev_corner.iloc[0]["play_context"] == "restart_corner"
    assert bool(ev_corner.iloc[0]["is_restart"]) is True

    # 2. Goal kick from 6-yard goal area after stationary pause
    ball_gk = (
        [(5.0, 34.0)] * 16
        + [(5.0 + (i + 1) * 2.0, 34.0) for i in range(15)]
        + [(35.0, 34.0)] * 5
    )
    players_gk = [(1, "goalkeeper", 0, 5.0, 34.0), (2, "player", 0, 35.0, 34.0)]
    ev_gk = extract_clip_events(_build_synthetic_clip(ball_gk, players_gk), clip_id="gkick", fps=25.0)
    assert len(ev_gk) == 1
    assert ev_gk.iloc[0]["play_context"] == "restart_goal_kick"
    assert bool(ev_gk.iloc[0]["is_restart"]) is True

    # 3. Free kick / kickoff in midfield (>= 1.5s dwell -> 40 frames at 25fps)
    ball_fk = (
        [(52.5, 34.0)] * 42
        + [(52.5 + (i + 1) * 1.2, 34.0 + (i + 1) * 0.5) for i in range(10)]
        + [(64.5, 39.0)] * 5
    )
    players_fk = [(1, "player", 0, 52.5, 34.0), (2, "player", 0, 64.5, 39.0)]
    ev_fk = extract_clip_events(_build_synthetic_clip(ball_fk, players_fk), clip_id="fk", fps=25.0)
    assert len(ev_fk) == 1
    assert ev_fk.iloc[0]["play_context"] == "restart_other"
    assert bool(ev_fk.iloc[0]["is_restart"]) is True

    # 4. Throw-in triggered by preceding >= 1.0s ball gap (even with short 0.16s hold)
    ball_gap_ti = (
        [(np.nan, np.nan)] * 28
        + [(50.0, 66.5)] * 5
        + [(50.0 + (i + 1) * 0.2, 66.5 - (i + 1) * 1.0) for i in range(10)]
        + [(52.0, 56.5)] * 5
    )
    players_gap_ti = [(1, "player", 0, 50.0, 66.5), (2, "player", 0, 52.0, 56.5)]
    ev_gap_ti = extract_clip_events(_build_synthetic_clip(ball_gap_ti, players_gap_ti), clip_id="gap_ti", fps=25.0)
    assert len(ev_gap_ti) == 1
    assert ev_gap_ti.iloc[0]["play_context"] == "restart_throw_in"
    assert bool(ev_gap_ti.iloc[0]["is_restart"]) is True

    # 5. Open-play winger dribbling fast along touchline (y=1.5m) then crossing must stay open_play
    rows = []
    fps = 25.0
    for f in range(20):
        # Dribbling at 5 m/s (0.2 m/frame) along y=1.5
        px = 40.0 + f * 0.2
        rows.append({
            "frame_idx": f, "time_s": f / fps, "entity_type": "ball", "track_id": -1,
            "raw_team_id": -1, "x_raw": px + 0.4, "y_raw": 1.5, "px_x": 0.0, "px_y": 0.0,
            "conf": 0.9, "homography_valid": True, "is_interpolated": False,
        })
        rows.append({
            "frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 1,
            "raw_team_id": 0, "x_raw": px, "y_raw": 1.5, "px_x": 0.0, "px_y": 0.0,
            "conf": 0.9, "homography_valid": True, "is_interpolated": False,
        })
        rows.append({
            "frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 2,
            "raw_team_id": 0, "x_raw": 48.0, "y_raw": 16.5, "px_x": 0.0, "px_y": 0.0,
            "conf": 0.9, "homography_valid": True, "is_interpolated": False,
        })
    # Cross inward over frames 20..34, then received at (48.0, 16.5) on frames 35..39
    start_x = 40.0 + 19 * 0.2 + 0.4  # 44.2
    for i in range(15):
        f = 20 + i
        bx = start_x + (i + 1) * ((48.0 - start_x) / 15.0)
        by = 1.5 + (i + 1) * (15.0 / 15.0)
        rows.append({
            "frame_idx": f, "time_s": f / fps, "entity_type": "ball", "track_id": -1,
            "raw_team_id": -1, "x_raw": bx, "y_raw": by, "px_x": 0.0, "px_y": 0.0,
            "conf": 0.9, "homography_valid": True, "is_interpolated": False,
        })
        rows.append({
            "frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 1,
            "raw_team_id": 0, "x_raw": 43.8, "y_raw": 1.5, "px_x": 0.0, "px_y": 0.0,
            "conf": 0.9, "homography_valid": True, "is_interpolated": False,
        })
        rows.append({
            "frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 2,
            "raw_team_id": 0, "x_raw": 48.0, "y_raw": 16.5, "px_x": 0.0, "px_y": 0.0,
            "conf": 0.9, "homography_valid": True, "is_interpolated": False,
        })
    for f in range(35, 40):
        rows.append({
            "frame_idx": f, "time_s": f / fps, "entity_type": "ball", "track_id": -1,
            "raw_team_id": -1, "x_raw": 48.0, "y_raw": 16.5, "px_x": 0.0, "px_y": 0.0,
            "conf": 0.9, "homography_valid": True, "is_interpolated": False,
        })
        rows.append({
            "frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 2,
            "raw_team_id": 0, "x_raw": 48.0, "y_raw": 16.5, "px_x": 0.0, "px_y": 0.0,
            "conf": 0.9, "homography_valid": True, "is_interpolated": False,
        })
    ev_wing = extract_clip_events(pd.DataFrame(rows), clip_id="wing_open", fps=fps)
    assert len(ev_wing) == 1
    assert ev_wing.iloc[0]["event_type"] == "pass_completed"
    assert ev_wing.iloc[0]["play_context"] == "open_play"
    assert bool(ev_wing.iloc[0]["is_restart"]) is False


def test_flight_outage_terminates_as_unresolved_low_quality():
    # Ball is released in midfield, flies 4 frames, then vanishes for 8 frames (> 5), then appears at teammate
    ball = (
        [(30.0, 34.0)] * 5
        + [(30.0 + (i + 1) * 1.2, 34.0) for i in range(4)]
        + [(np.nan, np.nan)] * 8
        + [(65.0, 34.0)] * 6
    )
    players = [(1, "player", 0, 30.0, 34.0), (2, "player", 0, 65.0, 34.0)]
    events = extract_clip_events(_build_synthetic_clip(ball, players), clip_id="outage_flight", fps=25.0)
    assert len(events) == 1
    ev = events.iloc[0]
    assert ev["event_type"] == "unresolved"
    assert ev["quality_flag"] == "low"
    assert ev["receiver_track_id"] == -1
    assert ev["end_frame"] == 8


def test_dribble_touch_ignored_and_bystander_not_false_interception():
    # 1. Dribble touch: player nudges ball 1.8m ahead at 6 m/s then runs up to re-acquire
    fps = 25.0
    rows = []
    for f in range(5):
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "ball", "track_id": -1, "raw_team_id": -1, "x_raw": 40.0, "y_raw": 34.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 1, "raw_team_id": 0, "x_raw": 40.0, "y_raw": 34.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
    # Nudges ball ahead 1.8m over 6 frames (7.5 m/s) while player trails slightly, then player catches up
    for i in range(6):
        f = 5 + i
        bx = 40.0 + (i + 1) * 0.3
        px = 40.0 + (i + 1) * 0.1
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "ball", "track_id": -1, "raw_team_id": -1, "x_raw": bx, "y_raw": 34.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 1, "raw_team_id": 0, "x_raw": px, "y_raw": 34.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
    for f in range(11, 17):
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "ball", "track_id": -1, "raw_team_id": -1, "x_raw": 41.8, "y_raw": 34.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 1, "raw_team_id": 0, "x_raw": 41.8, "y_raw": 34.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
    ev_dribble = extract_clip_events(pd.DataFrame(rows), clip_id="dribble", fps=fps)
    assert ev_dribble.empty
    assert list(ev_dribble.columns) == RAW_EVENT_COLUMNS

    # 2. Pass flying straight past a bystander opponent standing 1.6m off the pass line
    ball_pass = (
        [(40.0, 34.0)] * 5
        + [(40.0 + (i + 1) * 1.0, 34.0) for i in range(20)]
        + [(60.0, 34.0)] * 5
    )
    players_pass = [
        (1, "player", 0, 40.0, 34.0),
        (2, "player", 0, 60.0, 34.0),
        (9, "player", 1, 50.0, 32.4),  # bystander 1.6m off line
    ]
    ev_pass = extract_clip_events(_build_synthetic_clip(ball_pass, players_pass), clip_id="bystander", fps=25.0)
    assert len(ev_pass) == 1
    assert ev_pass.iloc[0]["event_type"] == "pass_completed"
    assert ev_pass.iloc[0]["receiver_track_id"] == 2


def test_zero_opponent_empty_invalid_homography_nullable_dtypes_referee_and_interp_quality():
    # Zero opponents (only team 0 + referee) -> nearest_opponent_m must be NaN; high interp ratio -> quality_flag low
    ball = (
        [(40.0, 34.0)] * 5
        + [(40.0 + (i + 1) * 1.0, 34.0) for i in range(10)]
        + [(50.0, 34.0)] * 5
    )
    players = [
        (1, "player", 0, 40.0, 34.0),
        (2, "player", 0, 50.0, 34.0),
        (99, "referee", -1, 41.0, 34.0),  # referee close to passer must be ignored
    ]
    # Mark 6 of 10 flight frames (frames 5..10) as interpolated -> 0.6 > 0.4
    df = _build_synthetic_clip(ball, players, interpolated_frames={5, 6, 7, 8, 9, 10})
    # Convert boolean columns to pandas nullable boolean dtype with a pd.NA row on an extra invalid frame
    df["homography_valid"] = df["homography_valid"].astype("boolean")
    df["is_interpolated"] = df["is_interpolated"].astype("boolean")
    extra_na = pd.DataFrame([{
        "frame_idx": 99, "time_s": 99 / 25.0, "entity_type": "ball", "track_id": -1,
        "raw_team_id": -1, "x_raw": 50.0, "y_raw": 34.0, "px_x": 0.0, "px_y": 0.0,
        "conf": 0.9, "homography_valid": pd.NA, "is_interpolated": pd.NA,
    }])
    extra_na["homography_valid"] = extra_na["homography_valid"].astype("boolean")
    extra_na["is_interpolated"] = extra_na["is_interpolated"].astype("boolean")
    df = pd.concat([df, extra_na], ignore_index=True)

    events = extract_clip_events(df, clip_id="zero_opp", fps=25.0)
    assert len(events) == 1
    ev = events.iloc[0]
    assert ev["event_type"] == "pass_completed"
    assert np.isnan(ev["nearest_opponent_m"])
    assert ev["interpolated_ratio"] > 0.4
    assert ev["quality_flag"] == "low"

    # Empty DataFrame and zero-player close-up clip return empty DataFrame with exact schema
    empty_ev = extract_clip_events(pd.DataFrame(), clip_id="empty", fps=25.0)
    assert empty_ev.empty
    assert list(empty_ev.columns) == RAW_EVENT_COLUMNS

    ball_only = _build_synthetic_clip([(50.0, 34.0)] * 10, [], fps=25.0)
    ball_only_ev = extract_clip_events(ball_only, clip_id="closeup", fps=25.0)
    assert ball_only_ev.empty
    assert list(ball_only_ev.columns) == RAW_EVENT_COLUMNS

    # Invalid homography frames excluded completely
    all_bad = _build_synthetic_clip(ball, players, invalid_homography_frames=set(range(len(ball))))
    bad_ev = extract_clip_events(all_bad, clip_id="bad_h", fps=25.0)
    assert bad_ev.empty
    assert list(bad_ev.columns) == RAW_EVENT_COLUMNS

    # Invalid fps validation
    with pytest.raises(ValueError):
        extract_clip_events(df, clip_id="bad_fps", fps=0.0)
    with pytest.raises(ValueError):
        extract_clip_events(df, clip_id="bad_fps", fps=-25.0)
    with pytest.raises(ValueError):
        extract_clip_events(df, clip_id="bad_fps", fps=np.nan)


def test_multi_event_sequence_and_top_level_exports():
    # Sequence: P1 -> P2 (pass_completed), P2 -> P3 (pass_completed), P3 -> right goal (shot)
    ball = (
        [(50.0, 34.0)] * 5
        + [(50.0 + (i + 1) * 1.5, 34.0) for i in range(10)]  # -> (65, 34)
        + [(65.0, 34.0)] * 5
        + [(65.0 + (i + 1) * 2.0, 34.0) for i in range(10)]  # -> (85, 34)
        + [(85.0, 34.0)] * 5
        + [(85.0 + (i + 1) * 1.9, 34.0) for i in range(10)]  # -> (104, 34)
        + [(104.0, 34.0)] * 4
    )
    players = [
        (1, "player", 0, 50.0, 34.0),
        (2, "player", 0, 65.0, 34.0),
        (3, "player", 0, 85.0, 34.0),
        (9, "goalkeeper", 1, 103.5, 34.0),
    ]
    events = extract_clip_events(
        _build_synthetic_clip(ball, players),
        clip_id="seq",
        fps=25.0,
        config=PipelineConfig(),
    )
    assert list(events["event_idx"]) == [0, 1, 2]
    assert list(events["event_type"]) == ["pass_completed", "pass_completed", "shot"]
    assert list(events["passer_track_id"]) == [1, 2, 3]
    assert list(events["receiver_track_id"]) == [2, 3, 9]
    assert all(events["quality_flag"] == "high")

    assert football_tracker.RAW_EVENT_COLUMNS == RAW_EVENT_COLUMNS
    assert football_tracker.extract_clip_events is extract_clip_events


def test_gentle_low_speed_pass_throw_in_empty_net_shot_and_trailing_outage():
    # 1. Slow 3.5 m/s (0.14 m/frame) rolled pass of 4.0m still triggers and walks back start_frame cleanly
    n_steps = 29  # 29 * 0.14 = 4.06m
    ball_slow = (
        [(50.0, 34.0)] * 5
        + [(50.0 + (i + 1) * 0.14, 34.0) for i in range(n_steps)]
        + [(54.06, 34.0)] * 5
    )
    players_slow = [(1, "player", 0, 50.0, 34.0), (2, "player", 0, 54.06, 34.0)]
    ev_slow = extract_clip_events(_build_synthetic_clip(ball_slow, players_slow), clip_id="slow", fps=25.0)
    assert len(ev_slow) == 1
    assert ev_slow.iloc[0]["event_type"] == "pass_completed"
    assert ev_slow.iloc[0]["start_frame"] == 4
    assert np.isclose(ev_slow.iloc[0]["x_start_raw"], 50.0, atol=0.1)

    # 2. Gentle 3.5 m/s throw-in from y=1.0 after >= 0.5s stationary dwell retains restart_throw_in tag
    ball_gentle_ti = (
        [(50.0, 1.0)] * 16
        + [(50.0, 1.0 + (i + 1) * 0.14) for i in range(45)]  # 6.3m inward
        + [(50.0, 7.3)] * 5
    )
    players_gentle_ti = [(1, "player", 0, 50.0, 1.0), (2, "player", 0, 50.0, 7.3)]
    ev_gti = extract_clip_events(_build_synthetic_clip(ball_gentle_ti, players_gentle_ti), clip_id="gti", fps=25.0)
    assert len(ev_gti) == 1
    assert ev_gti.iloc[0]["event_type"] == "pass_completed"
    assert ev_gti.iloc[0]["play_context"] == "restart_throw_in"
    assert bool(ev_gti.iloc[0]["is_restart"]) is True

    # 3. Unreceived shot into empty goal mouth (no GK) that stops in the net -> shot with receiver_track_id == -1
    ball_empty_net = (
        [(88.0, 34.0)] * 5
        + [(88.0 + (i + 1) * 1.1, 34.0 - (i + 1) * 0.2) for i in range(15)]
        + [(104.5, 31.0)] * 6
    )
    players_empty_net = [(1, "player", 0, 88.0, 34.0)]
    ev_net = extract_clip_events(_build_synthetic_clip(ball_empty_net, players_empty_net), clip_id="net", fps=25.0)
    assert len(ev_net) == 1
    assert ev_net.iloc[0]["event_type"] == "shot"
    assert ev_net.iloc[0]["receiver_track_id"] == -1
    assert ev_net.iloc[0]["quality_flag"] == "high"

    # 4. Trailing long ball outage (> 5 NaN frames at clip end) prevents fake unconfirmed 1-frame reception
    ball_trail = (
        [(40.0, 34.0)] * 5
        + [(40.0 + (i + 1) * 1.6, 34.0) for i in range(6)]  # frames 5..10: 41.6..49.6 (only frame 10 within 2.5m of P2)
        + [(np.nan, np.nan)] * 8
    )
    players_trail = [(1, "player", 0, 40.0, 34.0), (2, "player", 0, 50.5, 34.0)]
    ev_trail = extract_clip_events(_build_synthetic_clip(ball_trail, players_trail), clip_id="trail", fps=25.0)
    assert len(ev_trail) == 1
    assert ev_trail.iloc[0]["event_type"] == "unresolved"
    assert ev_trail.iloc[0]["quality_flag"] == "low"

    # 5. Missing required column raises ValueError
    with pytest.raises(ValueError, match="Missing required track columns"):
        extract_clip_events(pd.DataFrame([{"frame_idx": 0}]), clip_id="bad_cols", fps=25.0)


def test_close_bystander_within_1m_and_friction_slowing_pass_no_false_interception():
    # 1. Fast pass (25 m/s) zips 0.8m past an opposing defender straight to a teammate
    ball_fast = (
        [(40.0, 34.0)] * 5
        + [(40.0 + (i + 1) * 1.0, 34.0) for i in range(20)]
        + [(60.0, 34.0)] * 5
    )
    players_fast = [
        (1, "player", 0, 40.0, 34.0),
        (2, "player", 0, 60.0, 34.0),
        (9, "player", 1, 50.0, 33.2),  # 0.8m off pass line (<= 1.0m)
    ]
    ev_fast = extract_clip_events(_build_synthetic_clip(ball_fast, players_fast), clip_id="close_byst", fps=25.0)
    assert len(ev_fast) == 1
    assert ev_fast.iloc[0]["event_type"] == "pass_completed"
    assert ev_fast.iloc[0]["passer_track_id"] == 1
    assert ev_fast.iloc[0]["receiver_track_id"] == 2

    # 2. Long pass gradually decelerating by natural grass friction (25 -> 11 m/s) passing 1.8m from bystander
    pos_x = 30.0
    flight_fric = []
    for i in range(28):
        step = max(0.44, 1.0 - i * 0.022)  # 25 m/s smoothly down to 11 m/s
        pos_x += step
        flight_fric.append((pos_x, 34.0))
    ball_fric = [(30.0, 34.0)] * 5 + flight_fric + [(pos_x, 34.0)] * 5
    players_fric = [
        (1, "player", 0, 30.0, 34.0),
        (2, "player", 0, pos_x, 34.0),
        (9, "player", 1, flight_fric[18][0], 32.2),  # bystander 1.8m off line where speed < 0.6 * peak
    ]
    ev_fric = extract_clip_events(_build_synthetic_clip(ball_fric, players_fric), clip_id="fric_byst", fps=25.0)
    assert len(ev_fric) == 1
    assert ev_fric.iloc[0]["event_type"] == "pass_completed"
    assert ev_fric.iloc[0]["receiver_track_id"] == 2

    # 3. Clip ends mid-flight while fast ball passes 0.8m from a bystander -> unresolved, NOT false pass
    ball_cut = [(40.0, 34.0)] * 5 + [(40.0 + (i + 1) * 1.0, 34.0) for i in range(10)]
    players_cut = [
        (1, "player", 0, 40.0, 34.0),
        (9, "player", 1, 50.0, 33.2),
    ]
    ev_cut = extract_clip_events(_build_synthetic_clip(ball_cut, players_cut), clip_id="cut_byst", fps=25.0)
    assert len(ev_cut) == 1
    assert ev_cut.iloc[0]["event_type"] == "unresolved"
    assert ev_cut.iloc[0]["quality_flag"] == "low"


def test_in_bounds_wing_pass_near_touchline_not_aborted_while_oob_cross_exits():
    # 1. Live in-bounds wing pass running near touchline (y = 0.9..0.6 for several frames before receiver) completes
    ball_wing = (
        [(35.0, 1.5)] * 5
        + [(35.0 + (i + 1) * 1.0, 1.5 - (i + 1) * (0.9 / 20.0)) for i in range(20)]
        + [(55.0, 0.6)] * 5
    )
    players_wing = [
        (1, "player", 0, 35.0, 1.5),
        (2, "player", 0, 55.0, 0.6),
    ]
    ev_wing = extract_clip_events(_build_synthetic_clip(ball_wing, players_wing), clip_id="wing_ok", fps=25.0)
    assert len(ev_wing) == 1
    assert ev_wing.iloc[0]["event_type"] == "pass_completed"
    assert ev_wing.iloc[0]["receiver_track_id"] == 2
    assert ev_wing.iloc[0]["quality_flag"] == "high"

    # 2. Pass crossing y <= 0.0 while a defender stands near touchline -> boundary exit (receiver_track_id == -1)
    ball_cross = (
        [(40.0, 6.0)] * 5
        + [(40.0 + (i + 1) * 0.5, 6.0 - (i + 1) * 0.9) for i in range(8)]  # reaches y = -0.3 on i=6, -1.2 on i=7
    )
    players_cross = [
        (1, "player", 0, 40.0, 6.0),
        (7, "player", 1, 43.5, 0.4),  # standing near touchline inside pitch
    ]
    ev_cross = extract_clip_events(_build_synthetic_clip(ball_cross, players_cross), clip_id="oob_cross", fps=25.0)
    assert len(ev_cross) == 1
    assert ev_cross.iloc[0]["event_type"] == "pass_incomplete"
    assert ev_cross.iloc[0]["receiver_track_id"] == -1

    # 3. Pass heading toward touchline that disappears into a long outage at y=0.7m -> pass_incomplete (1m margin on outage)
    ball_oob_outage = (
        [(40.0, 8.0)] * 5
        + [(40.0 + (i + 1) * 0.4, 8.0 - (i + 1) * 0.9125) for i in range(8)]  # ends at y = 0.70
        + [(np.nan, np.nan)] * 10
    )
    players_oob_outage = [(1, "player", 0, 40.0, 8.0)]
    ev_oob_out = extract_clip_events(
        _build_synthetic_clip(ball_oob_outage, players_oob_outage), clip_id="oob_outage", fps=25.0
    )
    assert len(ev_oob_out) == 1
    assert ev_oob_out.iloc[0]["event_type"] == "pass_incomplete"
    assert ev_oob_out.iloc[0]["receiver_track_id"] == -1


def test_sprinting_dribble_reacquires_without_stale_flight():
    # Player sprints at 7.0 m/s, nudges ball 1.2m ahead at 10 m/s, catches back up at 6.5 m/s, then passes at frame 20
    fps = 25.0
    rows = []
    # Frames 0..4: running start at 6.0 m/s (0.24 m/frame)
    px, bx = 30.0, 30.3
    for f in range(5):
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "ball", "track_id": -1, "raw_team_id": -1, "x_raw": bx, "y_raw": 34.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 1, "raw_team_id": 0, "x_raw": px, "y_raw": 34.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 2, "raw_team_id": 0, "x_raw": 52.0, "y_raw": 24.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        px += 0.24
        bx += 0.24
    # Frames 5..7: heavy dribble touch (ball 10 m/s = 0.40/f, player 6.5 m/s = 0.26/f -> sep_speed = 3.5 m/s >= 2.5!)
    for f in range(5, 8):
        px += 0.26
        bx += 0.40
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "ball", "track_id": -1, "raw_team_id": -1, "x_raw": bx, "y_raw": 34.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 1, "raw_team_id": 0, "x_raw": px, "y_raw": 34.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 2, "raw_team_id": 0, "x_raw": 52.0, "y_raw": 24.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
    # Frames 8..19: player sprints at 7.5 m/s (0.30/f) catching ball rolling at 6.5 m/s (0.26/f -> still > 5.0 m/s!)
    for f in range(8, 20):
        px += 0.30
        bx += 0.26
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "ball", "track_id": -1, "raw_team_id": -1, "x_raw": bx, "y_raw": 34.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 1, "raw_team_id": 0, "x_raw": px, "y_raw": 34.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 2, "raw_team_id": 0, "x_raw": 52.0, "y_raw": 24.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
    pass_start_x = bx
    # Frames 20..31: actual pass from (pass_start_x, 34) to teammate at (52, 24)
    for i in range(12):
        f = 20 + i
        cur_bx = pass_start_x + (i + 1) * ((52.0 - pass_start_x) / 12.0)
        cur_by = 34.0 - (i + 1) * (10.0 / 12.0)
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "ball", "track_id": -1, "raw_team_id": -1, "x_raw": cur_bx, "y_raw": cur_by, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 1, "raw_team_id": 0, "x_raw": px, "y_raw": 34.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 2, "raw_team_id": 0, "x_raw": 52.0, "y_raw": 24.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
    for f in range(32, 37):
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "ball", "track_id": -1, "raw_team_id": -1, "x_raw": 52.0, "y_raw": 24.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 2, "raw_team_id": 0, "x_raw": 52.0, "y_raw": 24.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})

    ev = extract_clip_events(pd.DataFrame(rows), clip_id="sprint_dribble", fps=fps)
    assert len(ev) == 1
    assert ev.iloc[0]["event_type"] == "pass_completed"
    # Release must be from frame 19 (after sprint re-acquisition), NOT stale frame 4!
    assert ev.iloc[0]["start_frame"] == 19
    assert np.isclose(ev.iloc[0]["x_start_raw"], pass_start_x, atol=0.2)


def test_stopped_through_ball_and_near_parallel_byline_cross_and_corner_not_shots():
    # 1. Through-ball rolling to a halt at x=96m (outside goal mouth corridor) must be unresolved, NOT shot
    steps = [1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
    x = 88.15
    flight_tb = []
    for s in steps:
        x += s
        flight_tb.append((x, 34.0))
    ball_tb = [(88.15, 34.0)] * 5 + flight_tb + [(x, 34.0)] * 12  # stops at x=96.0
    players_tb = [(1, "player", 0, 88.15, 34.0)]
    ev_tb = extract_clip_events(_build_synthetic_clip(ball_tb, players_tb), clip_id="through_ball", fps=25.0)
    assert len(ev_tb) == 1
    assert ev_tb.iloc[0]["event_type"] == "unresolved"
    assert ev_tb.iloc[0]["quality_flag"] == "low"

    # 2. Near-parallel byline cross (101, 10) -> (102, 34) caught by opposing GK is pass_incomplete, NOT shot
    ball_cross = (
        [(101.0, 10.0)] * 5
        + [(101.0 + (i + 1) * (1.0 / 15.0), 10.0 + (i + 1) * (24.0 / 15.0)) for i in range(15)]
        + [(102.0, 34.0)] * 5
    )
    players_cross = [(1, "player", 0, 101.0, 10.0), (9, "goalkeeper", 1, 102.0, 34.0)]
    ev_cross = extract_clip_events(_build_synthetic_clip(ball_cross, players_cross), clip_id="byline_cross", fps=25.0)
    assert len(ev_cross) == 1
    assert ev_cross.iloc[0]["event_type"] == "pass_incomplete"

    # 3. In-swinging corner (104.0, 0.5) -> (104.5, 34.0) caught by opposing GK is pass_incomplete + restart_corner, NOT shot
    ball_inswing = (
        [(104.0, 0.5)] * 16
        + [(104.0 + (i + 1) * (0.5 / 15.0), 0.5 + (i + 1) * (33.5 / 15.0)) for i in range(15)]
        + [(104.5, 34.0)] * 5
    )
    players_inswing = [(1, "player", 0, 104.0, 0.5), (9, "goalkeeper", 1, 104.5, 34.0)]
    ev_corner = extract_clip_events(_build_synthetic_clip(ball_inswing, players_inswing), clip_id="inswing", fps=25.0)
    assert len(ev_corner) == 1
    assert ev_corner.iloc[0]["event_type"] == "pass_incomplete"
    assert ev_corner.iloc[0]["play_context"] == "restart_corner"
    assert bool(ev_corner.iloc[0]["is_restart"]) is True


def test_jittered_free_kick_dwell_and_oob_from_frame_zero_throw_in():
    # 1. Free kick at (52.5, 34.0) for 42 frames with +-0.15m homography jitter (3.75 m/s frame-to-frame!) + 1 wind-up frame
    rng = np.random.default_rng(7)
    jitter_hold = [
        (52.5 + float(rng.uniform(-0.15, 0.15)), 34.0 + float(rng.uniform(-0.15, 0.15)))
        for _ in range(42)
    ]
    jitter_hold[-1] = (52.75, 34.05)  # 0.25m wind-up nudge on release frame
    ball_fk = (
        jitter_hold
        + [(52.75 + (i + 1) * 1.2, 34.05 + (i + 1) * 0.3) for i in range(12)]
        + [(67.15, 37.65)] * 5
    )
    players_fk = [(1, "player", 0, 52.5, 34.0), (2, "player", 0, 67.15, 37.65)]
    ev_fk = extract_clip_events(_build_synthetic_clip(ball_fk, players_fk), clip_id="jitter_fk", fps=25.0)
    assert len(ev_fk) == 1
    assert ev_fk.iloc[0]["play_context"] == "restart_other"
    assert bool(ev_fk.iloc[0]["is_restart"]) is True

    # 2. Throw-in taker walking outside touchline (y = -0.5) from frame 0 at 1.5 m/s for 1.2s, releasing from (50, -0.5)
    fps = 25.0
    rows = []
    for f in range(30):
        bx = 48.2 + f * 0.06  # 1.5 m/s along y=-0.5 -> dwell_s < 0.5s, but OOB for 1.16s >= 1.0s!
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "ball", "track_id": -1, "raw_team_id": -1, "x_raw": bx, "y_raw": -0.5, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 1, "raw_team_id": 0, "x_raw": bx, "y_raw": -0.5, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 2, "raw_team_id": 0, "x_raw": 52.0, "y_raw": 11.5, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
    sx = 48.2 + 29 * 0.06
    for i in range(12):
        f = 30 + i
        cur_bx = sx + (i + 1) * ((52.0 - sx) / 12.0)
        cur_by = -0.5 + (i + 1) * (12.0 / 12.0)
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "ball", "track_id": -1, "raw_team_id": -1, "x_raw": cur_bx, "y_raw": cur_by, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 1, "raw_team_id": 0, "x_raw": sx, "y_raw": -0.5, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 2, "raw_team_id": 0, "x_raw": 52.0, "y_raw": 11.5, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
    for f in range(42, 47):
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "ball", "track_id": -1, "raw_team_id": -1, "x_raw": 52.0, "y_raw": 11.5, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 2, "raw_team_id": 0, "x_raw": 52.0, "y_raw": 11.5, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})

    ev_oob_ti = extract_clip_events(pd.DataFrame(rows), clip_id="oob_ti", fps=fps)
    assert len(ev_oob_ti) == 1
    assert ev_oob_ti.iloc[0]["event_type"] == "pass_completed"
    assert ev_oob_ti.iloc[0]["play_context"] == "restart_throw_in"
    assert bool(ev_oob_ti.iloc[0]["is_restart"]) is True

    # 3. Ball OOB along y=-0.5 for 1.1s then steps inside y=0.5 one frame before release -> still restart_throw_in
    rows_step_in = []
    for f in range(28):
        bx = 48.0 + f * 0.06  # 1.5 m/s along y=-0.5
        rows_step_in.append({"frame_idx": f, "time_s": f / fps, "entity_type": "ball", "track_id": -1, "raw_team_id": -1, "x_raw": bx, "y_raw": -0.5, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows_step_in.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 1, "raw_team_id": 0, "x_raw": bx, "y_raw": -0.5, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows_step_in.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 2, "raw_team_id": 0, "x_raw": 52.0, "y_raw": 12.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
    sx2 = 48.0 + 27 * 0.06
    # Frame 28: steps inside pitch to y=0.5 (in-bounds!) just before releasing on frame 29
    rows_step_in.append({"frame_idx": 28, "time_s": 28 / fps, "entity_type": "ball", "track_id": -1, "raw_team_id": -1, "x_raw": sx2, "y_raw": 0.5, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
    rows_step_in.append({"frame_idx": 28, "time_s": 28 / fps, "entity_type": "player", "track_id": 1, "raw_team_id": 0, "x_raw": sx2, "y_raw": 0.5, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
    rows_step_in.append({"frame_idx": 28, "time_s": 28 / fps, "entity_type": "player", "track_id": 2, "raw_team_id": 0, "x_raw": 52.0, "y_raw": 12.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
    for i in range(12):
        f = 29 + i
        cur_bx = sx2 + (i + 1) * ((52.0 - sx2) / 12.0)
        cur_by = 0.5 + (i + 1) * (11.5 / 12.0)
        rows_step_in.append({"frame_idx": f, "time_s": f / fps, "entity_type": "ball", "track_id": -1, "raw_team_id": -1, "x_raw": cur_bx, "y_raw": cur_by, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows_step_in.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 1, "raw_team_id": 0, "x_raw": sx2, "y_raw": 0.5, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows_step_in.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 2, "raw_team_id": 0, "x_raw": 52.0, "y_raw": 12.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
    for f in range(41, 46):
        rows_step_in.append({"frame_idx": f, "time_s": f / fps, "entity_type": "ball", "track_id": -1, "raw_team_id": -1, "x_raw": 52.0, "y_raw": 12.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
        rows_step_in.append({"frame_idx": f, "time_s": f / fps, "entity_type": "player", "track_id": 2, "raw_team_id": 0, "x_raw": 52.0, "y_raw": 12.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False})
    ev_step_in = extract_clip_events(pd.DataFrame(rows_step_in), clip_id="oob_step_in", fps=fps)
    assert len(ev_step_in) == 1
    assert ev_step_in.iloc[0]["event_type"] == "pass_completed"
    assert ev_step_in.iloc[0]["play_context"] == "restart_throw_in"
    assert bool(ev_step_in.iloc[0]["is_restart"]) is True


def test_one_touch_deflected_wall_pass_emits_both_passes():
    # P1 (40, 34) passes to P2 (55, 34); P2 immediately 1-touch deflects 90 deg to P3 (55, 20) with zero dwell
    ball = (
        [(40.0, 34.0)] * 5
        + [(40.0 + (i + 1) * 1.0, 34.0) for i in range(15)]  # frames 5..19 -> arrives at (55, 34) on frame 19
        + [(55.0, 34.0 - (i + 1) * 1.0) for i in range(14)]  # frames 20..33 -> immediately flies up to (55, 20)
        + [(55.0, 20.0)] * 5
    )
    players = [
        (1, "player", 0, 40.0, 34.0),
        (2, "player", 0, 55.0, 34.0),
        (3, "player", 0, 55.0, 20.0),
    ]
    ev = extract_clip_events(_build_synthetic_clip(ball, players), clip_id="wall_pass", fps=25.0)
    assert len(ev) == 2
    assert list(ev["event_type"]) == ["pass_completed", "pass_completed"]
    assert list(ev["passer_track_id"]) == [1, 2]
    assert list(ev["receiver_track_id"]) == [2, 3]
    # Pass 1 ends at contact frame 19 (55, 34); Pass 2 starts at contact frame 19 (55, 34) and ends at (55, 20)
    assert ev.iloc[0]["end_frame"] == 19
    assert np.isclose(ev.iloc[0]["x_end_raw"], 55.0, atol=0.1)
    assert np.isclose(ev.iloc[0]["y_end_raw"], 34.0, atol=0.1)
    assert ev.iloc[1]["start_frame"] == 19
    assert np.isclose(ev.iloc[1]["x_start_raw"], 55.0, atol=0.1)
    assert np.isclose(ev.iloc[1]["y_start_raw"], 34.0, atol=0.1)
    assert np.isclose(ev.iloc[1]["x_end_raw"], 55.0, atol=0.1)
    assert np.isclose(ev.iloc[1]["y_end_raw"], 20.0, atol=0.1)

    # 2. One-touch deflection contacted at 1.2m offset from P2 (purely deflected, never <= 1.0m)
    players_off = [
        (1, "player", 0, 40.0, 34.0),
        (2, "player", 0, 55.0, 35.2),  # 1.2m from contact point (55.0, 34.0)
        (3, "player", 0, 55.0, 20.0),
    ]
    ev_off = extract_clip_events(_build_synthetic_clip(ball, players_off), clip_id="wall_off", fps=25.0)
    assert len(ev_off) == 2
    assert list(ev_off["event_type"]) == ["pass_completed", "pass_completed"]
    assert list(ev_off["passer_track_id"]) == [1, 2]
    assert list(ev_off["receiver_track_id"]) == [2, 3]
    assert ev_off.iloc[0]["end_frame"] == 19
    assert np.isclose(ev_off.iloc[0]["y_end_raw"], 34.0, atol=0.1)
    assert ev_off.iloc[1]["start_frame"] == 19
    assert np.isclose(ev_off.iloc[1]["y_start_raw"], 34.0, atol=0.1)


def test_minor_guards_np_bool_fps_duplicate_ball_missing_optional_cols_single_frame_shuffled_and_walkback_gap():
    ball = (
        [(50.0, 34.0)] * 5
        + [(50.0 + (i + 1) * 1.0, 34.0) for i in range(12)]
        + [(62.0, 34.0)] * 5
    )
    players = [(1, "player", 0, 50.0, 34.0), (2, "player", 0, 62.0, 34.0)]
    base_df = _build_synthetic_clip(ball, players)

    # 1. np.bool_ fps rejected
    with pytest.raises(ValueError):
        extract_clip_events(base_df, clip_id="npbool", fps=np.bool_(True))

    # 2. Shuffled row order and missing optional columns (time_s, is_interpolated, conf) yield identical result
    minimal_shuffled = (
        base_df.drop(columns=["time_s", "is_interpolated", "conf"])
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )
    ev_base = extract_clip_events(base_df, clip_id="dup", fps=25.0)
    ev_shuf = extract_clip_events(minimal_shuffled, clip_id="dup", fps=25.0)
    assert len(ev_shuf) == 1
    assert ev_shuf.iloc[0]["event_type"] == ev_base.iloc[0]["event_type"]
    assert ev_shuf.iloc[0]["start_frame"] == ev_base.iloc[0]["start_frame"]
    assert np.isclose(ev_shuf.iloc[0]["start_time_s"], ev_base.iloc[0]["start_time_s"])

    # 3. Duplicate ball rows on same frame prefer non-interpolated then highest conf
    noisy_dupes = pd.DataFrame([
        {"frame_idx": 10, "time_s": 10 / 25.0, "entity_type": "ball", "track_id": -1, "raw_team_id": -1, "x_raw": 99.0, "y_raw": 1.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.99, "homography_valid": True, "is_interpolated": True},
        {"frame_idx": 10, "time_s": 10 / 25.0, "entity_type": "ball", "track_id": -1, "raw_team_id": -1, "x_raw": 5.0, "y_raw": 1.0, "px_x": 0.0, "px_y": 0.0, "conf": 0.10, "homography_valid": True, "is_interpolated": False},
    ])
    ev_dupe = extract_clip_events(pd.concat([noisy_dupes, base_df], ignore_index=True), clip_id="dupe", fps=25.0)
    assert len(ev_dupe) == 1
    assert ev_dupe.iloc[0]["event_type"] == "pass_completed"
    assert ev_dupe.iloc[0]["quality_flag"] == "high"

    # 4. Single-frame clip returns empty DataFrame with exact schema
    single = base_df[base_df["frame_idx"] == 0]
    ev_single = extract_clip_events(single, clip_id="one", fps=25.0)
    assert ev_single.empty
    assert list(ev_single.columns) == RAW_EVENT_COLUMNS

    # 5. Gentle 3.5 m/s pass with a 1-frame missing-ball gap during initial separation still walks back to frame 4
    ball_gap_walk = (
        [(50.0, 34.0)] * 5
        + [(50.0 + (i + 1) * 0.14, 34.0) for i in range(29)]
        + [(54.06, 34.0)] * 5
    )
    ball_gap_walk[10] = (np.nan, np.nan)  # 1-frame dropout inside slow separation
    ev_gw = extract_clip_events(
        _build_synthetic_clip(ball_gap_walk, [(1, "player", 0, 50.0, 34.0), (2, "player", 0, 54.06, 34.0)]),
        clip_id="gw",
        fps=25.0,
    )
    assert len(ev_gw) == 1
    assert ev_gw.iloc[0]["event_type"] == "pass_completed"
    assert ev_gw.iloc[0]["start_frame"] == 4


