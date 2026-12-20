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

