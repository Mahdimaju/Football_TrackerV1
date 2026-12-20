from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from football_tracker.config import PipelineConfig
from football_tracker.trajectory import TRACK_COLUMNS

RAW_EVENT_COLUMNS: list[str] = [
    "clip_id",
    "event_idx",
    "event_type",
    "play_context",
    "is_restart",
    "raw_team_id",
    "passer_track_id",
    "receiver_track_id",
    "start_frame",
    "end_frame",
    "start_time_s",
    "end_time_s",
    "x_start_raw",
    "y_start_raw",
    "x_end_raw",
    "y_end_raw",
    "nearest_opponent_m",
    "ball_peak_speed_mps",
    "interpolated_ratio",
    "quality_flag",
]

_REQUIRED_TRACK_COLUMNS: tuple[str, ...] = (
    "frame_idx",
    "entity_type",
    "track_id",
    "raw_team_id",
    "x_raw",
    "y_raw",
    "homography_valid",
)
assert set(_REQUIRED_TRACK_COLUMNS).issubset(TRACK_COLUMNS)

_ELIGIBLE_ENTITY_TYPES: frozenset[str] = frozenset({"player", "goalkeeper"})
_INT_EVENT_COLUMNS: frozenset[str] = frozenset(
    {"event_idx", "raw_team_id", "passer_track_id", "receiver_track_id", "start_frame", "end_frame"}
)
_FLOAT_EVENT_COLUMNS: frozenset[str] = frozenset(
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
    }
)
_BOOL_EVENT_COLUMNS: frozenset[str] = frozenset({"is_restart"})

_GOAL_CORRIDOR_X_M = 5.0
_GOAL_CORRIDOR_HALF_Y_M = 10.0
_GOAL_LINE_VECTOR_HALF_Y_M = 6.0
_SHOT_ENDLINE_PROXIMITY_M = 10.0
_SHOT_MIN_COS_SIM = 0.5
_SHOT_MIN_TRAVEL_M = 1.5
_TOUCHLINE_EXIT_MARGIN_M = 1.0
_RECEPTION_CLOSE_CONTROL_M = 1.0
_RECEPTION_DEFLECTION_COS = float(np.cos(np.radians(30.0)))
_SLOW_RELEASE_SEP_MPS = 1.5
_GOAL_MOUTH_STOP_SPEED_MPS = 2.0


@dataclass(frozen=True, slots=True)
class _BallFrame:
    frame_idx: int
    time_s: float
    x: float
    y: float
    is_interpolated: bool
    speed_mps: float


@dataclass(slots=True)
class _PlayerFrame:
    track_ids: np.ndarray
    team_ids: np.ndarray
    entity_types: tuple[str, ...]
    xs: np.ndarray
    ys: np.ndarray


@dataclass(slots=True)
class _PossessionState:
    track_id: int
    team_id: int
    start_frame: int
    last_ball_idx: int
    last_player_xy: tuple[float, float]
    last_dist: float
    missing_player_frames: int = 0
    history: list[tuple[int, float]] = field(default_factory=list)
    challenger_track_id: int | None = None
    challenger_team_id: int | None = None
    challenger_count: int = 0
    challenger_start_frame: int = 0


@dataclass(slots=True)
class _FlightState:
    passer_track_id: int
    passer_team_id: int
    start_ball_idx: int
    poss_start_frame: int
    frames: list[_BallFrame] = field(default_factory=list)
    left_passer_radius: bool = False
    max_flight_dist: float = 0.0
    last_passer_dist: float | None = None
    last_passer_frame: int | None = None
    recv_cand: tuple[int, int, str] | None = None
    recv_count: int = 0
    recv_start_frame: int = 0
    recv_last_frame: int = 0
    recv_last_dist: float = 0.0
    stationary_unclaimed_frames: int = 0


def _empty_events_df() -> pd.DataFrame:
    data: dict[str, pd.Series] = {}
    for col in RAW_EVENT_COLUMNS:
        if col in _INT_EVENT_COLUMNS:
            data[col] = pd.Series(dtype="int64")
        elif col in _FLOAT_EVENT_COLUMNS:
            data[col] = pd.Series(dtype="float64")
        elif col in _BOOL_EVENT_COLUMNS:
            data[col] = pd.Series(dtype="bool")
        else:
            data[col] = pd.Series(dtype="object")
    return pd.DataFrame(data, columns=RAW_EVENT_COLUMNS)


def _valid_bool_mask(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.to_numpy(dtype=bool, na_value=False)
    return series.isin([True, np.bool_(True)]).to_numpy(dtype=bool, na_value=False)


def _to_float_array(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)


def _extract_timeline(
    tracks_df: pd.DataFrame,
    fps: float,
    config: PipelineConfig,
) -> tuple[list[_BallFrame], dict[int, _PlayerFrame], int, int]:
    if tracks_df.columns.has_duplicates:
        dupes = list(dict.fromkeys(tracks_df.columns[tracks_df.columns.duplicated()].tolist()))
        raise ValueError(f"Duplicate track columns are not allowed: {dupes}")

    missing = [col for col in _REQUIRED_TRACK_COLUMNS if col not in tracks_df.columns]
    if missing:
        raise ValueError(f"Missing required track columns for event extraction: {missing}")

    frame_num = _to_float_array(tracks_df["frame_idx"])
    finite_frame_mask = np.isfinite(frame_num) & (np.floor(frame_num) == frame_num)
    if not np.any(finite_frame_mask):
        return [], {}, 0, 0
    clip_first_frame = int(np.min(frame_num[finite_frame_mask]))
    clip_last_frame = int(np.max(frame_num[finite_frame_mask]))

    x_num = _to_float_array(tracks_df["x_raw"])
    y_num = _to_float_array(tracks_df["y_raw"])
    h_valid = _valid_bool_mask(tracks_df["homography_valid"])
    valid_mask = h_valid & finite_frame_mask & np.isfinite(x_num) & np.isfinite(y_num)
    if not np.any(valid_mask):
        return [], {}, clip_first_frame, clip_last_frame

    valid_idx = np.flatnonzero(valid_mask)
    frames_v = frame_num[valid_idx].astype(np.int64)
    xs_v = x_num[valid_idx]
    ys_v = y_num[valid_idx]

    if "time_s" in tracks_df.columns:
        time_num = _to_float_array(tracks_df["time_s"])[valid_idx]
        times_v = np.where(np.isfinite(time_num), time_num, frames_v / fps)
    else:
        times_v = frames_v / fps

    if "is_interpolated" in tracks_df.columns:
        interp_v = _valid_bool_mask(tracks_df["is_interpolated"])[valid_idx]
    else:
        interp_v = np.zeros(len(valid_idx), dtype=bool)

    if "conf" in tracks_df.columns:
        conf_v = _to_float_array(tracks_df["conf"])[valid_idx]
        conf_v = np.where(np.isfinite(conf_v), conf_v, -np.inf)
    else:
        conf_v = np.zeros(len(valid_idx), dtype=np.float64)

    entity_series = tracks_df["entity_type"].iloc[valid_idx]
    track_id_num = _to_float_array(tracks_df["track_id"])[valid_idx]
    team_id_num = _to_float_array(tracks_df["raw_team_id"])[valid_idx]

    # Deduplicate ball rows per frame: prefer non-interpolated, then highest confidence.
    is_ball = (entity_series == "ball").to_numpy(dtype=bool, na_value=False)
    ball_pos = np.flatnonzero(is_ball)
    ball_best: dict[int, tuple[bool, float, float, float, float]] = {}
    for p in ball_pos:
        f_idx = int(frames_v[p])
        cand_interp = bool(interp_v[p])
        cand_conf = float(conf_v[p])
        prev = ball_best.get(f_idx)
        if prev is None:
            ball_best[f_idx] = (cand_interp, cand_conf, float(times_v[p]), float(xs_v[p]), float(ys_v[p]))
        else:
            prev_interp, prev_conf = prev[0], prev[1]
            if (prev_interp and not cand_interp) or (prev_interp == cand_interp and cand_conf > prev_conf):
                ball_best[f_idx] = (cand_interp, cand_conf, float(times_v[p]), float(xs_v[p]), float(ys_v[p]))

    sorted_ball_frame_ids = sorted(ball_best.keys())
    ball_frames: list[_BallFrame] = []
    for i, f_idx in enumerate(sorted_ball_frame_ids):
        is_interp, _, t_s, bx, by = ball_best[f_idx]
        if i == 0:
            speed = float("nan")
        else:
            prev_bf = ball_frames[i - 1]
            gap = f_idx - prev_bf.frame_idx - 1
            if gap <= config.max_flight_nan_frames:
                dt = (f_idx - prev_bf.frame_idx) / fps
                speed = float(np.hypot(bx - prev_bf.x, by - prev_bf.y) / dt)
            else:
                speed = float("nan")
        ball_frames.append(
            _BallFrame(
                frame_idx=f_idx,
                time_s=t_s,
                x=bx,
                y=by,
                is_interpolated=is_interp,
                speed_mps=speed,
            )
        )

    # Group eligible players & goalkeepers with team_id in {0, 1} by frame.
    is_eligible_entity = entity_series.isin(_ELIGIBLE_ENTITY_TYPES).to_numpy(dtype=bool, na_value=False)
    finite_tid = np.isfinite(track_id_num) & (np.floor(track_id_num) == track_id_num)
    valid_team = np.isfinite(team_id_num) & ((team_id_num == 0.0) | (team_id_num == 1.0))
    player_pos = np.flatnonzero(is_eligible_entity & finite_tid & valid_team)

    entity_list = entity_series.tolist()
    players_raw: dict[int, list[tuple[int, int, str, float, float]]] = {}
    for p in player_pos:
        f_idx = int(frames_v[p])
        players_raw.setdefault(f_idx, []).append(
            (
                int(track_id_num[p]),
                int(team_id_num[p]),
                str(entity_list[p]),
                float(xs_v[p]),
                float(ys_v[p]),
            )
        )

    players_by_frame: dict[int, _PlayerFrame] = {}
    for f_idx, entries in players_raw.items():
        players_by_frame[f_idx] = _PlayerFrame(
            track_ids=np.array([e[0] for e in entries], dtype=np.int64),
            team_ids=np.array([e[1] for e in entries], dtype=np.int64),
            entity_types=tuple(e[2] for e in entries),
            xs=np.array([e[3] for e in entries], dtype=np.float64),
            ys=np.array([e[4] for e in entries], dtype=np.float64),
        )

    return ball_frames, players_by_frame, clip_first_frame, clip_last_frame


def _find_nearest_player(
    players: _PlayerFrame | None,
    bx: float,
    by: float,
    radius_m: float,
    prefer_track_id: int | None = None,
) -> tuple[int, int, str, float, float, float] | None:
    """Return ``(track_id, team_id, entity_type, dist, px, py)`` within ``radius_m`` or ``None``."""
    if players is None or players.track_ids.size == 0:
        return None
    dists = np.hypot(players.xs - bx, players.ys - by)
    min_dist = float(np.min(dists))
    if min_dist > radius_m:
        return None

    tied = np.flatnonzero(dists <= min_dist + 1e-9)
    if tied.size == 1:
        idx = int(tied[0])
    else:
        if prefer_track_id is not None:
            pref_matches = [int(i) for i in tied if int(players.track_ids[i]) == prefer_track_id]
            if pref_matches:
                idx = pref_matches[0]
            else:
                tied_teams = np.unique(players.team_ids[tied])
                if tied_teams.size > 1:
                    return None
                idx = int(tied[int(np.argmin(players.track_ids[tied]))])
        else:
            tied_teams = np.unique(players.team_ids[tied])
            if tied_teams.size > 1:
                return None
            idx = int(tied[int(np.argmin(players.track_ids[tied]))])

    return (
        int(players.track_ids[idx]),
        int(players.team_ids[idx]),
        players.entity_types[idx],
        float(dists[idx]),
        float(players.xs[idx]),
        float(players.ys[idx]),
    )


def _lookup_player(
    players: _PlayerFrame | None,
    track_id: int,
    bx: float,
    by: float,
) -> tuple[float, float, float] | None:
    """Return ``(dist, px, py)`` for ``track_id`` on this frame, or ``None`` if absent."""
    if players is None or players.track_ids.size == 0:
        return None
    matches = np.flatnonzero(players.track_ids == track_id)
    if matches.size == 0:
        return None
    dists = np.hypot(players.xs[matches] - bx, players.ys[matches] - by)
    best = int(matches[int(np.argmin(dists))])
    return float(np.min(dists)), float(players.xs[best]), float(players.ys[best])


def _nearest_opponent_distance(
    players: _PlayerFrame | None,
    passer_team_id: int,
    bx: float,
    by: float,
) -> float:
    if players is None or players.track_ids.size == 0:
        return float("nan")
    opp_mask = players.team_ids != passer_team_id
    if not np.any(opp_mask):
        return float("nan")
    dists = np.hypot(players.xs[opp_mask] - bx, players.ys[opp_mask] - by)
    return float(np.min(dists))


def _is_out_of_bounds(x: float, y: float, length_m: float, width_m: float) -> bool:
    return x < 0.0 or x > length_m or y < 0.0 or y > width_m


def _classify_play_context(
    ball_frames: list[_BallFrame],
    start_ball_idx: int,
    poss_start_frame: int,
    clip_first_frame: int,
    fps: float,
    config: PipelineConfig,
) -> tuple[str, bool]:
    start_ball = ball_frames[start_ball_idx]
    L = config.pitch.length_m
    W = config.pitch.width_m

    # Measure pre-release stationary dwell duration (consecutive ball frames with speed < 1.0 m/s).
    dwell_start_idx = start_ball_idx
    while dwell_start_idx > 0:
        curr = ball_frames[dwell_start_idx]
        prev = ball_frames[dwell_start_idx - 1]
        if (curr.frame_idx - prev.frame_idx - 1) > config.max_flight_nan_frames:
            break
        if not np.isfinite(curr.speed_mps) or curr.speed_mps >= config.restart_stationary_speed_mps:
            break
        dwell_start_idx -= 1
    dwell_s = (start_ball.frame_idx - ball_frames[dwell_start_idx].frame_idx) / fps

    # Locate the start of the local stationary / possession window to detect a preceding track/OOB gap.
    pre_idx = dwell_start_idx
    while pre_idx > 0:
        prev = ball_frames[pre_idx - 1]
        curr = ball_frames[pre_idx]
        if prev.frame_idx < poss_start_frame:
            break
        if (curr.frame_idx - prev.frame_idx - 1) > config.max_flight_nan_frames:
            break
        if np.hypot(prev.x - start_ball.x, prev.y - start_ball.y) > config.possession_radius_m:
            break
        pre_idx -= 1

    if pre_idx == 0:
        missing_gap_s = max(0.0, (ball_frames[0].frame_idx - clip_first_frame) / fps)
    else:
        missing_gap_s = max(
            0.0,
            (ball_frames[pre_idx].frame_idx - ball_frames[pre_idx - 1].frame_idx - 1) / fps,
        )

    oob_gap_s = 0.0
    if pre_idx > 0 and _is_out_of_bounds(ball_frames[pre_idx - 1].x, ball_frames[pre_idx - 1].y, L, W):
        oob_start_idx = pre_idx - 1
        while oob_start_idx > 0:
            prev = ball_frames[oob_start_idx - 1]
            curr = ball_frames[oob_start_idx]
            if (curr.frame_idx - prev.frame_idx - 1) > config.max_flight_nan_frames:
                break
            if not _is_out_of_bounds(prev.x, prev.y, L, W):
                break
            oob_start_idx -= 1
        oob_gap_s = (ball_frames[pre_idx].frame_idx - ball_frames[oob_start_idx].frame_idx) / fps

    preceding_gap_s = max(missing_gap_s, oob_gap_s)
    has_edge_pause_or_gap = (
        dwell_s >= config.restart_edge_dwell_s or preceding_gap_s >= config.restart_gap_s
    )

    x, y = start_ball.x, start_ball.y
    corners = ((0.0, 0.0), (0.0, W), (L, 0.0), (L, W))
    min_corner_dist = min(float(np.hypot(x - cx, y - cy)) for cx, cy in corners)
    if has_edge_pause_or_gap and min_corner_dist <= config.restart_corner_radius_m:
        return "restart_corner", True

    goal_y = W / 2.0
    in_goal_box = (
        (x <= config.restart_goal_area_x_m or x >= L - config.restart_goal_area_x_m)
        and (goal_y - _GOAL_CORRIDOR_HALF_Y_M <= y <= goal_y + _GOAL_CORRIDOR_HALF_Y_M)
    )
    if has_edge_pause_or_gap and in_goal_box:
        return "restart_goal_kick", True

    near_touchline = (
        y <= config.restart_touchline_margin_m or y >= W - config.restart_touchline_margin_m
    )
    if has_edge_pause_or_gap and near_touchline:
        return "restart_throw_in", True

    if dwell_s >= config.restart_pitch_dwell_s:
        return "restart_other", True

    return "open_play", False


def _recent_flight_velocity(
    start_ball: _BallFrame,
    flight_frames: list[_BallFrame],
) -> tuple[float, float]:
    end_ball = flight_frames[-1]
    lookback = min(3, len(flight_frames))
    anchor = flight_frames[-lookback] if lookback < len(flight_frames) else start_ball
    vx = end_ball.x - anchor.x
    vy = end_ball.y - anchor.y
    if np.hypot(vx, vy) > 1e-6:
        return vx, vy
    return end_ball.x - start_ball.x, end_ball.y - start_ball.y


def _is_shot(
    start_ball: _BallFrame,
    flight_frames: list[_BallFrame],
    peak_speed_mps: float,
    passer_team_id: int,
    receiver: tuple[int, int, str] | None,
    config: PipelineConfig,
) -> bool:
    if not flight_frames:
        return False
    # Never classify a pass/back-pass received by a teammate (including own GK) as a shot.
    if receiver is not None and receiver[1] == passer_team_id:
        return False

    end_ball = flight_frames[-1]
    dx_total = end_ball.x - start_ball.x
    dy_total = end_ball.y - start_ball.y
    travel_dist = float(np.hypot(dx_total, dy_total))
    if travel_dist < min(config.min_pass_distance_m, _SHOT_MIN_TRAVEL_M):
        return False
    if not np.isfinite(peak_speed_mps) or peak_speed_mps < config.release_speed_mps:
        return False

    vx, vy = _recent_flight_velocity(start_ball, flight_frames)
    L = config.pitch.length_m
    W = config.pitch.width_m
    goal_y = W / 2.0

    for gx in (0.0, L):
        dist_start = float(np.hypot(start_ball.x - gx, start_ball.y - goal_y))
        if dist_start > config.shot_max_dist_to_goal_m or dist_start <= 1e-9:
            continue

        advancing_to_goal = (dx_total > 0.0) if gx == L else (dx_total < 0.0)
        if not advancing_to_goal:
            continue

        dist_end = float(np.hypot(end_ball.x - gx, end_ball.y - goal_y))
        if dist_end >= dist_start:
            continue

        goal_dx = gx - start_ball.x
        goal_dy = goal_y - start_ball.y
        cos_sim = (dx_total * goal_dx + dy_total * goal_dy) / (travel_dist * dist_start)
        if cos_sim <= _SHOT_MIN_COS_SIM:
            continue

        # (a) Reaches target goal mouth corridor.
        in_goal_corridor = (
            ((gx == L and end_ball.x >= L - _GOAL_CORRIDOR_X_M) or (gx == 0.0 and end_ball.x <= _GOAL_CORRIDOR_X_M))
            and (goal_y - _GOAL_CORRIDOR_HALF_Y_M <= end_ball.y <= goal_y + _GOAL_CORRIDOR_HALF_Y_M)
        )
        if in_goal_corridor:
            return True

        # (b) Saved/caught by opposing goalkeeper inside target penalty area.
        if (
            receiver is not None
            and receiver[2] == "goalkeeper"
            and receiver[1] != passer_team_id
            and dist_end <= config.pitch.penalty_box_length_m
        ):
            return True

        # (c) Flight velocity vector intersects target goal line within [28, 40] exiting near endline.
        heading_to_goal = (vx > 1e-6) if gx == L else (vx < -1e-6)
        near_endline = abs(end_ball.x - gx) <= _SHOT_ENDLINE_PROXIMITY_M
        if receiver is None and heading_to_goal and near_endline:
            y_at_goal = end_ball.y + vy * ((gx - end_ball.x) / vx)
            if goal_y - _GOAL_LINE_VECTOR_HALF_Y_M <= y_at_goal <= goal_y + _GOAL_LINE_VECTOR_HALF_Y_M:
                return True

    return False


def _is_touchline_exit(
    start_ball: _BallFrame,
    prev_ball: _BallFrame,
    curr_ball: _BallFrame,
    config: PipelineConfig,
) -> bool:
    travel = float(np.hypot(curr_ball.x - start_ball.x, curr_ball.y - start_ball.y))
    if travel < config.min_pass_distance_m:
        return False
    dy = curr_ball.y - prev_ball.y
    W = config.pitch.width_m
    exited_top = (
        curr_ball.y <= _TOUCHLINE_EXIT_MARGIN_M
        and dy <= 0.0
        and (curr_ball.y < start_ball.y - 0.5 or curr_ball.y <= 0.0)
    )
    exited_bottom = (
        curr_ball.y >= W - _TOUCHLINE_EXIT_MARGIN_M
        and dy >= 0.0
        and (curr_ball.y > start_ball.y + 0.5 or curr_ball.y >= W)
    )
    return exited_top or exited_bottom


def _is_endline_exit(
    start_ball: _BallFrame,
    prev_ball: _BallFrame,
    curr_ball: _BallFrame,
    config: PipelineConfig,
) -> bool:
    travel = float(np.hypot(curr_ball.x - start_ball.x, curr_ball.y - start_ball.y))
    if travel < min(config.min_pass_distance_m, _SHOT_MIN_TRAVEL_M):
        return False
    dx = curr_ball.x - prev_ball.x
    L = config.pitch.length_m
    exited_right = (
        curr_ball.x >= L and dx >= 0.0 and (curr_ball.x > start_ball.x + 0.5 or curr_ball.x > L)
    )
    exited_left = (
        curr_ball.x <= 0.0 and dx <= 0.0 and (curr_ball.x < start_ball.x - 0.5 or curr_ball.x < 0.0)
    )
    return exited_right or exited_left


def _compute_peak_speed(flight_frames: list[_BallFrame]) -> float:
    finite_speeds = [fr.speed_mps for fr in flight_frames if np.isfinite(fr.speed_mps)]
    return float(max(finite_speeds)) if finite_speeds else 0.0


def _build_event_record(
    clip_id: str,
    event_idx: int,
    event_type: str,
    ball_frames: list[_BallFrame],
    players_by_frame: dict[int, _PlayerFrame],
    flight: _FlightState,
    receiver_track_id: int,
    clip_first_frame: int,
    fps: float,
    config: PipelineConfig,
) -> dict[str, Any]:
    start_ball = ball_frames[flight.start_ball_idx]
    end_ball = flight.frames[-1]
    play_context, is_restart = _classify_play_context(
        ball_frames=ball_frames,
        start_ball_idx=flight.start_ball_idx,
        poss_start_frame=flight.poss_start_frame,
        clip_first_frame=clip_first_frame,
        fps=fps,
        config=config,
    )
    nearest_opp = _nearest_opponent_distance(
        players=players_by_frame.get(start_ball.frame_idx),
        passer_team_id=flight.passer_team_id,
        bx=start_ball.x,
        by=start_ball.y,
    )
    peak_speed = _compute_peak_speed(flight.frames)
    interp_ratio = (
        float(sum(1 for fr in flight.frames if fr.is_interpolated) / len(flight.frames))
        if flight.frames
        else 0.0
    )
    quality_flag = (
        "high"
        if event_type != "unresolved" and interp_ratio <= config.max_high_quality_interp_ratio
        else "low"
    )
    return {
        "clip_id": str(clip_id),
        "event_idx": int(event_idx),
        "event_type": event_type,
        "play_context": play_context,
        "is_restart": bool(is_restart),
        "raw_team_id": int(flight.passer_team_id),
        "passer_track_id": int(flight.passer_track_id),
        "receiver_track_id": int(receiver_track_id),
        "start_frame": int(start_ball.frame_idx),
        "end_frame": int(end_ball.frame_idx),
        "start_time_s": float(start_ball.time_s),
        "end_time_s": float(end_ball.time_s),
        "x_start_raw": float(start_ball.x),
        "y_start_raw": float(start_ball.y),
        "x_end_raw": float(end_ball.x),
        "y_end_raw": float(end_ball.y),
        "nearest_opponent_m": float(nearest_opp),
        "ball_peak_speed_mps": float(peak_speed),
        "interpolated_ratio": float(interp_ratio),
        "quality_flag": quality_flag,
    }


def _classify_flight_outcome(
    start_ball: _BallFrame,
    flight_frames: list[_BallFrame],
    passer_team_id: int,
    receiver: tuple[int, int, str] | None,
    ended_by_boundary: bool,
    config: PipelineConfig,
) -> tuple[str | None, int]:
    """Return ``(event_type, receiver_track_id)`` or ``(None, -1)`` if flight should be ignored."""
    if not flight_frames:
        return None, -1

    end_ball = flight_frames[-1]
    travel_dist = float(np.hypot(end_ball.x - start_ball.x, end_ball.y - start_ball.y))
    peak_speed = _compute_peak_speed(flight_frames)

    if _is_shot(start_ball, flight_frames, peak_speed, passer_team_id, receiver, config):
        recv_id = receiver[0] if receiver is not None else -1
        return "shot", recv_id

    if receiver is not None:
        recv_tid, recv_team, _ = receiver
        if travel_dist < config.min_pass_distance_m:
            return None, -1
        if recv_team == passer_team_id:
            return "pass_completed", recv_tid
        return "pass_incomplete", recv_tid

    if ended_by_boundary and travel_dist >= config.min_pass_distance_m:
        return "pass_incomplete", -1

    return "unresolved", -1


def _walkback_gentle_release_start(
    poss: _PossessionState,
    ball_frames: list[_BallFrame],
    fps: float,
) -> int:
    """Walk back through monotonic low-speed separation frames inside the current possession."""
    if len(poss.history) < 2:
        return poss.last_ball_idx
    k = len(poss.history) - 1
    while k > 0:
        prev_idx, prev_dist = poss.history[k - 1]
        curr_idx, curr_dist = poss.history[k]
        frame_step = ball_frames[curr_idx].frame_idx - ball_frames[prev_idx].frame_idx
        if frame_step != 1:
            break
        sep_speed = (curr_dist - prev_dist) * fps
        if sep_speed >= _SLOW_RELEASE_SEP_MPS:
            k -= 1
        else:
            break
    return poss.history[k][0]


def _step_direction_deflected(
    start_ball: _BallFrame,
    flight_frames: list[_BallFrame],
) -> bool:
    if len(flight_frames) < 2:
        return False
    curr = flight_frames[-1]
    prev = flight_frames[-2]
    anchor = flight_frames[-3] if len(flight_frames) >= 3 else start_ball
    v1x, v1y = prev.x - anchor.x, prev.y - anchor.y
    v2x, v2y = curr.x - prev.x, curr.y - prev.y
    n1 = float(np.hypot(v1x, v1y))
    n2 = float(np.hypot(v2x, v2y))
    if n1 <= 1e-6 or n2 <= 1e-6:
        return False
    cos_ang = float(np.clip((v1x * v2x + v1y * v2y) / (n1 * n2), -1.0, 1.0))
    return cos_ang < _RECEPTION_DEFLECTION_COS


def extract_clip_events(
    tracks_df: pd.DataFrame,
    clip_id: str,
    fps: float,
    config: PipelineConfig | None = None,
) -> pd.DataFrame:
    """Extract raw pass, shot, and dead-ball restart events from frame-level 2D pitch tracks."""
    if isinstance(fps, bool) or not np.isfinite(fps) or float(fps) <= 0.0:
        raise ValueError(f"fps must be finite and > 0, got {fps!r}")
    fps_f = float(fps)
    cfg = config if config is not None else PipelineConfig()

    if tracks_df.empty:
        return _empty_events_df()

    ball_frames, players_by_frame, clip_first_frame, clip_last_frame = _extract_timeline(
        tracks_df, fps_f, cfg
    )
    if len(ball_frames) < 2:
        return _empty_events_df()

    events: list[dict[str, Any]] = []

    # Candidate possession state when in IDLE (neither possession nor flight active).
    cand_track_id: int | None = None
    cand_team_id: int | None = None
    cand_count = 0
    cand_start_frame = 0
    cand_last_frame = -1
    cand_history: list[tuple[int, float]] = []

    poss: _PossessionState | None = None
    flight: _FlightState | None = None

    def _reset_candidate() -> None:
        nonlocal cand_track_id, cand_team_id, cand_count, cand_start_frame, cand_last_frame, cand_history
        cand_track_id = None
        cand_team_id = None
        cand_count = 0
        cand_start_frame = 0
        cand_last_frame = -1
        cand_history = []

    def _enter_possession(
        track_id: int,
        team_id: int,
        start_frame: int,
        ball_idx: int,
        player_xy: tuple[float, float],
        dist: float,
        history: list[tuple[int, float]] | None = None,
    ) -> None:
        nonlocal poss
        _reset_candidate()
        poss = _PossessionState(
            track_id=track_id,
            team_id=team_id,
            start_frame=start_frame,
            last_ball_idx=ball_idx,
            last_player_xy=player_xy,
            last_dist=dist,
            history=list(history) if history is not None else [(ball_idx, dist)],
        )

    def _start_idle_frame(idx: int) -> None:
        nonlocal cand_track_id, cand_team_id, cand_count, cand_start_frame, cand_last_frame, cand_history
        bf = ball_frames[idx]
        players = players_by_frame.get(bf.frame_idx)
        nearest = _find_nearest_player(
            players, bf.x, bf.y, cfg.possession_radius_m, prefer_track_id=cand_track_id
        )
        if nearest is None:
            _reset_candidate()
            return
        tid, team_id, _, dist, px, py = nearest
        if (
            cand_track_id == tid
            and cand_team_id == team_id
            and bf.frame_idx == cand_last_frame + 1
        ):
            cand_count += 1
            cand_last_frame = bf.frame_idx
            cand_history.append((idx, dist))
        else:
            cand_track_id = tid
            cand_team_id = team_id
            cand_count = 1
            cand_start_frame = bf.frame_idx
            cand_last_frame = bf.frame_idx
            cand_history = [(idx, dist)]

        if cand_count >= cfg.min_possession_frames:
            _enter_possession(
                track_id=tid,
                team_id=team_id,
                start_frame=cand_start_frame,
                ball_idx=idx,
                player_xy=(px, py),
                dist=dist,
                history=cand_history,
            )

    def _emit_flight(
        active_flight: _FlightState,
        receiver: tuple[int, int, str] | None,
        ended_by_boundary: bool,
    ) -> None:
        start_ball = ball_frames[active_flight.start_ball_idx]
        event_type, recv_tid = _classify_flight_outcome(
            start_ball=start_ball,
            flight_frames=active_flight.frames,
            passer_team_id=active_flight.passer_team_id,
            receiver=receiver,
            ended_by_boundary=ended_by_boundary,
            config=cfg,
        )
        if event_type is None:
            return
        events.append(
            _build_event_record(
                clip_id=clip_id,
                event_idx=len(events),
                event_type=event_type,
                ball_frames=ball_frames,
                players_by_frame=players_by_frame,
                flight=active_flight,
                receiver_track_id=recv_tid,
                clip_first_frame=clip_first_frame,
                fps=fps_f,
                config=cfg,
            )
        )

    def _process_flight_frame(idx: int) -> None:
        nonlocal flight, poss
        assert flight is not None
        bf = ball_frames[idx]
        prev_bf = flight.frames[-1] if flight.frames else ball_frames[flight.start_ball_idx]
        missing_frames = bf.frame_idx - prev_bf.frame_idx - 1

        # Outage safety (Review Focus #5): never bridge > max_flight_nan_frames into a fake pass.
        if missing_frames > cfg.max_flight_nan_frames:
            if flight.frames:
                _emit_flight(flight, receiver=None, ended_by_boundary=False)
            flight = None
            _reset_candidate()
            _start_idle_frame(idx)
            return

        start_ball = ball_frames[flight.start_ball_idx]
        flight.frames.append(bf)
        dist_from_start = float(np.hypot(bf.x - start_ball.x, bf.y - start_ball.y))
        if dist_from_start > flight.max_flight_dist:
            flight.max_flight_dist = dist_from_start

        players = players_by_frame.get(bf.frame_idx)

        # Track whether the ball has cleared the passer's possession radius or been re-acquired.
        passer_lookup = _lookup_player(players, flight.passer_track_id, bf.x, bf.y)
        passer_sep_speed: float | None = None
        if passer_lookup is not None:
            p_dist, p_x, p_y = passer_lookup
            if p_dist > cfg.possession_radius_m:
                flight.left_passer_radius = True
            if flight.last_passer_dist is not None and flight.last_passer_frame is not None:
                dt_p = (bf.frame_idx - flight.last_passer_frame) / fps_f
                if dt_p > 0.0:
                    passer_sep_speed = (p_dist - flight.last_passer_dist) / dt_p
            flight.last_passer_dist = p_dist
            flight.last_passer_frame = bf.frame_idx
        else:
            if dist_from_start > cfg.possession_radius_m:
                flight.left_passer_radius = True

        nearest = _find_nearest_player(
            players,
            bf.x,
            bf.y,
            cfg.possession_radius_m,
            prefer_track_id=flight.recv_cand[0] if flight.recv_cand is not None else None,
        )

        # Dribble / self re-acquisition by the same passer: cancel cleanly rather than emitting a bogus pass.
        if nearest is not None and nearest[0] == flight.passer_track_id:
            tid, team_id, _, dist, px, py = nearest
            reacquired = flight.left_passer_radius or (
                (not np.isfinite(bf.speed_mps) or bf.speed_mps < cfg.release_speed_mps)
                and (passer_sep_speed is not None and passer_sep_speed <= 0.0)
            )
            if reacquired:
                # If the ball already reached the goal mouth corridor before rebounding back, keep shot check.
                if flight.max_flight_dist >= cfg.min_pass_distance_m and _is_shot(
                    start_ball, flight.frames, _compute_peak_speed(flight.frames), flight.passer_team_id, None, cfg
                ):
                    _emit_flight(flight, receiver=None, ended_by_boundary=False)
                flight = None
                _enter_possession(
                    track_id=tid,
                    team_id=team_id,
                    start_frame=bf.frame_idx,
                    ball_idx=idx,
                    player_xy=(px, py),
                    dist=dist,
                )
                return

        # Reception tracking for any player other than the passer.
        if nearest is not None and nearest[0] != flight.passer_track_id:
            flight.stationary_unclaimed_frames = 0
            tid, team_id, etype, dist, px, py = nearest
            if (
                flight.recv_cand is not None
                and flight.recv_cand[0] == tid
                and flight.recv_cand[1] == team_id
                and (bf.frame_idx - flight.recv_last_frame - 1) <= cfg.max_flight_nan_frames
            ):
                dt_r = (bf.frame_idx - flight.recv_last_frame) / fps_f
                recv_sep = (dist - flight.recv_last_dist) / dt_r if dt_r > 0.0 else 0.0
                flight.recv_count += 1
                flight.recv_last_frame = bf.frame_idx
                flight.recv_last_dist = dist
            else:
                flight.recv_cand = (tid, team_id, etype)
                flight.recv_count = 1
                flight.recv_start_frame = bf.frame_idx
                flight.recv_last_frame = bf.frame_idx
                flight.recv_last_dist = dist
                recv_sep = 0.0

            if flight.recv_count >= cfg.min_possession_frames:
                peak_so_far = _compute_peak_speed(flight.frames)
                stopped = (not np.isfinite(bf.speed_mps)) or (bf.speed_mps < cfg.restart_stationary_speed_mps)
                decelerated = (
                    np.isfinite(bf.speed_mps)
                    and peak_so_far > 1e-6
                    and bf.speed_mps < 0.6 * peak_so_far
                )
                matched_pace = (
                    np.isfinite(bf.speed_mps)
                    and bf.speed_mps < cfg.release_speed_mps
                    and recv_sep >= -0.5
                )
                deflected = _step_direction_deflected(start_ball, flight.frames)
                close_control = (
                    dist <= _RECEPTION_CLOSE_CONTROL_M
                    and recv_sep <= 0.5 * cfg.release_speed_mps
                )
                if stopped or decelerated or matched_pace or deflected or close_control:
                    completed = flight
                    flight = None
                    _emit_flight(
                        completed,
                        receiver=(tid, team_id, etype),
                        ended_by_boundary=False,
                    )
                    _enter_possession(
                        track_id=tid,
                        team_id=team_id,
                        start_frame=completed.recv_start_frame,
                        ball_idx=idx,
                        player_xy=(px, py),
                        dist=dist,
                    )
                    return
        else:
            flight.recv_cand = None
            flight.recv_count = 0

            # Endline exit (shot into goal / behind goal line, or overhit pass).
            if _is_endline_exit(start_ball, prev_bf, bf, cfg):
                completed = flight
                flight = None
                _emit_flight(completed, receiver=None, ended_by_boundary=True)
                _reset_candidate()
                return

            # Touchline exit (pass_incomplete).
            if _is_touchline_exit(start_ball, prev_bf, bf, cfg):
                completed = flight
                flight = None
                _emit_flight(completed, receiver=None, ended_by_boundary=True)
                _reset_candidate()
                return

            # Ball slows to a stop inside goal mouth corridor without teammate control -> shot.
            if (
                np.isfinite(bf.speed_mps)
                and bf.speed_mps < _GOAL_MOUTH_STOP_SPEED_MPS
                and _is_shot(
                    start_ball, flight.frames, _compute_peak_speed(flight.frames), flight.passer_team_id, None, cfg
                )
            ):
                completed = flight
                flight = None
                _emit_flight(completed, receiver=None, ended_by_boundary=False)
                _reset_candidate()
                return

            # Dead loose ball stationary in open space -> terminate cleanly as unresolved.
            if np.isfinite(bf.speed_mps) and bf.speed_mps < cfg.restart_stationary_speed_mps:
                flight.stationary_unclaimed_frames += 1
                if flight.stationary_unclaimed_frames >= max(cfg.min_possession_frames * 2, 10):
                    completed = flight
                    flight = None
                    _emit_flight(completed, receiver=None, ended_by_boundary=False)
                    _reset_candidate()
                    return
            else:
                flight.stationary_unclaimed_frames = 0

    def _begin_flight(
        current_poss: _PossessionState,
        idx: int,
        prev_bf: _BallFrame,
        fast_release: bool,
        radius_release: bool,
    ) -> _FlightState:
        start_ball_idx = (
            current_poss.last_ball_idx
            if fast_release
            else _walkback_gentle_release_start(current_poss, ball_frames, fps_f)
        )
        pre_flight_frames = list(ball_frames[start_ball_idx + 1 : idx])
        start_bf = ball_frames[start_ball_idx]
        return _FlightState(
            passer_track_id=current_poss.track_id,
            passer_team_id=current_poss.team_id,
            start_ball_idx=start_ball_idx,
            poss_start_frame=current_poss.start_frame,
            frames=pre_flight_frames,
            left_passer_radius=radius_release,
            max_flight_dist=max(
                (float(np.hypot(fr.x - start_bf.x, fr.y - start_bf.y)) for fr in pre_flight_frames),
                default=0.0,
            ),
            last_passer_dist=current_poss.last_dist,
            last_passer_frame=prev_bf.frame_idx,
        )

    for idx, bf in enumerate(ball_frames):
        if flight is not None:
            _process_flight_frame(idx)
            continue

        if poss is None:
            _start_idle_frame(idx)
            continue

        # Currently in confirmed POSSESSION.
        prev_bf = ball_frames[poss.last_ball_idx]
        missing_frames = bf.frame_idx - prev_bf.frame_idx - 1
        if missing_frames > cfg.max_flight_nan_frames:
            # Long ball outage while in possession: reset cleanly without fabricating a fake pass.
            poss = None
            _reset_candidate()
            _start_idle_frame(idx)
            continue

        players = players_by_frame.get(bf.frame_idx)
        poss_lookup = _lookup_player(players, poss.track_id, bf.x, bf.y)
        dt = (bf.frame_idx - prev_bf.frame_idx) / fps_f

        if poss_lookup is not None:
            dist_now, px, py = poss_lookup
            poss.missing_player_frames = 0
            sep_speed = (dist_now - poss.last_dist) / dt if dt > 0.0 else 0.0
            fast_release = (
                np.isfinite(bf.speed_mps)
                and bf.speed_mps >= cfg.release_speed_mps
                and sep_speed >= 0.5 * cfg.release_speed_mps
            )
            radius_release = dist_now > cfg.possession_radius_m

            if fast_release or radius_release:
                flight = _begin_flight(poss, idx, prev_bf, fast_release, radius_release)
                poss = None
                _process_flight_frame(idx)
                continue

            # Still within possession_radius_m and not releasing: check for close-quarters tackle/handoff.
            poss.last_ball_idx = idx
            poss.last_player_xy = (px, py)
            poss.last_dist = dist_now
            poss.history.append((idx, dist_now))

            nearest = _find_nearest_player(
                players, bf.x, bf.y, cfg.possession_radius_m, prefer_track_id=poss.track_id
            )
            if (
                nearest is not None
                and nearest[0] != poss.track_id
                and sep_speed < _SLOW_RELEASE_SEP_MPS
                and float(np.hypot(nearest[4] - px, nearest[5] - py)) < cfg.min_pass_distance_m
            ):
                c_tid, c_team, _, c_dist, c_px, c_py = nearest
                if poss.challenger_track_id == c_tid and poss.challenger_team_id == c_team:
                    poss.challenger_count += 1
                else:
                    poss.challenger_track_id = c_tid
                    poss.challenger_team_id = c_team
                    poss.challenger_count = 1
                    poss.challenger_start_frame = bf.frame_idx
                if poss.challenger_count >= cfg.min_possession_frames:
                    _enter_possession(
                        track_id=c_tid,
                        team_id=c_team,
                        start_frame=poss.challenger_start_frame,
                        ball_idx=idx,
                        player_xy=(c_px, c_py),
                        dist=c_dist,
                    )
            else:
                poss.challenger_track_id = None
                poss.challenger_team_id = None
                poss.challenger_count = 0
        else:
            # Possessor temporarily missing from player detections on this frame.
            dist_from_last = float(np.hypot(bf.x - poss.last_player_xy[0], bf.y - poss.last_player_xy[1]))
            sep_speed = (dist_from_last - poss.last_dist) / dt if dt > 0.0 else 0.0
            fast_release = (
                np.isfinite(bf.speed_mps)
                and bf.speed_mps >= cfg.release_speed_mps
                and sep_speed >= 0.5 * cfg.release_speed_mps
            )
            radius_release = dist_from_last > cfg.possession_radius_m

            if fast_release or radius_release:
                flight = _begin_flight(poss, idx, prev_bf, fast_release, radius_release)
                poss = None
                _process_flight_frame(idx)
                continue

            poss.missing_player_frames += 1
            if poss.missing_player_frames > cfg.max_flight_nan_frames:
                poss = None
                _reset_candidate()
                _start_idle_frame(idx)
            else:
                poss.last_ball_idx = idx
                poss.last_dist = dist_from_last
                poss.history.append((idx, dist_from_last))

    # Flush any flight still active at clip end.
    if flight is not None and flight.frames:
        end_ball = flight.frames[-1]
        trailing_outage = (clip_last_frame - end_ball.frame_idx) > cfg.max_flight_nan_frames
        players_end = players_by_frame.get(end_ball.frame_idx)
        nearest_end = _find_nearest_player(
            players_end,
            end_ball.x,
            end_ball.y,
            cfg.possession_radius_m,
            prefer_track_id=flight.recv_cand[0] if flight.recv_cand is not None else None,
        )
        # Ignore incomplete short dribble still at the passer's feet at clip end.
        if (
            not trailing_outage
            and nearest_end is not None
            and nearest_end[0] == flight.passer_track_id
            and flight.max_flight_dist < cfg.min_pass_distance_m
        ):
            flight = None
        else:
            receiver_end: tuple[int, int, str] | None = None
            if nearest_end is not None and nearest_end[0] != flight.passer_track_id:
                tid, team_id, etype, dist, _, _ = nearest_end
                if flight.recv_count >= cfg.min_possession_frames or (
                    not trailing_outage
                    and (
                        dist <= _RECEPTION_CLOSE_CONTROL_M
                        or (not np.isfinite(end_ball.speed_mps) or end_ball.speed_mps < cfg.release_speed_mps)
                    )
                ):
                    receiver_end = (tid, team_id, etype)
            _emit_flight(flight, receiver=receiver_end, ended_by_boundary=False)

    if not events:
        return _empty_events_df()

    df = pd.DataFrame(events, columns=RAW_EVENT_COLUMNS)
    for col in _INT_EVENT_COLUMNS:
        df[col] = df[col].astype("int64")
    for col in _FLOAT_EVENT_COLUMNS:
        df[col] = df[col].astype("float64")
    for col in _BOOL_EVENT_COLUMNS:
        df[col] = df[col].astype("bool")
    return df
