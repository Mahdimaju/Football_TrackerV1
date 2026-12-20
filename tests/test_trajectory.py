import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from football_tracker import (
    TRACK_COLUMNS as TOP_LEVEL_TRACK_COLUMNS,
    clean_ball_trajectory as top_level_clean_ball_trajectory,
    load_tracks as top_level_load_tracks,
    save_tracks as top_level_save_tracks,
)
from football_tracker.trajectory import (
    TRACK_COLUMNS,
    clean_ball_trajectory,
    load_tracks,
    save_tracks,
)


def test_ball_cleaner_rejects_teleport_outlier_and_interpolates_short_gap():
    fps = 25.0
    frames = np.arange(15)
    # Moving smoothly at 10 m/s (0.4 m/frame) along x
    xy = np.column_stack([20.0 + frames * 0.4, np.full(15, 34.0)])
    xy_original = xy.copy()
    xy[5] = [90.0, 10.0]  # impossible teleport (> 40 m/s)
    xy[8:11] = np.nan  # 3-frame short gap (<= 10)
    xy_before = xy.copy()

    cleaned, interp_mask, speed = clean_ball_trajectory(frames, xy, fps=fps)

    # Caller's input array must not be mutated
    np.testing.assert_array_equal(np.isnan(xy), np.isnan(xy_before))
    np.testing.assert_allclose(xy[~np.isnan(xy)], xy_before[~np.isnan(xy_before)])

    assert cleaned.shape == (15, 2)
    assert interp_mask.shape == (15,) and interp_mask.dtype == bool
    assert speed.shape == (15,)
    assert np.allclose(cleaned[5], [22.0, 34.0], atol=0.1)
    assert bool(interp_mask[5]) is True
    assert np.all(interp_mask[8:11])
    assert not np.any(interp_mask[[0, 1, 2, 3, 4, 6, 7, 11, 12, 13, 14]])
    assert np.allclose(cleaned[9], [23.6, 34.0], atol=0.1)
    assert np.allclose(cleaned, xy_original, atol=1e-6)
    assert np.isnan(speed[0])
    assert np.allclose(speed[1:15], 10.0, atol=1.0)


def test_ball_cleaner_does_not_interpolate_long_gaps():
    # Review Focus #5: gap > 10 frames stays NaN so no fake pass bridges outage
    frames = np.arange(30)
    xy = np.column_stack([20.0 + frames * 0.5, np.full(30, 34.0)])
    xy[5:20] = np.nan  # 15-frame gap > max_gap_frames=10

    cleaned, interp_mask, speed = clean_ball_trajectory(frames, xy, fps=25.0, max_gap_frames=10)

    assert np.all(np.isnan(cleaned[5:20]))
    assert not np.any(interp_mask[5:20])
    assert np.all(np.isnan(speed[5:21]))
    assert np.isnan(speed[0])
    assert np.allclose(speed[1:5], 12.5, atol=1e-6)
    assert np.allclose(speed[21:30], 12.5, atol=1e-6)


def test_ball_cleaner_rejects_frame_zero_outlier_without_discarding_trajectory():
    fps = 25.0
    frames = np.arange(12)
    xy = np.column_stack([20.0 + frames * 0.4, np.full(12, 34.0)])
    xy[0] = [95.0, 5.0]  # false detection on very first frame

    cleaned, interp_mask, speed = clean_ball_trajectory(frames, xy, fps=fps)

    # Frame 0 must be rejected and NOT extrapolated
    assert np.all(np.isnan(cleaned[0]))
    assert bool(interp_mask[0]) is False
    assert np.isnan(speed[0])
    assert np.isnan(speed[1])  # start of real valid segment
    assert np.allclose(cleaned[1:], xy[1:], atol=1e-6)
    assert not np.any(interp_mask[1:])
    assert np.allclose(speed[2:], 10.0, atol=1e-6)


def test_ball_cleaner_handles_leading_nan_then_outlier_and_keeps_valid_frame_zero_before_spike():
    fps = 25.0
    frames = np.arange(10)

    # Case A: leading NaNs, then first valid detection is an outlier, followed by consistent trajectory
    xy_a = np.column_stack([30.0 + frames * 0.4, np.full(10, 20.0)])
    xy_a[0:2] = np.nan
    xy_a[2] = [98.0, 62.0]  # outlier at first valid detection
    cleaned_a, interp_a, speed_a = clean_ball_trajectory(frames, xy_a, fps=fps)
    assert np.all(np.isnan(cleaned_a[0:3]))
    assert not np.any(interp_a[0:3])
    assert np.allclose(cleaned_a[3:], xy_a[3:], atol=1e-6)
    assert np.all(np.isnan(speed_a[0:4]))
    assert np.allclose(speed_a[4:], 10.0, atol=1e-6)

    # Case B: frame 0 is valid, frame 1 is a single-frame outlier, frames 2..9 are valid
    xy_b = np.column_stack([30.0 + frames * 0.4, np.full(10, 20.0)])
    expected_b = xy_b.copy()
    xy_b[1] = [98.0, 62.0]
    cleaned_b, interp_b, speed_b = clean_ball_trajectory(frames, xy_b, fps=fps)
    assert np.allclose(cleaned_b, expected_b, atol=1e-6)
    assert bool(interp_b[0]) is False
    assert bool(interp_b[1]) is True
    assert not np.any(interp_b[2:])
    assert np.isnan(speed_b[0])
    assert np.allclose(speed_b[1:], 10.0, atol=1e-6)


def test_ball_cleaner_gap_boundaries_and_no_extrapolation():
    fps = 25.0
    frames = np.arange(25)
    base = np.column_stack([10.0 + frames * 0.4, np.full(25, 34.0)])

    # Exact max_gap_frames=10 interior gap IS interpolated
    xy_exact = base.copy()
    xy_exact[5:15] = np.nan  # 10 missing frames (5..14)
    cleaned_eq, interp_eq, speed_eq = clean_ball_trajectory(frames, xy_exact, fps=fps, max_gap_frames=10)
    assert np.all(interp_eq[5:15])
    assert np.allclose(cleaned_eq, base, atol=1e-6)
    assert np.allclose(speed_eq[1:], 10.0, atol=1e-6)

    # max_gap_frames + 1 = 11 interior gap is NOT interpolated
    xy_over = base.copy()
    xy_over[5:16] = np.nan  # 11 missing frames (5..15)
    cleaned_ov, interp_ov, speed_ov = clean_ball_trajectory(frames, xy_over, fps=fps, max_gap_frames=10)
    assert np.all(np.isnan(cleaned_ov[5:16]))
    assert not np.any(interp_ov[5:16])
    assert np.all(np.isnan(speed_ov[5:17]))

    # Leading NaNs, trailing NaNs, and trailing outlier are never extrapolated
    xy_edges = base[:12].copy()
    xy_edges[0:2] = np.nan
    xy_edges[9] = [100.0, 65.0]  # outlier followed only by trailing NaNs
    xy_edges[10:12] = np.nan
    cleaned_e, interp_e, speed_e = clean_ball_trajectory(frames[:12], xy_edges, fps=fps)
    assert np.all(np.isnan(cleaned_e[0:2]))
    assert np.all(np.isnan(cleaned_e[9:12]))
    assert not np.any(interp_e)
    assert np.all(np.isnan(speed_e[0:3]))
    assert np.all(np.isnan(speed_e[9:12]))
    assert np.allclose(speed_e[3:9], 10.0, atol=1e-6)

    # max_gap_frames=0 rejects spike without interpolating
    xy_zero_gap = base[:8].copy()
    xy_zero_gap[4] = [95.0, 5.0]
    cleaned_z, interp_z, speed_z = clean_ball_trajectory(
        frames[:8], xy_zero_gap, fps=fps, max_gap_frames=0
    )
    assert np.all(np.isnan(cleaned_z[4]))
    assert not np.any(interp_z)
    assert np.isnan(speed_z[4]) and np.isnan(speed_z[5])


def test_ball_cleaner_non_contiguous_frames_and_post_outage_reanchor():
    fps = 25.0

    # Non-contiguous frames: frame gap 1..6 has 4 missing frames (<= 10) -> linear in frame time
    frames_short = np.array([0, 1, 3, 6, 7], dtype=int)
    xy_short = np.array(
        [
            [20.0, 34.0],
            [20.4, 34.0],
            [np.nan, np.nan],
            [22.4, 34.0],
            [22.8, 34.0],
        ],
        dtype=float,
    )
    cleaned_s, interp_s, speed_s = clean_ball_trajectory(frames_short, xy_short, fps=fps, max_gap_frames=10)
    assert bool(interp_s[2]) is True
    assert np.allclose(cleaned_s[2], [21.2, 34.0], atol=1e-6)
    assert np.isnan(speed_s[0])
    assert np.allclose(speed_s[1:], 10.0, atol=1e-6)

    # Non-contiguous frames with huge frame-index gap (1..20 -> 18 missing frames > 10) must NOT bridge
    frames_long = np.array([0, 1, 10, 20, 21], dtype=int)
    xy_long = np.array(
        [
            [20.0, 34.0],
            [20.4, 34.0],
            [np.nan, np.nan],
            [70.0, 50.0],
            [70.4, 50.0],
        ],
        dtype=float,
    )
    cleaned_l, interp_l, speed_l = clean_ball_trajectory(frames_long, xy_long, fps=fps, max_gap_frames=10)
    assert np.all(np.isnan(cleaned_l[2]))
    assert not np.any(interp_l)
    assert np.isnan(speed_l[2]) and np.isnan(speed_l[3])
    assert np.allclose(speed_l[4], 10.0, atol=1e-6)

    # Dense frames with long outage (>10 frames) where ball reappears far away + outlier on first post-outage frame
    frames_re = np.arange(26)
    xy_re = np.full((26, 2), np.nan, dtype=float)
    xy_re[0:5] = np.column_stack([20.0 + np.arange(5) * 0.4, np.full(5, 34.0)])
    xy_re[20] = [5.0, 5.0]  # post-outage initial outlier
    xy_re[21:26] = np.column_stack([80.0 + np.arange(5) * 0.4, np.full(5, 50.0)])
    cleaned_re, interp_re, speed_re = clean_ball_trajectory(frames_re, xy_re, fps=fps, max_gap_frames=10)
    assert np.allclose(cleaned_re[0:5], xy_re[0:5], atol=1e-6)
    assert np.all(np.isnan(cleaned_re[5:21]))
    assert np.allclose(cleaned_re[21:26], xy_re[21:26], atol=1e-6)
    assert not np.any(interp_re)
    assert np.all(np.isnan(speed_re[5:22]))
    assert np.allclose(speed_re[22:26], 10.0, atol=1e-6)


def test_ball_cleaner_handles_empty_single_all_nan_partial_nan_and_validates_inputs():
    # Empty input
    c_empty, m_empty, s_empty = clean_ball_trajectory(np.empty((0,), dtype=int), np.empty((0, 2)), fps=25.0)
    assert c_empty.shape == (0, 2) and c_empty.dtype == np.float64
    assert m_empty.shape == (0,) and m_empty.dtype == bool
    assert s_empty.shape == (0,) and s_empty.dtype == np.float64

    # Single valid frame
    c_one, m_one, s_one = clean_ball_trajectory(np.array([7]), np.array([[52.5, 34.0]]), fps=25.0)
    assert np.allclose(c_one, [[52.5, 34.0]])
    assert list(m_one) == [False]
    assert np.all(np.isnan(s_one))

    # All-NaN input
    c_nan, m_nan, s_nan = clean_ball_trajectory(np.arange(5), np.full((5, 2), np.nan), fps=25.0)
    assert np.all(np.isnan(c_nan))
    assert not np.any(m_nan)
    assert np.all(np.isnan(s_nan))

    # Partial NaN row treated as missing and interpolated cleanly
    frames = np.arange(5)
    xy_part = np.column_stack([20.0 + frames * 0.4, np.full(5, 34.0)])
    xy_part[2] = [20.8, np.nan]
    c_part, m_part, s_part = clean_ball_trajectory(frames, xy_part, fps=25.0)
    assert bool(m_part[2]) is True
    assert np.allclose(c_part[2], [20.8, 34.0], atol=1e-6)
    assert np.allclose(s_part[1:], 10.0, atol=1e-6)

    # Exact max_speed_mps (40.0 m/s = 1.6 m/frame at 25 fps) must not be falsely rejected by float rounding
    xy_exact_speed = np.column_stack([20.0 + frames * 1.6, np.full(5, 34.0)])
    c_exact, m_exact, s_exact = clean_ball_trajectory(
        frames, xy_exact_speed, fps=25.0, max_speed_mps=40.0
    )
    assert np.allclose(c_exact, xy_exact_speed, atol=1e-9)
    assert not np.any(m_exact)
    assert np.allclose(s_exact[1:], 40.0, atol=1e-6)

    # Validation errors
    with pytest.raises(ValueError):
        clean_ball_trajectory(np.arange(3), np.zeros((3, 2)), fps=0.0)
    with pytest.raises(ValueError):
        clean_ball_trajectory(np.arange(3), np.zeros((3, 2)), fps=-25.0)
    with pytest.raises(ValueError):
        clean_ball_trajectory(np.arange(3), np.zeros((3, 2)), fps=float("nan"))
    with pytest.raises(ValueError):
        clean_ball_trajectory(np.arange(3), np.zeros((3, 2)), fps=25.0, max_speed_mps=0.0)
    with pytest.raises(ValueError):
        clean_ball_trajectory(np.arange(3), np.zeros((3, 2)), fps=25.0, max_gap_frames=-1)
    with pytest.raises(ValueError):
        clean_ball_trajectory(np.arange(3), np.zeros((4, 2)), fps=25.0)
    with pytest.raises(ValueError):
        clean_ball_trajectory(np.arange(3), np.zeros((3, 3)), fps=25.0)
    with pytest.raises(ValueError):
        clean_ball_trajectory(np.array([0, 2, 2]), np.zeros((3, 2)), fps=25.0)


def test_save_and_load_tracks_parquet_roundtrip(tmp_path):
    df = pd.DataFrame(
        [
            {
                "frame_idx": 0,
                "time_s": 0.0,
                "entity_type": "ball",
                "track_id": -1,
                "raw_team_id": -1,
                "x_raw": 52.5,
                "y_raw": 34.0,
                "px_x": 640.0,
                "px_y": 360.0,
                "conf": 0.85,
                "homography_valid": True,
                "is_interpolated": False,
            },
            {
                "frame_idx": 1,
                "time_s": 0.04,
                "entity_type": "ball",
                "track_id": -1,
                "raw_team_id": -1,
                "x_raw": np.nan,
                "y_raw": np.nan,
                "px_x": np.nan,
                "px_y": np.nan,
                "conf": np.nan,
                "homography_valid": False,
                "is_interpolated": False,
            },
        ]
    )
    # Write to a nested path that does not exist yet
    out = save_tracks(df, tmp_path / "nested" / "tracks" / "sample_tracks.parquet")
    assert out.exists()

    loaded = load_tracks(out)
    assert list(loaded.columns) == TRACK_COLUMNS
    assert len(loaded) == 2
    assert loaded.loc[0, "x_raw"] == 52.5
    assert loaded.loc[0, "entity_type"] == "ball"
    assert bool(loaded.loc[0, "homography_valid"]) is True
    assert np.isnan(loaded.loc[1, "x_raw"])
    assert pd.api.types.is_integer_dtype(loaded["frame_idx"])
    assert pd.api.types.is_float_dtype(loaded["x_raw"])
    assert pd.api.types.is_bool_dtype(loaded["homography_valid"])
    assert pd.api.types.is_string_dtype(loaded["entity_type"])


def test_save_and_load_tracks_empty_and_schema_validation(tmp_path):
    # Empty DataFrame roundtrips cleanly with exact columns and dtypes
    empty_df = pd.DataFrame(columns=list(reversed(TRACK_COLUMNS)))
    empty_path = save_tracks(empty_df, tmp_path / "empty" / "tracks.parquet")
    loaded_empty = load_tracks(empty_path)
    assert list(loaded_empty.columns) == TRACK_COLUMNS
    assert len(loaded_empty) == 0
    assert pd.api.types.is_integer_dtype(loaded_empty["frame_idx"])
    assert pd.api.types.is_integer_dtype(loaded_empty["track_id"])
    assert pd.api.types.is_integer_dtype(loaded_empty["raw_team_id"])
    assert pd.api.types.is_float_dtype(loaded_empty["time_s"])
    assert pd.api.types.is_float_dtype(loaded_empty["x_raw"])
    assert pd.api.types.is_bool_dtype(loaded_empty["homography_valid"])
    assert pd.api.types.is_bool_dtype(loaded_empty["is_interpolated"])
    assert pd.api.types.is_string_dtype(loaded_empty["entity_type"])

    # Missing columns on save raise ValueError
    missing_df = pd.DataFrame([{"frame_idx": 0, "time_s": 0.0}])
    with pytest.raises(ValueError, match="Missing required track columns"):
        save_tracks(missing_df, tmp_path / "bad.parquet")

    # Missing columns in a Parquet file on load raise ValueError
    bad_pq = tmp_path / "corrupt.parquet"
    pq.write_table(pa.Table.from_pydict({"frame_idx": [0], "time_s": [0.0]}), bad_pq)
    with pytest.raises(ValueError, match="Missing required track columns"):
        load_tracks(bad_pq)

    # Extra columns are excluded so saved Parquet strictly enforces TRACK_COLUMNS
    extra_df = pd.DataFrame(
        [
            {
                "frame_idx": 0,
                "time_s": 0.0,
                "entity_type": "player",
                "track_id": 7,
                "raw_team_id": 0,
                "x_raw": 40.0,
                "y_raw": 25.0,
                "px_x": 500.0,
                "px_y": 300.0,
                "conf": 0.92,
                "homography_valid": True,
                "is_interpolated": False,
                "unexpected_extra": "drop_me",
            }
        ],
        index=[42],
    )
    extra_path = save_tracks(extra_df, tmp_path / "trimmed.parquet")
    assert pq.read_schema(extra_path).names == TRACK_COLUMNS
    loaded_extra = load_tracks(extra_path)
    assert list(loaded_extra.columns) == TRACK_COLUMNS
    assert list(loaded_extra.index) == [0]

    # Null values in non-nullable columns raise ValueError
    null_bool_df = extra_df.drop(columns=["unexpected_extra"]).copy()
    null_bool_df["homography_valid"] = [None]
    with pytest.raises(ValueError, match="cannot contain NaN/null"):
        save_tracks(null_bool_df, tmp_path / "null_bool.parquet")

    # Nonexistent file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_tracks(tmp_path / "does_not_exist.parquet")

    # Top-level exports match trajectory module symbols
    assert TOP_LEVEL_TRACK_COLUMNS == TRACK_COLUMNS
    assert top_level_clean_ball_trajectory is clean_ball_trajectory
    assert top_level_save_tracks is save_tracks
    assert top_level_load_tracks is load_tracks


def test_ball_cleaner_rejects_consecutive_false_positives_across_all_positions():
    fps = 25.0
    frames = np.arange(15)
    base = np.column_stack([20.0 + frames * 0.4, np.full(15, 34.0)])

    # 1. Two consecutive stationary false positives at clip start (frames 0..1)
    xy_start = base.copy()
    xy_start[0:2] = [95.0, 5.0]
    c_start, m_start, s_start = clean_ball_trajectory(frames, xy_start, fps=fps)
    assert np.all(np.isnan(c_start[0:2]))
    assert not np.any(m_start)
    assert np.allclose(c_start[2:], base[2:], atol=1e-6)
    assert np.all(np.isnan(s_start[0:3]))
    assert np.allclose(s_start[3:], 10.0, atol=1e-6)

    # 2. Two consecutive false positives at frames 1..2 after valid frame 0
    xy_after0 = base.copy()
    xy_after0[1:3] = [95.0, 5.0]
    c_a0, m_a0, s_a0 = clean_ball_trajectory(frames, xy_after0, fps=fps)
    assert np.allclose(c_a0, base, atol=1e-6)
    assert bool(m_a0[0]) is False
    assert np.all(m_a0[1:3])
    assert not np.any(m_a0[3:])
    assert np.isnan(s_a0[0])
    assert np.allclose(s_a0[1:], 10.0, atol=1e-6)

    # 3. Two consecutive false positives right after a >10-frame outage
    frames_out = np.arange(30)
    xy_out = np.full((30, 2), np.nan, dtype=float)
    xy_out[0:5] = np.column_stack([20.0 + np.arange(5) * 0.4, np.full(5, 34.0)])
    xy_out[20:22] = [5.0, 5.0]  # 2 stationary false positives after 15-frame outage
    xy_out[22:30] = np.column_stack([80.0 + np.arange(8) * 0.4, np.full(8, 50.0)])
    c_out, m_out, s_out = clean_ball_trajectory(frames_out, xy_out, fps=fps, max_gap_frames=10)
    assert np.allclose(c_out[0:5], xy_out[0:5], atol=1e-6)
    assert np.all(np.isnan(c_out[5:22]))
    assert np.allclose(c_out[22:30], xy_out[22:30], atol=1e-6)
    assert not np.any(m_out)
    assert np.all(np.isnan(s_out[5:23]))
    assert np.allclose(s_out[23:30], 10.0, atol=1e-6)

    # 4. Two consecutive false positives in the middle of an established trajectory
    xy_mid = base.copy()
    xy_mid[5:7] = [95.0, 5.0]
    c_mid, m_mid, s_mid = clean_ball_trajectory(frames, xy_mid, fps=fps)
    assert np.allclose(c_mid, base, atol=1e-6)
    assert np.all(m_mid[5:7])
    assert not np.any(m_mid[[0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13, 14]])
    assert np.allclose(s_mid[1:], 10.0, atol=1e-6)


def test_ball_cleaner_preserves_valid_fast_kick_across_brief_occlusion():
    fps = 25.0
    frames = np.arange(15)
    # Fast 38 m/s kick (1.52 m/frame) with a 5-frame occlusion (<= 10)
    base = np.column_stack([15.0 + frames * 1.52, np.full(15, 34.0)])
    xy = base.copy()
    xy[5:10] = np.nan

    cleaned, interp_mask, speed = clean_ball_trajectory(
        frames, xy, fps=fps, max_speed_mps=40.0, max_gap_frames=10
    )

    assert np.allclose(cleaned, base, atol=1e-6)
    assert np.all(interp_mask[5:10])
    assert not np.any(interp_mask[:5]) and not np.any(interp_mask[10:])
    assert np.isnan(speed[0])
    assert np.allclose(speed[1:], 38.0, atol=1e-6)


def test_ball_cleaner_rejects_trailing_double_outliers_with_zero_max_gap():
    fps = 25.0
    frames = np.arange(8)
    base = np.column_stack([20.0 + frames * 0.4, np.full(8, 34.0)])

    # Distinct trailing double outliers with max_gap_frames=0
    xy_distinct = base.copy()
    xy_distinct[6] = [95.0, 5.0]
    xy_distinct[7] = [5.0, 60.0]
    c_d, m_d, s_d = clean_ball_trajectory(frames, xy_distinct, fps=fps, max_gap_frames=0)
    assert np.allclose(c_d[:6], base[:6], atol=1e-6)
    assert np.all(np.isnan(c_d[6:]))
    assert not np.any(m_d)
    assert np.all(np.isnan(s_d[6:]))

    # Stationary trailing double outliers with max_gap_frames=0
    xy_stat = base.copy()
    xy_stat[6] = [95.0, 5.0]
    xy_stat[7] = [95.0, 5.0]
    c_s, m_s, s_s = clean_ball_trajectory(frames, xy_stat, fps=fps, max_gap_frames=0)
    assert np.allclose(c_s[:6], base[:6], atol=1e-6)
    assert np.all(np.isnan(c_s[6:]))
    assert not np.any(m_s)
    assert np.all(np.isnan(s_s[6:]))

    # Valid final frame consistent with last accepted frame after single spike (max_gap_frames=0)
    xy_recover = base.copy()
    xy_recover[6] = [95.0, 5.0]
    c_r, m_r, s_r = clean_ball_trajectory(frames, xy_recover, fps=fps, max_gap_frames=0)
    assert np.allclose(c_r[:6], base[:6], atol=1e-6)
    assert np.all(np.isnan(c_r[6]))
    assert np.allclose(c_r[7], base[7], atol=1e-6)
    assert not np.any(m_r)
    assert np.isnan(s_r[6]) and np.isnan(s_r[7])


def test_ball_cleaner_validates_integer_non_boolean_monotonic_finite_frames():
    xy5 = np.column_stack([20.0 + np.arange(5) * 0.4, np.full(5, 34.0)])

    # Accidental time_s floats must be rejected
    with pytest.raises(ValueError, match="integer frame indices"):
        clean_ball_trajectory(np.arange(5) / 25.0, xy5, fps=25.0)

    # Boolean frames must be rejected
    with pytest.raises(ValueError, match="integer frame indices"):
        clean_ball_trajectory(np.array([False, True]), xy5[:2], fps=25.0)

    # Non-monotonic / decreasing frames must be rejected
    with pytest.raises(ValueError, match="strictly increasing"):
        clean_ball_trajectory(np.array([0, 2, 1, 3, 4]), xy5, fps=25.0)

    # Non-finite frames must be rejected
    with pytest.raises(ValueError, match="finite"):
        clean_ball_trajectory(np.array([0.0, np.nan, 2.0, 3.0, 4.0]), xy5, fps=25.0)
    with pytest.raises(ValueError, match="finite"):
        clean_ball_trajectory(np.array([0.0, 1.0, 2.0, 3.0, np.inf]), xy5, fps=25.0)


def test_tracks_strict_coercion_null_parquet_double_roundtrip_and_large_string(tmp_path):
    valid_row = {
        "frame_idx": 0,
        "time_s": 0.0,
        "entity_type": "ball",
        "track_id": -1,
        "raw_team_id": -1,
        "x_raw": 52.5,
        "y_raw": 34.0,
        "px_x": 640.0,
        "px_y": 360.0,
        "conf": 0.85,
        "homography_valid": True,
        "is_interpolated": False,
    }
    base_df = pd.DataFrame([valid_row])

    # Duplicate column names rejected
    dup_df = pd.concat([base_df, base_df[["frame_idx"]]], axis=1)
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        save_tracks(dup_df, tmp_path / "dup.parquet")

    # Fractional float in integer column rejected
    frac_df = base_df.copy()
    frac_df["frame_idx"] = [1.5]
    with pytest.raises(ValueError, match="integer"):
        save_tracks(frac_df, tmp_path / "frac.parquet")

    frac_tid_df = base_df.copy()
    frac_tid_df["track_id"] = [2.25]
    with pytest.raises(ValueError, match="integer"):
        save_tracks(frac_tid_df, tmp_path / "frac_tid.parquet")

    # String and numeric non-boolean values in boolean columns rejected
    str_bool_df = base_df.copy()
    str_bool_df["homography_valid"] = ["False"]
    with pytest.raises(ValueError, match="boolean"):
        save_tracks(str_bool_df, tmp_path / "str_bool.parquet")

    int_bool_df = base_df.copy()
    int_bool_df["is_interpolated"] = [1]
    with pytest.raises(ValueError, match="boolean"):
        save_tracks(int_bool_df, tmp_path / "int_bool.parquet")

    # load_tracks rejects Parquet file containing null in a non-nullable column
    null_pq_path = tmp_path / "null_non_nullable.parquet"
    null_table = pa.table(
        {
            "frame_idx": pa.array([0, None], type=pa.int64()),
            "time_s": pa.array([0.0, 0.04], type=pa.float64()),
            "entity_type": pa.array(["ball", "ball"], type=pa.string()),
            "track_id": pa.array([-1, -1], type=pa.int64()),
            "raw_team_id": pa.array([-1, -1], type=pa.int64()),
            "x_raw": pa.array([52.5, 53.0], type=pa.float64()),
            "y_raw": pa.array([34.0, 34.0], type=pa.float64()),
            "px_x": pa.array([640.0, 645.0], type=pa.float64()),
            "px_y": pa.array([360.0, 360.0], type=pa.float64()),
            "conf": pa.array([0.85, 0.85], type=pa.float64()),
            "homography_valid": pa.array([True, True], type=pa.bool_()),
            "is_interpolated": pa.array([False, False], type=pa.bool_()),
        }
    )
    pq.write_table(null_table, null_pq_path)
    with pytest.raises(ValueError, match="cannot contain NaN/null"):
        load_tracks(null_pq_path)

    # Double roundtrip (save -> load -> save -> load) preserves values, columns, and dtypes
    p1 = save_tracks(base_df, tmp_path / "rt1.parquet")
    df1 = load_tracks(p1)
    p2 = save_tracks(df1, tmp_path / "rt2.parquet")
    df2 = load_tracks(p2)
    assert list(df2.columns) == TRACK_COLUMNS
    pd.testing.assert_frame_equal(df1, df2)

    # load_tracks cleanly reads a Parquet file storing entity_type as large_string
    large_str_path = tmp_path / "large_str.parquet"
    large_table = pa.table(
        {
            "frame_idx": pa.array([0], type=pa.int64()),
            "time_s": pa.array([0.0], type=pa.float64()),
            "entity_type": pa.array(["player"], type=pa.large_string()),
            "track_id": pa.array([7], type=pa.int64()),
            "raw_team_id": pa.array([1], type=pa.int64()),
            "x_raw": pa.array([45.0], type=pa.float64()),
            "y_raw": pa.array([20.0], type=pa.float64()),
            "px_x": pa.array([500.0], type=pa.float64()),
            "px_y": pa.array([280.0], type=pa.float64()),
            "conf": pa.array([0.9], type=pa.float64()),
            "homography_valid": pa.array([True], type=pa.bool_()),
            "is_interpolated": pa.array([False], type=pa.bool_()),
        }
    )
    pq.write_table(large_table, large_str_path)
    loaded_large = load_tracks(large_str_path)
    assert list(loaded_large.columns) == TRACK_COLUMNS
    assert loaded_large.loc[0, "entity_type"] == "player"
    assert pd.api.types.is_string_dtype(loaded_large["entity_type"])
