from pathlib import Path
import numpy as np

from football_tracker.config import (
    PitchGeometry,
    PipelineConfig,
    STARTER_CLIPS,
    STARTER_WEIGHTS,
)
from football_tracker.homography import (
    HomographyResult,
    HomographySmoother,
    estimate_homography,
    project_points,
)


def test_pitch_geometry_has_32_fifa_vertices_in_roboflow_order():
    pitch = PitchGeometry()
    verts = pitch.vertices()
    assert verts.shape == (32, 2)
    assert np.allclose(verts[0], [0.0, 0.0])  # #1 top-left corner
    assert np.allclose(verts[8], [11.0, 34.0])  # #9 left penalty spot
    assert np.allclose(verts[13], [52.5, 0.0])  # #14 halfway top
    assert np.allclose(verts[21], [94.0, 34.0])  # #22 right penalty spot
    assert np.allclose(verts[29], [105.0, 68.0])  # #30 bottom-right corner
    assert np.allclose(verts[30], [52.5 - 9.15, 34.0])  # #31 center circle left
    assert np.allclose(verts[31], [52.5 + 9.15, 34.0])  # #32 center circle right


def test_pitch_geometry_all_boxes_and_edges_valid():
    pitch = PitchGeometry()
    verts = pitch.vertices()
    # Left & right penalty/goal box vertices in exact Roboflow order
    assert np.allclose(verts[1], [0.0, (68.0 - 40.32) / 2.0])
    assert np.allclose(verts[2], [0.0, (68.0 - 18.32) / 2.0])
    assert np.allclose(verts[3], [0.0, (68.0 + 18.32) / 2.0])
    assert np.allclose(verts[4], [0.0, (68.0 + 40.32) / 2.0])
    assert np.allclose(verts[5], [0.0, 68.0])
    assert np.allclose(verts[6], [5.5, (68.0 - 18.32) / 2.0])
    assert np.allclose(verts[7], [5.5, (68.0 + 18.32) / 2.0])
    assert np.allclose(verts[9], [16.5, (68.0 - 40.32) / 2.0])
    assert np.allclose(verts[10], [16.5, (68.0 - 18.32) / 2.0])
    assert np.allclose(verts[11], [16.5, (68.0 + 18.32) / 2.0])
    assert np.allclose(verts[12], [16.5, (68.0 + 40.32) / 2.0])
    assert np.allclose(verts[14], [52.5, 34.0 - 9.15])
    assert np.allclose(verts[15], [52.5, 34.0 + 9.15])
    assert np.allclose(verts[16], [52.5, 68.0])
    assert np.allclose(verts[17], [105.0 - 16.5, (68.0 - 40.32) / 2.0])
    assert np.allclose(verts[18], [105.0 - 16.5, (68.0 - 18.32) / 2.0])
    assert np.allclose(verts[19], [105.0 - 16.5, (68.0 + 18.32) / 2.0])
    assert np.allclose(verts[20], [105.0 - 16.5, (68.0 + 40.32) / 2.0])
    assert np.allclose(verts[22], [105.0 - 5.5, (68.0 - 18.32) / 2.0])
    assert np.allclose(verts[23], [105.0 - 5.5, (68.0 + 18.32) / 2.0])
    assert np.allclose(verts[24], [105.0, 0.0])
    assert np.allclose(verts[25], [105.0, (68.0 - 40.32) / 2.0])
    assert np.allclose(verts[26], [105.0, (68.0 - 18.32) / 2.0])
    assert np.allclose(verts[27], [105.0, (68.0 + 18.32) / 2.0])
    assert np.allclose(verts[28], [105.0, (68.0 + 40.32) / 2.0])

    edges = pitch.edges()
    assert len(edges) > 20
    for u, v in edges:
        assert 0 <= u < 32 and 0 <= v < 32 and u != v


def test_starter_assets_include_three_weights_and_starter_clips():
    assert set(STARTER_WEIGHTS) == {
        "football-ball-detection.pt",
        "football-player-detection.pt",
        "football-pitch-detection.pt",
    }
    assert STARTER_WEIGHTS["football-ball-detection.pt"] == "1isw4wx-MK9h9LMr36VvIWlJD6ppUvw7V"
    assert STARTER_WEIGHTS["football-player-detection.pt"] == "17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q"
    assert STARTER_WEIGHTS["football-pitch-detection.pt"] == "1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf"
    assert len(STARTER_CLIPS) == 5
    assert STARTER_CLIPS["0bfacc_0.mp4"] == "12TqauVZ9tLAv8kWxTTBFWtgt2hNQ4_ZF"

    cfg = PipelineConfig(drive_root="/tmp/ft")
    assert cfg.ball_class_id == 0
    assert cfg.goalkeeper_class_id == 1
    assert cfg.player_class_id == 2
    assert cfg.referee_class_id == 3
    assert cfg.homography_max_jump_m == 15.0
    assert cfg.weights_dir == Path("/tmp/ft/weights")
    assert cfg.input_clips_dir == Path("/tmp/ft/input_clips")
    assert cfg.outputs_dir == Path("/tmp/ft/outputs")
    assert cfg.tracks_dir == Path("/tmp/ft/outputs/tracks")
    assert cfg.events_dir == Path("/tmp/ft/outputs/events")
    assert cfg.videos_dir == Path("/tmp/ft/outputs/videos")
    assert cfg.reports_dir == Path("/tmp/ft/outputs/reports")
    assert cfg.metadata_path == Path("/tmp/ft/outputs/clip_metadata.csv")


def test_homography_recovers_known_perspective_and_projects_points():
    pitch = PitchGeometry()
    verts = pitch.vertices()
    H_true = np.array([[10.0, 0.5, 100.0], [0.0, 8.0, 80.0], [0.0, 0.001, 1.0]])
    hom = np.hstack([verts, np.ones((32, 1))]) @ H_true.T
    px = hom[:, :2] / hom[:, 2:3]

    res = estimate_homography(px, pitch)
    assert res.valid is True
    assert res.num_keypoints == 32
    assert res.reproj_error_m < 0.1
    assert res.matrix is not None

    projected, in_bounds = project_points(px[:5], res.matrix, pitch)
    assert np.all(in_bounds)
    assert np.allclose(projected, verts[:5], atol=0.1)


def test_homography_rejects_collinear_and_inverted_keypoints():
    pitch = PitchGeometry()
    # 6 keypoints all on x=0 left goal line (collinear)
    px_collinear = np.zeros((32, 2))
    for idx in range(6):
        px_collinear[idx] = [100.0, 50.0 + idx * 80.0]
    res_col = estimate_homography(px_collinear, pitch)
    assert res_col.valid is False
    assert res_col.matrix is None

    # Inverted orientation (mirror x in image)
    verts = pitch.vertices()
    px_inv = np.column_stack([1200.0 - verts[:, 0] * 10.0, 50.0 + verts[:, 1] * 8.0])
    res_inv = estimate_homography(px_inv, pitch)
    assert res_inv.valid is False
    assert res_inv.matrix is None

    # Bowtie / twisted 4-corner correspondence whose horizon cuts across the pitch
    px_bowtie = np.zeros((32, 2))
    px_bowtie[0] = [100.0, 100.0]   # (0, 0)
    px_bowtie[5] = [100.0, 500.0]   # (0, 68)
    px_bowtie[24] = [900.0, 500.0]  # (105, 0) swapped with bottom-right
    px_bowtie[29] = [900.0, 100.0]  # (105, 68)
    res_bowtie = estimate_homography(px_bowtie, pitch)
    assert res_bowtie.valid is False
    assert res_bowtie.matrix is None


def test_homography_recovers_from_minimum_four_partial_pitch_keypoints():
    pitch = PitchGeometry()
    verts = pitch.vertices()
    H_true = np.array([[10.0, 0.5, 100.0], [0.0, 8.0, 80.0], [0.0, 0.001, 1.0]])
    hom = np.hstack([verts, np.ones((32, 1))]) @ H_true.T
    px_all = hom[:, :2] / hom[:, 2:3]

    px_partial = np.zeros((32, 2))
    visible = [0, 4, 9, 12]
    px_partial[visible] = px_all[visible]
    conf = np.zeros(32)
    conf[visible] = 0.95

    res = estimate_homography(px_partial, pitch, kpt_conf=conf, min_keypoints=4, min_conf=0.5)
    assert res.valid is True
    assert res.num_keypoints == 4
    assert res.matrix is not None
    projected, in_bounds = project_points(px_all[[8, 13]], res.matrix, pitch)
    assert np.all(in_bounds)
    assert np.allclose(projected, verts[[8, 13]], atol=0.1)


def test_homography_filters_low_confidence_and_rejects_bad_fits():
    pitch = PitchGeometry()
    verts = pitch.vertices()
    px = np.column_stack([100.0 + verts[:, 0] * 10.0, 50.0 + verts[:, 1] * 8.0])

    # Only 3 high-confidence keypoints -> rejected
    conf_low = np.full(32, 0.1)
    conf_low[[0, 5, 24]] = 0.9
    res_few = estimate_homography(px, pitch, kpt_conf=conf_low, min_keypoints=4, min_conf=0.5)
    assert res_few.valid is False
    assert res_few.num_keypoints == 3

    # Severely corrupted keypoint coordinates -> exceeds max_reproj_error_m
    rng = np.random.default_rng(7)
    px_noisy = px + rng.normal(0.0, 120.0, size=px.shape)
    res_bad = estimate_homography(px_noisy, pitch, max_reproj_error_m=2.0)
    assert res_bad.valid is False
    assert res_bad.matrix is None


def test_project_points_handles_bounds_empty_and_horizon_singularity():
    pitch = PitchGeometry()
    verts = pitch.vertices()
    px = np.column_stack([100.0 + verts[:, 0] * 10.0, 50.0 + verts[:, 1] * 8.0])
    res = estimate_homography(px, pitch)
    assert res.valid and res.matrix is not None

    empty_m, empty_mask = project_points(np.empty((0, 2)), res.matrix, pitch)
    assert empty_m.shape == (0, 2)
    assert empty_mask.shape == (0,)

    # Point far off pitch -> in_bounds False
    far_px = np.array([[5000.0, 5000.0], [100.0 + 52.5 * 10.0, 50.0 + 34.0 * 8.0]])
    pts_m, mask = project_points(far_px, res.matrix, pitch, margin_m=5.0)
    assert bool(mask[0]) is False
    assert bool(mask[1]) is True
    assert np.allclose(pts_m[1], [52.5, 34.0], atol=0.1)

    # Horizon singularity (w == 0) produces NaN and in_bounds False without error
    H_singular_w = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, -10.0]])
    sing_m, sing_mask = project_points(np.array([[10.0, 20.0]]), H_singular_w, pitch)
    assert bool(sing_mask[0]) is False
    assert np.all(np.isnan(sing_m[0]))


def test_homography_smoother_holds_short_outage_and_expires_long_outage():
    pitch = PitchGeometry()
    verts = pitch.vertices()
    px = np.column_stack([100.0 + verts[:, 0] * 10.0, 50.0 + verts[:, 1] * 8.0])
    valid_res = estimate_homography(px, pitch)
    bad_res = estimate_homography(np.zeros((32, 2)), pitch)

    smoother = HomographySmoother(alpha=0.5, max_hold_frames=2)
    assert smoother.update(valid_res).valid is True
    assert smoother.update(bad_res).valid is True  # held frame 1
    assert smoother.update(bad_res).valid is True  # held frame 2
    expired = smoother.update(bad_res)
    assert expired.valid is False  # expired on frame 3
    assert expired.matrix is None

    # After expiry, a shifted valid frame resets cleanly rather than blending stale state
    px_shifted = np.column_stack([200.0 + verts[:, 0] * 10.0, 50.0 + verts[:, 1] * 8.0])
    shifted_res = estimate_homography(px_shifted, pitch)
    recovered = smoother.update(shifted_res)
    assert recovered.valid is True
    assert recovered.matrix is not None
    assert np.allclose(recovered.matrix, shifted_res.matrix, atol=1e-6)


def test_homography_smoother_blends_consecutive_valid_frames():
    pitch = PitchGeometry()
    verts = pitch.vertices()
    px1 = np.column_stack([100.0 + verts[:, 0] * 10.0, 50.0 + verts[:, 1] * 8.0])
    px2 = np.column_stack([120.0 + verts[:, 0] * 10.0, 50.0 + verts[:, 1] * 8.0])
    r1 = estimate_homography(px1, pitch)
    r2 = estimate_homography(px2, pitch)
    assert r1.matrix is not None and r2.matrix is not None

    smoother = HomographySmoother(alpha=0.5, max_hold_frames=3)
    out1 = smoother.update(r1)
    out2 = smoother.update(r2)
    assert out1.matrix is not None and out2.matrix is not None
    expected = 0.5 * r1.matrix + 0.5 * r2.matrix
    expected = expected / np.linalg.norm(expected)
    assert np.allclose(out2.matrix, expected, atol=1e-6)


def _broadcast_tilt_homography(v_horizon: float) -> np.ndarray:
    """Return pixel-to-pitch homography with horizontal vanishing line at v = v_horizon."""
    c = 0.002
    return np.array(
        [
            [0.15, 52.5 * c, -0.15 * 640.0 - 52.5 * c * v_horizon],
            [0.0, 90.0 * c, -30.0 - 90.0 * c * v_horizon],
            [0.0, c, -c * v_horizon],
        ],
        dtype=np.float64,
    )


def test_homography_handles_smooth_tilt_crossing_zero_horizon_and_sign_flipped_input():
    pitch = PitchGeometry()
    verts = pitch.vertices()
    smoother = HomographySmoother(alpha=0.5, max_hold_frames=2)

    # Smooth tilt sweeps vanishing line across v_horizon = 0 (-3 -> 0 -> +1), where H[2, 2] hits 0
    for v_h in (-3.0, 0.0, 1.0):
        H_px2m = _broadcast_tilt_homography(v_h)
        H_m2px = np.linalg.inv(H_px2m)
        hom = np.hstack([verts, np.ones((32, 1))]) @ H_m2px.T
        px = hom[:, :2] / hom[:, 2:3]

        res = estimate_homography(px, pitch)
        assert res.valid is True, f"Failed at v_horizon={v_h}: {res.reason}"
        assert res.matrix is not None
        assert np.isclose(np.linalg.norm(res.matrix), 1.0, atol=1e-6)

        smoothed = smoother.update(res)
        assert smoothed.valid is True
        assert smoothed.matrix is not None
        assert np.isclose(np.linalg.norm(smoothed.matrix), 1.0, atol=1e-6)
        proj, in_bounds = project_points(px[[0, 13, 29]], smoothed.matrix, pitch)
        assert np.all(in_bounds)
        assert np.allclose(proj, verts[[0, 13, 29]], atol=1.0)

    # Equivalent sign-flipped -H input produces identical projections in HomographySmoother
    H_a = _broadcast_tilt_homography(-2.0)
    H_b = _broadcast_tilt_homography(-1.0)
    H_a_px = np.linalg.inv(H_a)
    px_probe = (np.hstack([verts[:4], np.ones((4, 1))]) @ H_a_px.T)
    px_probe = px_probe[:, :2] / px_probe[:, 2:3]

    s_pos = HomographySmoother(alpha=0.4, max_hold_frames=2)
    s_neg = HomographySmoother(alpha=0.4, max_hold_frames=2)
    r_a = HomographyResult(H_a, True, 32, 0.0, "ok")
    r_b = HomographyResult(H_b, True, 32, 0.0, "ok")
    r_b_neg = HomographyResult(-H_b, True, 32, 0.0, "ok")

    s_pos.update(r_a)
    out_pos = s_pos.update(r_b)
    s_neg.update(r_a)
    out_neg = s_neg.update(r_b_neg)
    assert out_pos.matrix is not None and out_neg.matrix is not None
    p_pos, _ = project_points(px_probe, out_pos.matrix, pitch)
    p_neg, _ = project_points(px_probe, out_neg.matrix, pitch)
    assert np.allclose(p_pos, p_neg, atol=1e-6)


def test_homography_smoother_snaps_on_camera_cut_and_rejects_invalid_matrix():
    pitch = PitchGeometry()
    verts = pitch.vertices()
    px1 = np.column_stack([100.0 + verts[:, 0] * 10.0, 50.0 + verts[:, 1] * 8.0])
    # Small 2m pan -> blended smoothly
    px_pan = np.column_stack([120.0 + verts[:, 0] * 10.0, 50.0 + verts[:, 1] * 8.0])
    # Sudden 30m jump (camera cut) -> snaps immediately to new pose
    px_cut = np.column_stack([400.0 + verts[:, 0] * 10.0, 50.0 + verts[:, 1] * 8.0])

    r1 = estimate_homography(px1, pitch)
    r_pan = estimate_homography(px_pan, pitch)
    r_cut = estimate_homography(px_cut, pitch)
    assert r1.matrix is not None and r_pan.matrix is not None and r_cut.matrix is not None

    smoother = HomographySmoother(alpha=0.25, max_hold_frames=2, max_jump_m=15.0)
    smoother.update(r1)
    blended_pan = smoother.update(r_pan)
    assert blended_pan.matrix is not None
    assert not np.allclose(blended_pan.matrix, r_pan.matrix, atol=1e-4)

    snapped = smoother.update(r_cut)
    assert snapped.valid is True and snapped.matrix is not None
    p_snap, _ = project_points(px_cut[:5], snapped.matrix, pitch)
    assert np.allclose(p_snap, verts[:5], atol=0.1)

    # Degenerate or wrong-shape matrix with valid=True yields reason="invalid_matrix"
    fresh = HomographySmoother(alpha=0.5, max_hold_frames=0)
    bad_shape = HomographyResult(np.eye(2), True, 10, 0.1, "ok")
    out_bad = fresh.update(bad_shape)
    assert out_bad.valid is False
    assert out_bad.matrix is None
    assert out_bad.reason == "invalid_matrix"


def test_homography_accepts_clean_fit_with_lone_outlier_on_vanishing_line():
    pitch = PitchGeometry()
    verts = pitch.vertices()
    # Vanishing line at v = 50.0 while all true pitch keypoints lie well below (v > 200)
    H_px2m = _broadcast_tilt_homography(50.0)
    H_m2px = np.linalg.inv(H_px2m)
    hom = np.hstack([verts, np.ones((32, 1))]) @ H_m2px.T
    px = hom[:, :2] / hom[:, 2:3]

    # Compute exact vanishing-line pixel from the 31-inlier fit so |w| < 1e-12 on the outlier
    px_31 = px.copy()
    px_31[31] = [0.0, 0.0]
    clean_res = estimate_homography(px_31, pitch)
    assert clean_res.valid and clean_res.matrix is not None
    H_fit = clean_res.matrix
    u_out = 640.0
    v_out = -(H_fit[2, 0] * u_out + H_fit[2, 2]) / H_fit[2, 1]

    px_with_outlier = px.copy()
    px_with_outlier[31] = [u_out, v_out]

    res = estimate_homography(px_with_outlier, pitch)
    assert res.valid is True, f"Expected valid fit despite vanishing-line outlier, got {res.reason}"
    assert res.matrix is not None
    assert res.reproj_error_m < 0.1
    proj, in_bounds = project_points(px[:5], res.matrix, pitch)
    assert np.all(in_bounds)
    assert np.allclose(proj, verts[:5], atol=0.1)
