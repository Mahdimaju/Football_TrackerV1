from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from football_tracker.config import PitchGeometry

_MIN_SV_RATIO = 1e-2
_MIN_MINOR_SPREAD = 1e-3
_MIN_JACOBIAN_DET = 1e-8
_MAX_JACOBIAN_DET = 1e2
_MIN_W_ABS = 1e-6
_SMOOTHER_REF_POINTS = np.array(
    [
        (52.5, 34.0),
        (26.25, 17.0),
        (78.75, 17.0),
        (26.25, 51.0),
        (78.75, 51.0),
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class HomographyResult:
    matrix: np.ndarray | None
    valid: bool
    num_keypoints: int
    reproj_error_m: float
    reason: str


def _has_sufficient_2d_spread(points: np.ndarray) -> bool:
    if len(points) < 3:
        return False
    centered = points - points.mean(axis=0)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    if singular_values.size < 2 or singular_values[0] <= 1e-6:
        return False
    return bool(
        singular_values[1] > _MIN_MINOR_SPREAD
        and (singular_values[1] / singular_values[0]) >= _MIN_SV_RATIO
    )


def _jacobian_det(matrix: np.ndarray, u: float, v: float) -> float:
    x_p = matrix[0, 0] * u + matrix[0, 1] * v + matrix[0, 2]
    y_p = matrix[1, 0] * u + matrix[1, 1] * v + matrix[1, 2]
    w = matrix[2, 0] * u + matrix[2, 1] * v + matrix[2, 2]
    if not np.isfinite(w) or abs(w) < 1e-9:
        return float("nan")
    inv_w2 = 1.0 / (w * w)
    dx_du = (matrix[0, 0] * w - matrix[2, 0] * x_p) * inv_w2
    dx_dv = (matrix[0, 1] * w - matrix[2, 1] * x_p) * inv_w2
    dy_du = (matrix[1, 0] * w - matrix[2, 0] * y_p) * inv_w2
    dy_dv = (matrix[1, 1] * w - matrix[2, 1] * y_p) * inv_w2
    return float(dx_du * dy_dv - dx_dv * dy_du)


def _apply_homography(points_px: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ones = np.ones((len(points_px), 1), dtype=np.float64)
    hom = np.hstack([points_px, ones]) @ matrix.T
    w = hom[:, 2]
    valid_w = np.isfinite(w) & (np.abs(w) > 1e-9) & np.all(np.isfinite(hom[:, :2]), axis=1)
    projected = np.full((len(points_px), 2), np.nan, dtype=np.float64)
    projected[valid_w] = hom[valid_w, :2] / w[valid_w, None]
    return projected, valid_w


def estimate_homography(
    pixel_kpts: np.ndarray,
    pitch: PitchGeometry,
    kpt_conf: np.ndarray | None = None,
    min_keypoints: int = 4,
    min_conf: float = 0.5,
    max_reproj_error_m: float = 2.0,
) -> HomographyResult:
    """Estimate and geometrically validate a pixel-to-pitch (meters) homography."""
    pitch_verts = pitch.vertices()
    pts_px = np.asarray(pixel_kpts, dtype=np.float64)
    if pts_px.ndim != 2 or pts_px.shape != pitch_verts.shape:
        return HomographyResult(None, False, 0, float("inf"), "invalid_shape")

    # YOLO pose/keypoint models emit (0, 0) for undetected landmarks.
    valid_mask = (
        np.all(np.isfinite(pts_px), axis=1)
        & (pts_px[:, 0] > 1.0)
        & (pts_px[:, 1] > 1.0)
    )
    if kpt_conf is not None:
        conf = np.asarray(kpt_conf, dtype=np.float64)
        if conf.ndim != 1 or conf.shape[0] != pitch_verts.shape[0]:
            return HomographyResult(None, False, 0, float("inf"), "invalid_conf_shape")
        valid_mask &= np.isfinite(conf) & (conf >= min_conf)

    num_kpts = int(valid_mask.sum())
    required_kpts = max(int(min_keypoints), 4)
    if num_kpts < required_kpts:
        return HomographyResult(None, False, num_kpts, float("inf"), "too_few_keypoints")

    src = pts_px[valid_mask]
    dst = pitch_verts[valid_mask]

    if not (_has_sufficient_2d_spread(src) and _has_sufficient_2d_spread(dst)):
        return HomographyResult(None, False, num_kpts, float("inf"), "collinear_keypoints")

    ransac_thresh_m = min(5.0, max(float(max_reproj_error_m) * 1.5, 2.0))
    matrix, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh_m)
    if matrix is None or not np.all(np.isfinite(matrix)):
        return HomographyResult(None, False, num_kpts, float("inf"), "homography_failed")

    norm = float(np.linalg.norm(matrix))
    if not np.isfinite(norm) or norm < 1e-12:
        return HomographyResult(None, False, num_kpts, float("inf"), "homography_failed")
    matrix = (matrix / norm).astype(np.float64)

    if inlier_mask is not None:
        inliers = inlier_mask.ravel().astype(bool)
        if int(inliers.sum()) < required_kpts:
            return HomographyResult(None, False, num_kpts, float("inf"), "too_few_inliers")
        if not (_has_sufficient_2d_spread(src[inliers]) and _has_sufficient_2d_spread(dst[inliers])):
            return HomographyResult(None, False, num_kpts, float("inf"), "collinear_inliers")
    else:
        inliers = np.ones(len(src), dtype=bool)
    eval_src = src[inliers]

    det_h = float(np.linalg.det(matrix))
    if not np.isfinite(det_h) or abs(det_h) < 1e-18:
        return HomographyResult(None, False, num_kpts, float("inf"), "singular_homography")

    # Reject homographies whose projective horizon cuts through the visible keypoints.
    w_vals = eval_src[:, 0] * matrix[2, 0] + eval_src[:, 1] * matrix[2, 1] + matrix[2, 2]
    if (
        not np.all(np.isfinite(w_vals))
        or np.any(np.abs(w_vals) < _MIN_W_ABS)
        or float(np.min(w_vals) * np.max(w_vals)) <= 0.0
    ):
        return HomographyResult(None, False, num_kpts, float("inf"), "horizon_crossing")

    if float(np.median(w_vals)) < 0.0:
        matrix = -matrix

    # Verify positive orientation Jacobian (non-inverted, non-exploding) at centroid and pitch center.
    u_mean, v_mean = float(eval_src[:, 0].mean()), float(eval_src[:, 1].mean())
    det_j_centroid = _jacobian_det(matrix, u_mean, v_mean)
    if not np.isfinite(det_j_centroid) or det_j_centroid <= 0.0:
        return HomographyResult(None, False, num_kpts, float("inf"), "inverted_orientation")
    if not (_MIN_JACOBIAN_DET < det_j_centroid < _MAX_JACOBIAN_DET):
        return HomographyResult(None, False, num_kpts, float("inf"), "exploding_homography")

    try:
        matrix_inv = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return HomographyResult(None, False, num_kpts, float("inf"), "singular_homography")

    center_hom = matrix_inv @ np.array([pitch.length_m / 2.0, pitch.width_m / 2.0, 1.0])
    if not np.all(np.isfinite(center_hom)) or abs(center_hom[2]) < 1e-9:
        return HomographyResult(None, False, num_kpts, float("inf"), "exploding_homography")

    u_c, v_c = float(center_hom[0] / center_hom[2]), float(center_hom[1] / center_hom[2])
    det_j_center = _jacobian_det(matrix, u_c, v_c)
    if not np.isfinite(det_j_center) or det_j_center <= 0.0:
        return HomographyResult(None, False, num_kpts, float("inf"), "inverted_orientation")
    if not (_MIN_JACOBIAN_DET < det_j_center < _MAX_JACOBIAN_DET):
        return HomographyResult(None, False, num_kpts, float("inf"), "exploding_homography")

    pred_m, valid_proj = _apply_homography(src, matrix)
    if not np.all(valid_proj[inliers]):
        return HomographyResult(None, False, num_kpts, float("inf"), "invalid_projection")

    errors_m = np.full(len(src), float("inf"), dtype=np.float64)
    errors_m[valid_proj] = np.linalg.norm(pred_m[valid_proj] - dst[valid_proj], axis=1)
    reproj_error_m = float(np.median(errors_m))
    if not np.isfinite(reproj_error_m) or reproj_error_m > max_reproj_error_m:
        return HomographyResult(None, False, num_kpts, reproj_error_m, "high_reproj_error")

    return HomographyResult(
        matrix=matrix,
        valid=True,
        num_keypoints=num_kpts,
        reproj_error_m=reproj_error_m,
        reason="ok",
    )


def project_points(
    points_px: np.ndarray,
    matrix: np.ndarray,
    pitch: PitchGeometry,
    margin_m: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project pixel coordinates (N, 2) to pitch meters and flag buffered in-bounds points."""
    pts = np.asarray(points_px, dtype=np.float64)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=bool)
    if pts.ndim == 1 and pts.shape[0] == 2:
        pts = pts.reshape(1, 2)
    elif pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"points_px must have shape (N, 2), got {pts.shape}")

    mat = np.asarray(matrix, dtype=np.float64)
    if mat.shape != (3, 3) or not np.all(np.isfinite(mat)):
        nan_out = np.full((len(pts), 2), np.nan, dtype=np.float64)
        return nan_out, np.zeros((len(pts),), dtype=bool)

    points_m, valid_w = _apply_homography(pts, mat)
    in_bounds = (
        valid_w
        & (points_m[:, 0] >= -margin_m)
        & (points_m[:, 0] <= pitch.length_m + margin_m)
        & (points_m[:, 1] >= -margin_m)
        & (points_m[:, 1] <= pitch.width_m + margin_m)
    )
    return points_m, in_bounds


def _is_valid_blended_homography(matrix: np.ndarray) -> bool:
    norm = float(np.linalg.norm(matrix))
    if not np.isfinite(norm) or norm < 1e-12:
        return False
    unit = matrix / norm
    det_h = float(np.linalg.det(unit))
    if not np.isfinite(det_h) or abs(det_h) < 1e-18:
        return False
    try:
        unit_inv = np.linalg.inv(unit)
    except np.linalg.LinAlgError:
        return False
    center_hom = unit_inv @ np.array([52.5, 34.0, 1.0], dtype=np.float64)
    if not np.all(np.isfinite(center_hom)) or abs(center_hom[2]) < 1e-9:
        return False
    u_c = float(center_hom[0] / center_hom[2])
    v_c = float(center_hom[1] / center_hom[2])
    det_j = _jacobian_det(unit, u_c, v_c)
    return bool(np.isfinite(det_j) and det_j > 0.0)


class HomographySmoother:
    """EMA smoother for Frobenius-normalized homographies with jump reset and outage hold."""

    def __init__(
        self,
        alpha: float = 0.25,
        max_hold_frames: int = 12,
        max_jump_m: float = 15.0,
    ) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if max_hold_frames < 0:
            raise ValueError(f"max_hold_frames must be >= 0, got {max_hold_frames}")
        if max_jump_m <= 0.0:
            raise ValueError(f"max_jump_m must be > 0, got {max_jump_m}")
        self.alpha = float(alpha)
        self.max_hold_frames = int(max_hold_frames)
        self.max_jump_m = float(max_jump_m)
        self._smoothed_matrix: np.ndarray | None = None
        self._last_reproj_error_m: float = float("inf")
        self._missed_frames: int = 0

    def reset(self) -> None:
        self._smoothed_matrix = None
        self._last_reproj_error_m = float("inf")
        self._missed_frames = 0

    def _exceeds_jump_threshold(self, current: np.ndarray, previous: np.ndarray) -> bool:
        try:
            prev_inv = np.linalg.inv(previous)
        except np.linalg.LinAlgError:
            return True
        transfer = current @ prev_inv
        ones = np.ones((len(_SMOOTHER_REF_POINTS), 1), dtype=np.float64)
        hom = np.hstack([_SMOOTHER_REF_POINTS, ones]) @ transfer.T
        w = hom[:, 2]
        if (
            not np.all(np.isfinite(hom))
            or np.any(np.abs(w) < 1e-9)
            or float(np.min(w) * np.max(w)) <= 0.0
        ):
            return True
        mapped = hom[:, :2] / w[:, None]
        displacements = np.linalg.norm(mapped - _SMOOTHER_REF_POINTS, axis=1)
        return bool(float(np.median(displacements)) > self.max_jump_m)

    def update(self, result: HomographyResult) -> HomographyResult:
        if result.valid and result.matrix is not None:
            current = np.asarray(result.matrix, dtype=np.float64)
            if current.shape != (3, 3) or not np.all(np.isfinite(current)):
                return self._handle_invalid(result, reason_override="invalid_matrix")
            norm = float(np.linalg.norm(current))
            if not np.isfinite(norm) or norm < 1e-12:
                return self._handle_invalid(result, reason_override="invalid_matrix")
            current = current / norm

            if self._smoothed_matrix is None:
                self._smoothed_matrix = current.copy()
            else:
                if float(np.sum(current * self._smoothed_matrix)) < 0.0:
                    current = -current
                if self._exceeds_jump_threshold(current, self._smoothed_matrix):
                    self._smoothed_matrix = current.copy()
                else:
                    blended = self.alpha * current + (1.0 - self.alpha) * self._smoothed_matrix
                    if _is_valid_blended_homography(blended):
                        self._smoothed_matrix = blended / float(np.linalg.norm(blended))
                    else:
                        self._smoothed_matrix = current.copy()

            self._missed_frames = 0
            self._last_reproj_error_m = result.reproj_error_m
            return HomographyResult(
                matrix=self._smoothed_matrix.copy(),
                valid=True,
                num_keypoints=result.num_keypoints,
                reproj_error_m=result.reproj_error_m,
                reason=result.reason,
            )

        return self._handle_invalid(result)

    def _handle_invalid(
        self,
        result: HomographyResult,
        reason_override: str | None = None,
    ) -> HomographyResult:
        self._missed_frames += 1
        if self._smoothed_matrix is not None and self._missed_frames <= self.max_hold_frames:
            return HomographyResult(
                matrix=self._smoothed_matrix.copy(),
                valid=True,
                num_keypoints=result.num_keypoints,
                reproj_error_m=self._last_reproj_error_m,
                reason=f"held_{self._missed_frames}",
            )
        self.reset()
        return HomographyResult(
            matrix=None,
            valid=False,
            num_keypoints=result.num_keypoints,
            reproj_error_m=result.reproj_error_m,
            reason=reason_override or result.reason or "hold_expired",
        )
