from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from football_tracker.config import PitchGeometry, PipelineConfig
from football_tracker.trajectory import TRACK_COLUMNS

_DEFAULT_CONFIG = PipelineConfig()
_DEFAULT_PITCH = PitchGeometry()

SIGLIP_MODEL_ID = "google/siglip-base-patch16-224"
VALID_ATTACK_DIRS: frozenset[str] = frozenset({"left_to_right", "right_to_left"})

_FALLBACK_HEX_PAIR: tuple[str, str] = ("#CCCCCC", "#444444")
_SINGLE_CLUSTER_SECOND_HEX = "#808080"

_GK_INFER_END_ZONE_M = 20.0
_GK_ASSIGN_END_ZONE_M = 30.0
_MIN_BACKLINE_MARGIN_M = 2.0
_BALL_PROXIMITY_M = 3.0
_MAX_BALL_STEP_FRAMES = _DEFAULT_CONFIG.ball_max_gap_frames
_REQUIRED_INFER_COLUMNS: tuple[str, ...] = (
    "frame_idx",
    "entity_type",
    "raw_team_id",
    "x_raw",
    "homography_valid",
)
_REQUIRED_ASSIGN_COLUMNS: tuple[str, ...] = ("entity_type", "raw_team_id", "x_raw")

# Keep explicit schema alignment with TRACK_COLUMNS
assert set(_REQUIRED_INFER_COLUMNS).issubset(TRACK_COLUMNS)
assert set(_REQUIRED_ASSIGN_COLUMNS).issubset(TRACK_COLUMNS)


def _is_valid_crop(crop: Any) -> bool:
    if not (
        isinstance(crop, np.ndarray)
        and crop.ndim == 3
        and crop.size > 0
        and crop.shape[0] > 0
        and crop.shape[1] > 0
        and crop.shape[2] == 3
    ):
        return False
    if not (
        (np.issubdtype(crop.dtype, np.integer) or np.issubdtype(crop.dtype, np.floating))
        and crop.dtype != np.bool_
    ):
        return False
    if np.issubdtype(crop.dtype, np.floating) and not np.all(np.isfinite(crop)):
        return False
    return True


def _as_uint8_bgr(crop: np.ndarray) -> np.ndarray:
    if crop.dtype == np.uint8:
        return np.ascontiguousarray(crop)
    return np.ascontiguousarray(np.clip(crop, 0, 255).astype(np.uint8))


def _extract_torso_roi(crop_bgr: np.ndarray) -> np.ndarray:
    """Slice upper-torso ROI (y in [15%, 60%], x in [20%, 80%]), falling back safely on tiny crops."""
    h, w = crop_bgr.shape[:2]
    y1, y2 = int(h * 0.15), int(h * 0.60)
    x1, x2 = int(w * 0.20), int(w * 0.80)
    if y2 <= y1:
        y1, y2 = 0, h
    if x2 <= x1:
        x1, x2 = 0, w
    return crop_bgr[y1:y2, x1:x2]


def _extract_masked_torso_pixels(
    crop_bgr: np.ndarray,
    include_lab: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return non-grass torso pixels in (BGR, HSV, optional Lab), falling back for green jerseys."""
    torso_bgr = _extract_torso_roi(_as_uint8_bgr(crop_bgr))
    torso_hsv = cv2.cvtColor(torso_bgr, cv2.COLOR_BGR2HSV)

    h_ch = torso_hsv[..., 0]
    s_ch = torso_hsv[..., 1]
    v_ch = torso_hsv[..., 2]
    grass_mask = (h_ch >= 35) & (h_ch <= 85) & (s_ch > 40) & (v_ch > 40)

    if float(np.mean(grass_mask)) > 0.95 or not np.any(~grass_mask):
        keep = np.ones(grass_mask.shape, dtype=bool)
    else:
        keep = ~grass_mask

    pixels_bgr = torso_bgr[keep]
    pixels_hsv = torso_hsv[keep]
    pixels_lab = cv2.cvtColor(torso_bgr, cv2.COLOR_BGR2LAB)[keep] if include_lab else None
    return pixels_bgr, pixels_hsv, pixels_lab


def _crop_median_rgb(crop_bgr: np.ndarray) -> np.ndarray:
    pixels_bgr, _, _ = _extract_masked_torso_pixels(crop_bgr, include_lab=False)
    med_bgr = np.median(pixels_bgr, axis=0)
    return np.array([med_bgr[2], med_bgr[1], med_bgr[0]], dtype=np.float64)


def _extract_hsv_lab_feature(crop_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute a wraparound-safe masked-torso Lab + HSV feature vector and median RGB."""
    pixels_bgr, pixels_hsv, pixels_lab = _extract_masked_torso_pixels(crop_bgr, include_lab=True)
    assert pixels_lab is not None

    lab_f = pixels_lab.astype(np.float64) / 255.0
    hsv_f = pixels_hsv.astype(np.float64)
    hue_rad = hsv_f[:, 0] * (2.0 * np.pi / 180.0)
    sv_f = hsv_f[:, 1:3] / 255.0

    feature = np.concatenate(
        [
            np.mean(lab_f, axis=0),
            np.median(lab_f, axis=0),
            np.array([0.5 * float(np.mean(np.cos(hue_rad))), 0.5 * float(np.mean(np.sin(hue_rad)))]),
            np.mean(sv_f, axis=0),
            np.median(sv_f, axis=0),
        ]
    )
    med_bgr = np.median(pixels_bgr, axis=0)
    med_rgb = np.array([med_bgr[2], med_bgr[1], med_bgr[0]], dtype=np.float64)
    return feature, med_rgb


def _rgb_to_hex(rgb: np.ndarray | Sequence[float]) -> str:
    r, g, b = (int(np.clip(round(float(c)), 0, 255)) for c in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def _luminance(rgb: np.ndarray) -> float:
    return float(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])


class TeamClassifier:
    """Unsupervised 2-team jersey classifier supporting SigLIP+UMAP+KMeans and torso HSV/Lab KMeans."""

    def __init__(
        self,
        method: str = "siglip",
        device: str = "cuda",
        random_state: int = 42,
        batch_size: int = 32,
    ) -> None:
        if method not in {"siglip", "hsv"}:
            raise ValueError(f"method must be 'siglip' or 'hsv', got {method!r}")
        if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or int(batch_size) < 1:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")

        self.method = method
        self.device = device
        self.random_state = int(random_state)
        self.batch_size = int(batch_size)

        self._is_fitted: bool = False
        self._degenerate: bool = False
        self._kmeans: KMeans | None = None
        self._umap_reducer: Any = None
        self._raw_centroids: np.ndarray | None = None
        self._label_map: np.ndarray = np.array([0, 1], dtype=np.int64)
        self._hex_colors: tuple[str, str] = _FALLBACK_HEX_PAIR

        self._siglip_processor: Any = None
        self._siglip_model: Any = None
        self._resolved_device: str = device

    def _ensure_siglip_loaded(self) -> None:
        if self._siglip_processor is not None and self._siglip_model is not None:
            return
        import torch
        from transformers import AutoImageProcessor, SiglipVisionModel

        resolved = self.device
        if resolved.startswith("cuda") and not torch.cuda.is_available():
            resolved = "cpu"
        self._resolved_device = resolved

        self._siglip_processor = AutoImageProcessor.from_pretrained(SIGLIP_MODEL_ID)
        model = SiglipVisionModel.from_pretrained(SIGLIP_MODEL_ID)
        self._siglip_model = model.to(resolved)
        self._siglip_model.eval()

    def _embed_siglip(self, valid_crops: list[np.ndarray]) -> np.ndarray:
        self._ensure_siglip_loaded()
        import contextlib
        import torch
        from PIL import Image

        use_amp = str(self._resolved_device).startswith("cuda") and hasattr(torch, "autocast")
        embeddings: list[np.ndarray] = []
        for start in range(0, len(valid_crops), self.batch_size):
            batch_bgr = valid_crops[start : start + self.batch_size]
            batch_pil = [
                Image.fromarray(cv2.cvtColor(_as_uint8_bgr(c), cv2.COLOR_BGR2RGB))
                for c in batch_bgr
            ]
            inputs = self._siglip_processor(images=batch_pil, return_tensors="pt")
            inputs = {k: v.to(self._resolved_device) for k, v in inputs.items()}
            amp_ctx = (
                torch.autocast("cuda", dtype=torch.float16)
                if use_amp
                else contextlib.nullcontext()
            )
            with torch.no_grad(), amp_ctx:
                outputs = self._siglip_model(**inputs)
                pooled = getattr(outputs, "pooler_output", None)
                if pooled is None:
                    pooled = outputs.last_hidden_state.mean(dim=1)
                batch_np = np.asarray(pooled.detach().cpu().float().numpy(), dtype=np.float64)
                if batch_np.ndim == 1:
                    batch_np = batch_np[None, :]
            embeddings.append(batch_np)
        return np.vstack(embeddings)

    def _extract_features(
        self, valid_crops: list[np.ndarray], compute_rgb: bool
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if self.method == "hsv":
            feats: list[np.ndarray] = []
            rgbs: list[np.ndarray] = []
            for crop in valid_crops:
                feat, rgb = _extract_hsv_lab_feature(crop)
                feats.append(feat)
                if compute_rgb:
                    rgbs.append(rgb)
            return np.vstack(feats), (np.vstack(rgbs) if compute_rgb else None)

        embeddings = self._embed_siglip(valid_crops)
        crop_rgbs = np.vstack([_crop_median_rgb(c) for c in valid_crops]) if compute_rgb else None
        return embeddings, crop_rgbs

    def _predict_nearest_raw_centroid(self, features: np.ndarray) -> np.ndarray:
        assert self._raw_centroids is not None
        diffs = features[:, None, :] - self._raw_centroids[None, :, :]
        dists_sq = np.sum(diffs * diffs, axis=2)
        return np.argmin(dists_sq, axis=1).astype(np.int64)

    def fit(self, crops_bgr: list[np.ndarray]) -> TeamClassifier:
        """Fit the 2-cluster team classifier on outfield player BGR crops."""
        self._is_fitted = False
        self._degenerate = False
        self._umap_reducer = None
        self._kmeans = None
        self._raw_centroids = None
        self._label_map = np.array([0, 1], dtype=np.int64)

        valid_crops = [c for c in crops_bgr if _is_valid_crop(c)]

        if len(valid_crops) == 0:
            self._degenerate = True
            self._hex_colors = _FALLBACK_HEX_PAIR
            self._is_fitted = True
            return self

        if len(valid_crops) < 2:
            self._degenerate = True
            self._hex_colors = (_rgb_to_hex(_crop_median_rgb(valid_crops[0])), _SINGLE_CLUSTER_SECOND_HEX)
            self._is_fitted = True
            return self

        features, crop_rgbs = self._extract_features(valid_crops, compute_rgb=True)
        assert crop_rgbs is not None

        n_unique = int(np.unique(np.round(features, decimals=8), axis=0).shape[0])
        if n_unique < 2:
            self._degenerate = True
            med_rgb = np.median(crop_rgbs, axis=0)
            self._hex_colors = (_rgb_to_hex(med_rgb), _SINGLE_CLUSTER_SECOND_HEX)
            self._is_fitted = True
            return self

        cluster_inputs = features
        if self.method == "siglip" and n_unique >= 6:
            import umap

            n_components = min(3, features.shape[1], n_unique - 2)
            n_neighbors = min(15, n_unique - 1)
            try:
                reducer = umap.UMAP(
                    n_components=n_components,
                    n_neighbors=n_neighbors,
                    random_state=self.random_state,
                    transform_seed=self.random_state,
                )
                reduced = np.asarray(reducer.fit_transform(features), dtype=np.float64)
                if (
                    reduced.ndim == 2
                    and reduced.shape[0] == features.shape[0]
                    and np.all(np.isfinite(reduced))
                    and int(np.unique(np.round(reduced, decimals=8), axis=0).shape[0]) >= 2
                ):
                    self._umap_reducer = reducer
                    cluster_inputs = reduced
                else:
                    self._umap_reducer = None
                    cluster_inputs = features
            except Exception:
                self._umap_reducer = None
                cluster_inputs = features

        kmeans = KMeans(n_clusters=2, n_init="auto", random_state=self.random_state)
        raw_labels = kmeans.fit_predict(cluster_inputs)

        if len(np.unique(raw_labels)) < 2:
            self._degenerate = True
            med_rgb = np.median(crop_rgbs, axis=0)
            self._hex_colors = (_rgb_to_hex(med_rgb), _SINGLE_CLUSTER_SECOND_HEX)
            self._is_fitted = True
            return self

        raw_rgbs = {
            0: np.median(crop_rgbs[raw_labels == 0], axis=0),
            1: np.median(crop_rgbs[raw_labels == 1], axis=0),
        }
        canonical_order = sorted(
            (0, 1),
            key=lambda c: (_luminance(raw_rgbs[c]), float(raw_rgbs[c][0]), float(raw_rgbs[c][1]), float(raw_rgbs[c][2])),
        )
        self._label_map = np.empty(2, dtype=np.int64)
        self._label_map[canonical_order[0]] = 0
        self._label_map[canonical_order[1]] = 1
        mapped_labels = self._label_map[raw_labels]
        self._raw_centroids = np.vstack(
            [
                np.mean(features[mapped_labels == 0], axis=0),
                np.mean(features[mapped_labels == 1], axis=0),
            ]
        )
        self._hex_colors = (
            _rgb_to_hex(raw_rgbs[canonical_order[0]]),
            _rgb_to_hex(raw_rgbs[canonical_order[1]]),
        )
        self._kmeans = kmeans
        self._degenerate = False
        self._is_fitted = True
        return self

    def predict(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        """Predict cluster IDs in ``{0, 1}`` for a list of BGR player crops."""
        if not self._is_fitted:
            raise RuntimeError("TeamClassifier must be fitted before calling predict().")

        n = len(crops_bgr)
        if n == 0:
            return np.empty((0,), dtype=np.int64)

        preds = np.zeros(n, dtype=np.int64)
        if self._degenerate or self._kmeans is None:
            return preds

        valid_indices = [idx for idx, crop in enumerate(crops_bgr) if _is_valid_crop(crop)]
        if not valid_indices:
            return preds

        valid_crops = [crops_bgr[idx] for idx in valid_indices]
        features, _ = self._extract_features(valid_crops, compute_rgb=False)
        valid_preds = np.empty(len(valid_indices), dtype=np.int64)

        if self._umap_reducer is not None:
            cluster_inputs: np.ndarray | None = None
            try:
                transformed = np.asarray(self._umap_reducer.transform(features), dtype=np.float64)
                if transformed.ndim == 2 and transformed.shape[0] == len(valid_indices):
                    cluster_inputs = transformed
                    finite_mask = np.all(np.isfinite(transformed), axis=1)
                else:
                    finite_mask = np.zeros(len(valid_indices), dtype=bool)
            except Exception:
                finite_mask = np.zeros(len(valid_indices), dtype=bool)

            if cluster_inputs is not None and np.any(finite_mask):
                raw_preds = self._kmeans.predict(cluster_inputs[finite_mask])
                valid_preds[finite_mask] = self._label_map[raw_preds]

            if not np.all(finite_mask):
                non_finite_mask = ~finite_mask
                valid_preds[non_finite_mask] = self._predict_nearest_raw_centroid(features[non_finite_mask])
        else:
            raw_preds = self._kmeans.predict(features)
            valid_preds = self._label_map[raw_preds]

        preds[valid_indices] = valid_preds
        return preds

    def team_hex_colors(self) -> tuple[str, str]:
        """Return representative median non-grass torso ``#RRGGBB`` hex colors for clusters 0 and 1."""
        if not self._is_fitted:
            raise RuntimeError("TeamClassifier must be fitted before calling team_hex_colors().")
        return self._hex_colors


@dataclass(frozen=True)
class AttackDirectionInference:
    """Inferred attack direction for raw team 0, confidence tier, and primary reasoning cue."""

    team_0_attack_dir: str
    direction_confidence: str
    direction_reason: str


def _valid_homography_mask(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.to_numpy(dtype=bool, na_value=False)
    return series.isin([True, np.bool_(True)]).to_numpy(dtype=bool, na_value=False)


def _compute_shared_frame_stats(
    outfield: pd.DataFrame,
) -> tuple[float | None, float | None, float | None]:
    """Return mean per-frame (left_backline_margin, right_backline_margin, mean_x_diff) across shared frames."""
    left_margins: list[float] = []
    right_margins: list[float] = []
    mean_diffs: list[float] = []

    for _, frame_df in outfield.groupby("frame_idx", sort=False):
        teams = frame_df["raw_team_id"].to_numpy(dtype=np.int64)
        xs = frame_df["_x"].to_numpy(dtype=np.float64)
        x0 = xs[teams == 0]
        x1 = xs[teams == 1]
        if x0.size == 0 or x1.size == 0:
            continue
        mean_diffs.append(float(np.mean(x1) - np.mean(x0)))
        if x0.size >= 2 and x1.size >= 2:
            p15_0, p85_0 = np.percentile(x0, [15.0, 85.0])
            p15_1, p85_1 = np.percentile(x1, [15.0, 85.0])
            left_margins.append(float(p15_1 - p15_0))
            right_margins.append(float(p85_1 - p85_0))

    left_mean = float(np.mean(left_margins)) if left_margins else None
    right_mean = float(np.mean(right_margins)) if right_margins else None
    mean_diff = float(np.mean(mean_diffs)) if mean_diffs else None
    return left_mean, right_mean, mean_diff


def _vote_from_margin(margin: float | None, min_margin_m: float = _MIN_BACKLINE_MARGIN_M) -> str | None:
    if margin is None or abs(margin) < min_margin_m:
        return None
    return "left_to_right" if margin > 0.0 else "right_to_left"


def _compute_ball_progression_cue(valid: pd.DataFrame, outfield: pd.DataFrame) -> float:
    """Compute signed ball x-progression while within proximity of Team 0 vs Team 1."""
    ball_mask = (valid["entity_type"] == "ball").to_numpy(dtype=bool, na_value=False)
    ball = valid.loc[ball_mask]
    if len(ball) < 2 or len(outfield) == 0:
        return 0.0

    has_y = "_y" in valid.columns
    if has_y:
        ball_frames = (
            ball.groupby("frame_idx", sort=True)[["_x", "_y"]].mean().reset_index()
        )
    else:
        ball_frames = ball.groupby("frame_idx", sort=True)[["_x"]].mean().reset_index()

    if len(ball_frames) < 2:
        return 0.0

    players_by_frame: dict[Any, tuple[np.ndarray, np.ndarray | None, np.ndarray]] = {}
    for f_idx, grp in outfield.groupby("frame_idx", sort=False):
        px = grp["_x"].to_numpy(dtype=np.float64)
        py = grp["_y"].to_numpy(dtype=np.float64) if has_y else None
        teams = grp["raw_team_id"].to_numpy(dtype=np.int64)
        players_by_frame[f_idx] = (px, py, teams)

    frame_ids = ball_frames["frame_idx"].to_numpy()
    bx = ball_frames["_x"].to_numpy(dtype=np.float64)
    by = ball_frames["_y"].to_numpy(dtype=np.float64) if has_y else None

    proximate_team = np.full(len(frame_ids), -1, dtype=np.int64)
    for i, f_idx in enumerate(frame_ids):
        entry = players_by_frame.get(f_idx)
        if entry is None:
            continue
        px, py, teams = entry
        if has_y and by is not None and py is not None and np.isfinite(by[i]):
            finite_py = np.isfinite(py)
            dists = np.where(
                finite_py,
                np.hypot(px - bx[i], py - by[i]),
                np.abs(px - bx[i]),
            )
        else:
            dists = np.abs(px - bx[i])

        min_dist = float(np.min(dists))
        if min_dist > _BALL_PROXIMITY_M:
            continue
        tied_teams = np.unique(teams[dists <= min_dist + 1e-9])
        if tied_teams.size == 1:
            proximate_team[i] = int(tied_teams[0])

    team0_net_dx = 0.0
    team1_net_dx = 0.0
    for i in range(len(frame_ids) - 1):
        frame_step = float(frame_ids[i + 1] - frame_ids[i])
        if frame_step <= 0.0 or frame_step > _MAX_BALL_STEP_FRAMES:
            continue
        dx = float(bx[i + 1] - bx[i])
        if proximate_team[i] == 0:
            team0_net_dx += dx
        elif proximate_team[i] == 1:
            team1_net_dx += dx

    return float(np.clip((team0_net_dx - team1_net_dx) / 10.0, -1.0, 1.0))


def infer_clip_attack_direction(
    tracks_df: pd.DataFrame,
    min_gk_frames: int = _DEFAULT_CONFIG.min_gk_frames,
    pitch_length_m: float = _DEFAULT_PITCH.length_m,
) -> AttackDirectionInference:
    """Infer Team 0 attack direction non-circularly from valid outfield backlines and GK sightings."""
    if isinstance(min_gk_frames, bool) or not isinstance(min_gk_frames, (int, np.integer)) or int(min_gk_frames) < 1:
        raise ValueError(f"min_gk_frames must be an integer >= 1, got {min_gk_frames!r}")
    if not np.isfinite(pitch_length_m) or pitch_length_m <= 0.0:
        raise ValueError(f"pitch_length_m must be finite and > 0, got {pitch_length_m}")

    if tracks_df.empty:
        return AttackDirectionInference("left_to_right", "low", "midfield_heuristic")

    missing = [col for col in _REQUIRED_INFER_COLUMNS if col not in tracks_df.columns]
    if missing:
        raise ValueError(f"Missing required track columns for attack-direction inference: {missing}")

    x_num = pd.to_numeric(tracks_df["x_raw"], errors="coerce").to_numpy(dtype=np.float64)
    valid_mask = _valid_homography_mask(tracks_df["homography_valid"]) & np.isfinite(x_num)
    if not np.any(valid_mask):
        return AttackDirectionInference("left_to_right", "low", "midfield_heuristic")

    valid = tracks_df.loc[valid_mask].copy()
    valid["_x"] = x_num[valid_mask]
    if "y_raw" in valid.columns:
        valid["_y"] = pd.to_numeric(valid["y_raw"], errors="coerce").to_numpy(dtype=np.float64)

    is_player = (valid["entity_type"] == "player").to_numpy(dtype=bool, na_value=False)
    is_team01 = valid["raw_team_id"].isin([0, 1]).to_numpy(dtype=bool, na_value=False)
    outfield = valid.loc[is_player & is_team01]
    is_gk = (valid["entity_type"] == "goalkeeper").to_numpy(dtype=bool, na_value=False)
    gks = valid.loc[is_gk]

    left_end_x = min(_GK_INFER_END_ZONE_M, pitch_length_m * 0.5)
    right_end_x = max(pitch_length_m - _GK_INFER_END_ZONE_M, pitch_length_m * 0.5)

    left_gk_frames = int(gks.loc[gks["_x"] < left_end_x, "frame_idx"].nunique())
    right_gk_frames = int(gks.loc[gks["_x"] > right_end_x, "frame_idx"].nunique())

    left_margin, right_margin, shared_mean_diff = _compute_shared_frame_stats(outfield)

    has_left_gk = left_gk_frames >= int(min_gk_frames)
    has_right_gk = right_gk_frames >= int(min_gk_frames)

    if has_left_gk and has_right_gk:
        left_vote = _vote_from_margin(left_margin)
        right_vote = _vote_from_margin(right_margin)
        if left_vote is not None and right_vote is not None and left_vote == right_vote:
            return AttackDirectionInference(left_vote, "high", "gk_and_backline")
    elif has_left_gk:
        left_vote = _vote_from_margin(left_margin)
        mean_vote = _vote_from_margin(shared_mean_diff)
        if left_vote is not None and (mean_vote is None or mean_vote == left_vote):
            return AttackDirectionInference(left_vote, "high", "gk_and_backline")
    elif has_right_gk:
        right_vote = _vote_from_margin(right_margin)
        mean_vote = _vote_from_margin(shared_mean_diff)
        if right_vote is not None and (mean_vote is None or mean_vote == right_vote):
            return AttackDirectionInference(right_vote, "high", "gk_and_backline")

    # Fallback: midfield heuristic combining outfield mean-x ordering + ball proximity progression
    x_cue = 0.0
    if shared_mean_diff is not None:
        x_cue = float(np.clip(shared_mean_diff / 20.0, -1.0, 1.0))
    else:
        x0 = outfield.loc[outfield["raw_team_id"] == 0, "_x"].to_numpy(dtype=np.float64)
        x1 = outfield.loc[outfield["raw_team_id"] == 1, "_x"].to_numpy(dtype=np.float64)
        if x0.size > 0 and x1.size > 0:
            x_cue = float(np.clip((float(np.mean(x1)) - float(np.mean(x0))) / 20.0, -1.0, 1.0))
        elif x0.size > 0:
            x_cue = 0.5 * float(np.clip((pitch_length_m * 0.5 - float(np.mean(x0))) / 20.0, -1.0, 1.0))
        elif x1.size > 0:
            x_cue = 0.5 * float(np.clip((float(np.mean(x1)) - pitch_length_m * 0.5) / 20.0, -1.0, 1.0))

    ball_cue = _compute_ball_progression_cue(valid, outfield)
    combined_score = x_cue + 0.6 * ball_cue
    attack_dir = "right_to_left" if combined_score < 0.0 else "left_to_right"
    return AttackDirectionInference(attack_dir, "low", "midfield_heuristic")


def assign_goalkeeper_teams(
    tracks_df: pd.DataFrame,
    team_0_attack_dir: str,
    pitch_length_m: float = _DEFAULT_PITCH.length_m,
) -> pd.DataFrame:
    """Assign goalkeeper ``raw_team_id`` solely from defended goal end after attack-direction inference."""
    if team_0_attack_dir not in VALID_ATTACK_DIRS:
        raise ValueError(
            f"team_0_attack_dir must be one of {sorted(VALID_ATTACK_DIRS)}, got {team_0_attack_dir!r}"
        )
    if not np.isfinite(pitch_length_m) or pitch_length_m <= 0.0:
        raise ValueError(f"pitch_length_m must be finite and > 0, got {pitch_length_m}")

    result = tracks_df.copy()
    if result.empty:
        return result

    missing = [col for col in _REQUIRED_ASSIGN_COLUMNS if col not in result.columns]
    if missing:
        raise ValueError(f"Missing required track columns for goalkeeper assignment: {missing}")

    is_gk = (result["entity_type"] == "goalkeeper").to_numpy(dtype=bool, na_value=False)
    if not np.any(is_gk):
        return result

    x_vals = pd.to_numeric(result["x_raw"], errors="coerce").to_numpy(dtype=np.float64)
    valid_x = np.isfinite(x_vals)
    if "homography_valid" in result.columns:
        valid_x = valid_x & _valid_homography_mask(result["homography_valid"])

    left_thresh = min(_GK_ASSIGN_END_ZONE_M, pitch_length_m * 0.5)
    right_thresh = max(pitch_length_m - _GK_ASSIGN_END_ZONE_M, pitch_length_m * 0.5)

    left_team_id = 0 if team_0_attack_dir == "left_to_right" else 1
    right_team_id = 1 - left_team_id

    if pd.api.types.is_unsigned_integer_dtype(result["raw_team_id"].dtype):
        result["raw_team_id"] = result["raw_team_id"].astype(np.int64)
    result.loc[is_gk, "raw_team_id"] = -1
    result.loc[is_gk & valid_x & (x_vals < left_thresh), "raw_team_id"] = left_team_id
    result.loc[is_gk & valid_x & (x_vals > right_thresh), "raw_team_id"] = right_team_id
    return result
