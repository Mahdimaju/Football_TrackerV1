from __future__ import annotations

import inspect
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import pandas as pd

from football_tracker.config import (
    PitchGeometry,
    PipelineConfig,
    STARTER_CLIPS,
    STARTER_WEIGHTS,
)
from football_tracker.events import extract_clip_events
from football_tracker.homography import HomographySmoother, estimate_homography, project_points
from football_tracker.metadata import render_team_swatches, upsert_clip_metadata
from football_tracker.team import (
    TeamClassifier,
    assign_goalkeeper_teams,
    infer_clip_attack_direction,
)
from football_tracker.trajectory import TRACK_COLUMNS, clean_ball_trajectory, load_tracks, save_tracks
from football_tracker.visualization import annotate_qa_frame

NEUTRAL_TEAM_HEX: tuple[str, str] = ("#FF1493", "#00BFFF")
_WEIGHT_FILENAMES: tuple[str, str, str] = (
    "football-player-detection.pt",
    "football-ball-detection.pt",
    "football-pitch-detection.pt",
)
_ANNOUNCED_GPU: str | None = None


@dataclass(frozen=True)
class ClipExtractionSummary:
    """Per-clip summary returned by extract_clip and run_batch_extraction."""

    clip_id: str
    status: str
    num_frames: int
    valid_homography_pct: float
    num_events: int
    tracks_path: Path
    events_path: Path
    video_path: Path | None


class FrameDetectorProtocol(Protocol):
    """Protocol implemented by broadcast frame detectors used by the extraction pipeline."""

    def detect_frame(
        self, frame_idx: int, frame_bgr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], np.ndarray | None]: ...


def detect_device(prefer_gpu: bool = True) -> str:
    """Return 'cuda' when prefer_gpu is True and PyTorch reports a CUDA device, else 'cpu'."""
    global _ANNOUNCED_GPU
    if not prefer_gpu:
        return "cpu"
    try:
        import torch
    except ImportError:
        return "cpu"

    if torch is not None and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        if _ANNOUNCED_GPU != gpu_name:
            print(f"GPU CUDA aktif: {gpu_name}")
            _ANNOUNCED_GPU = gpu_name
        return "cuda"
    return "cpu"


def download_starter_assets(
    config: PipelineConfig,
    download_clips: bool = True,
    clip_names: list[str] | None = None,
) -> dict[str, Path]:
    """Download Roboflow starter weights and Bundesliga sample clips from Google Drive."""
    config.ensure_directories()

    selected_clips: list[str] = []
    if download_clips:
        selected_clips = list(STARTER_CLIPS.keys())[:4] if clip_names is None else list(clip_names)
        for name in selected_clips:
            if name not in STARTER_CLIPS:
                valid = ", ".join(sorted(STARTER_CLIPS))
                raise ValueError(f"Unknown starter clip {name!r}. Valid choices: {valid}")

    targets: list[tuple[str, str, Path]] = [
        (name, file_id, config.weights_dir / name)
        for name, file_id in STARTER_WEIGHTS.items()
    ]
    for name in selected_clips:
        targets.append((name, STARTER_CLIPS[name], config.input_clips_dir / name))

    assets: dict[str, Path] = {}
    gdown_module: Any = None
    for name, file_id, dest in targets:
        assets[name] = dest
        if dest.exists() and dest.stat().st_size > 0:
            continue
        if gdown_module is None:
            import gdown as gdown_module
        gdown_module.download(id=file_id, output=str(dest), quiet=False)
        if not dest.exists() or dest.stat().st_size == 0:
            raise RuntimeError(f"Download failed or produced empty file: {dest}")
    return assets


def _create_bytetrack(sv: Any, min_consecutive_frames: int) -> tuple[Any, str]:
    """Instantiate ByteTrack across supervision <0.31 (sv.ByteTrack) and >=0.31 (trackers)."""
    if hasattr(sv, "ByteTrack"):
        return (
            sv.ByteTrack(minimum_consecutive_frames=min_consecutive_frames),
            "update_with_detections",
        )
    try:
        from trackers import ByteTrackTracker
    except ImportError as exc:
        raise ImportError(
            "supervision >= 0.31 removed sv.ByteTrack; install the 'trackers' package "
            "(`pip install trackers`)."
        ) from exc
    return (
        ByteTrackTracker(minimum_consecutive_frames=min_consecutive_frames),
        "update",
    )


class YoloBroadcastDetector:
    """YOLO + ByteTrack + sliced ball detector for broadcast football clips."""

    def __init__(self, config: PipelineConfig, device: str | None = None) -> None:
        from ultralytics import YOLO
        import supervision as sv

        self.config = config
        self.device = device or detect_device()
        self._sv = sv

        player_w, ball_w, pitch_w = (config.weights_dir / name for name in _WEIGHT_FILENAMES)
        for weight_path in (player_w, ball_w, pitch_w):
            if not weight_path.exists():
                raise FileNotFoundError(
                    f"Model weight not found: {weight_path}. Run download_starter_assets(config) first."
                )

        self._player_model = YOLO(str(player_w))
        self._ball_model = YOLO(str(ball_w))
        self._pitch_model = YOLO(str(pitch_w))

        self._tracker, self._tracker_update_method = _create_bytetrack(
            sv, config.tracker_min_consecutive_frames
        )
        self._prev_ball_xy: np.ndarray | None = None
        self._slicer = self._build_ball_slicer()

    def _build_ball_slicer(self) -> Any:
        sv = self._sv
        slice_wh = (
            (self.config.ball_slice_wh, self.config.ball_slice_wh)
            if isinstance(self.config.ball_slice_wh, int)
            else self.config.ball_slice_wh
        )

        def _slice_callback(patch: np.ndarray) -> Any:
            result = self._ball_model.predict(
                patch,
                conf=self.config.ball_conf,
                device=self.device,
                verbose=False,
            )[0]
            return sv.Detections.from_ultralytics(result)

        kwargs: dict[str, Any] = {"callback": _slice_callback, "slice_wh": slice_wh}
        params = inspect.signature(sv.InferenceSlicer.__init__).parameters
        overlap_enum = getattr(sv, "OverlapFilter", None)
        no_filter = (
            getattr(overlap_enum, "KEEP_ALL", None)
            or getattr(overlap_enum, "NONE", None)
            if overlap_enum is not None
            else None
        )
        if no_filter is not None:
            if "overlap_filter" in params:
                kwargs["overlap_filter"] = no_filter
            elif "overlap_filter_strategy" in params:
                kwargs["overlap_filter_strategy"] = no_filter
        return sv.InferenceSlicer(**kwargs)

    def reset(self) -> None:
        self._tracker, self._tracker_update_method = _create_bytetrack(
            self._sv, self.config.tracker_min_consecutive_frames
        )
        self._prev_ball_xy = None

    def _detect_pitch(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        num_kpts = len(self.config.pitch.vertices())
        result = self._pitch_model.predict(frame_bgr, device=self.device, verbose=False)[0]
        keypoints = getattr(result, "keypoints", None)
        if keypoints is None or keypoints.xy is None or len(keypoints.xy) == 0:
            return (
                np.zeros((num_kpts, 2), dtype=np.float64),
                np.zeros((num_kpts,), dtype=np.float64),
            )

        xy = np.asarray(keypoints.xy[0].cpu().numpy(), dtype=np.float64)
        if xy.ndim != 2 or xy.shape[0] == 0:
            return (
                np.zeros((num_kpts, 2), dtype=np.float64),
                np.zeros((num_kpts,), dtype=np.float64),
            )
        if keypoints.conf is not None and len(keypoints.conf) > 0:
            conf = np.asarray(keypoints.conf[0].cpu().numpy(), dtype=np.float64)
            if conf.shape[0] != xy.shape[0]:
                conf = ((xy[:, 0] > 1.0) & (xy[:, 1] > 1.0)).astype(np.float64)
        else:
            conf = ((xy[:, 0] > 1.0) & (xy[:, 1] > 1.0)).astype(np.float64)
        return xy, conf

    def detect_player_boxes(self, frame_bgr: np.ndarray) -> list[dict[str, Any]]:
        """Run player-only untracked detection for fast Pass 1 jersey sampling."""
        sv = self._sv
        result = self._player_model.predict(
            frame_bgr,
            imgsz=self.config.player_imgsz,
            conf=self.config.player_conf,
            device=self.device,
            verbose=False,
        )[0]
        dets = sv.Detections.from_ultralytics(result)
        if len(dets) == 0 or dets.class_id is None:
            return []

        filtered = dets[dets.class_id == self.config.player_class_id]
        if len(filtered) == 0:
            return []

        confs = filtered.confidence if filtered.confidence is not None else np.ones(len(filtered))
        return [
            {
                "track_id": -1,
                "class_id": int(class_id),
                "bbox": [float(v) for v in bbox],
                "conf": float(conf),
            }
            for bbox, class_id, conf in zip(filtered.xyxy, filtered.class_id, confs)
        ]

    def _detect_people(self, frame_bgr: np.ndarray) -> list[dict[str, Any]]:
        sv = self._sv
        allowed = {
            self.config.goalkeeper_class_id,
            self.config.player_class_id,
            self.config.referee_class_id,
        }
        result = self._player_model.predict(
            frame_bgr,
            imgsz=self.config.player_imgsz,
            conf=self.config.player_conf,
            device=self.device,
            verbose=False,
        )[0]
        dets = sv.Detections.from_ultralytics(result)
        if len(dets) == 0 or dets.class_id is None:
            return []

        keep = np.isin(dets.class_id, list(allowed))
        tracked = getattr(self._tracker, self._tracker_update_method)(dets[keep])
        if len(tracked) == 0 or tracked.tracker_id is None or tracked.class_id is None:
            return []

        output: list[dict[str, Any]] = []
        confs = tracked.confidence if tracked.confidence is not None else np.ones(len(tracked))
        for bbox, track_id, class_id, conf in zip(
            tracked.xyxy, tracked.tracker_id, tracked.class_id, confs
        ):
            if track_id is None or int(track_id) < 0:
                continue
            output.append(
                {
                    "track_id": int(track_id),
                    "class_id": int(class_id),
                    "bbox": [float(v) for v in bbox],
                    "conf": float(conf),
                }
            )
        return output

    def _detect_ball(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        dets = self._slicer(frame_bgr)
        if len(dets) == 0:
            return None
        if dets.class_id is not None:
            dets = dets[dets.class_id == self.config.ball_class_id]
        if len(dets) == 0:
            return None
        dets = dets.with_nms(threshold=self.config.ball_nms_threshold)
        if len(dets) == 0:
            return None

        centers = np.column_stack(
            [
                (dets.xyxy[:, 0] + dets.xyxy[:, 2]) / 2.0,
                (dets.xyxy[:, 1] + dets.xyxy[:, 3]) / 2.0,
            ]
        ).astype(np.float64)

        if self._prev_ball_xy is not None:
            dists = np.linalg.norm(centers - self._prev_ball_xy, axis=1)
            chosen = centers[int(np.argmin(dists))]
        elif dets.confidence is not None and len(dets.confidence) > 0:
            chosen = centers[int(np.argmax(dets.confidence))]
        else:
            chosen = centers[0]

        self._prev_ball_xy = chosen.copy()
        return chosen

    def detect_frame(
        self, frame_idx: int, frame_bgr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], np.ndarray | None]:
        kpts_px, kpts_conf = self._detect_pitch(frame_bgr)
        people = self._detect_people(frame_bgr)
        ball_xy = self._detect_ball(frame_bgr)
        return kpts_px, kpts_conf, people, ball_xy


def _reset_detector(detector: FrameDetectorProtocol) -> None:
    reset_fn = getattr(detector, "reset", None)
    if callable(reset_fn):
        reset_fn()


def _crop_bbox(frame_bgr: np.ndarray, bbox: list[float]) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w, int(round(bbox[0]))))
    y1 = max(0, min(h, int(round(bbox[1]))))
    x2 = max(0, min(w, int(round(bbox[2]))))
    y2 = max(0, min(h, int(round(bbox[3]))))
    if x2 <= x1 or y2 <= y1:
        return np.empty((0, 0, 3), dtype=frame_bgr.dtype)
    return frame_bgr[y1:y2, x1:x2]


def _entity_type_for_class(class_id: int, config: PipelineConfig) -> str | None:
    if class_id == config.player_class_id:
        return "player"
    if class_id == config.goalkeeper_class_id:
        return "goalkeeper"
    if class_id == config.referee_class_id:
        return "referee"
    return None


def _fit_team_classifier(
    video_path: Path,
    config: PipelineConfig,
    detector: FrameDetectorProtocol,
    method: str,
    total_frames: int,
) -> tuple[TeamClassifier | None, tuple[str, str]]:
    player_boxes_fn = getattr(detector, "detect_player_boxes", None)
    use_player_only = callable(player_boxes_fn)
    if not use_player_only:
        _reset_detector(detector)
    stride = 30 if total_frames >= 150 else max(1, total_frames // 5) if total_frames > 0 else 30

    crops: list[np.ndarray] = []
    cap = cv2.VideoCapture(str(video_path))
    try:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % stride == 0:
                if use_player_only:
                    dets = player_boxes_fn(frame)
                else:
                    _, _, dets, _ = detector.detect_frame(frame_idx, frame)
                for det in dets:
                    if int(det["class_id"]) == config.player_class_id:
                        crop = _crop_bbox(frame, det["bbox"])
                        if crop.size > 0:
                            crops.append(crop)
            frame_idx += 1
    finally:
        cap.release()

    if len(crops) < 2:
        return None, NEUTRAL_TEAM_HEX

    if method == "siglip":
        classifier_device = getattr(detector, "device", None) or detect_device()
    else:
        classifier_device = "cpu"
    classifier = TeamClassifier(
        method=method,
        device=classifier_device,
        batch_size=128 if method == "siglip" else 32,
    )
    classifier.fit(crops)
    return classifier, classifier.team_hex_colors()


def _write_qa_video(
    source_video: Path,
    output_video: Path,
    tracks_df: pd.DataFrame,
    events_df: pd.DataFrame,
    fps: float,
    pitch: PitchGeometry,
) -> Path:
    output_video.parent.mkdir(parents=True, exist_ok=True)
    frame_groups = {int(f): grp for f, grp in tracks_df.groupby("frame_idx", sort=False)}
    event_windows = [
        (int(row.start_frame), int(row.end_frame), f"{row.event_type} #{int(row.event_idx)}")
        for row in events_df.itertuples(index=False)
    ]

    cap = cv2.VideoCapture(str(source_video))
    writer: cv2.VideoWriter | None = None
    trail: deque[tuple[float, float]] = deque(maxlen=15)
    try:
        if not cap.isOpened():
            raise ValueError(f"Failed to open source video for QA annotation: {source_video}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid video dimensions ({width}x{height}): {source_video}")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open QA VideoWriter for: {output_video}")

        frame_idx = 0
        empty_frame = tracks_df.iloc[0:0]
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            f_tracks = frame_groups.get(frame_idx, empty_frame)
            ball_rows = f_tracks[f_tracks["entity_type"] == "ball"]
            if not ball_rows.empty:
                bx, by = ball_rows.iloc[0][["px_x", "px_y"]]
                if np.isfinite(bx) and np.isfinite(by):
                    trail.append((float(bx), float(by)))
                else:
                    trail.clear()
            else:
                trail.clear()

            active_label = next(
                (label for start_f, end_f, label in event_windows if start_f <= frame_idx <= end_f),
                None,
            )
            annotated = annotate_qa_frame(
                frame,
                f_tracks,
                list(trail),
                active_event_label=active_label,
                pitch=pitch,
            )
            writer.write(annotated)
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    return output_video


def extract_clip(
    video_path: str | Path,
    config: PipelineConfig,
    detector: FrameDetectorProtocol | None = None,
    team_classifier_method: str | None = None,
    write_qa_video: bool = True,
) -> ClipExtractionSummary:
    """Run two-pass extraction, ball cleanup, event detection, and metadata upsert for one clip."""
    config.ensure_directories()
    video = Path(video_path)
    if not video.exists():
        raise FileNotFoundError(f"Video clip not found: {video}")

    probe = cv2.VideoCapture(str(video))
    try:
        if not probe.isOpened():
            raise ValueError(f"Failed to open video clip: {video}")
        fps = float(probe.get(cv2.CAP_PROP_FPS))
        total_frames = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        probe.release()

    if fps <= 0.0:
        raise ValueError(f"Invalid FPS ({fps}) for video clip: {video}")

    clip_id = video.stem
    clip_t0 = time.monotonic()
    print(
        f"[{clip_id}] Pass 1: sampling jersey pemain ({total_frames} frame)...",
        flush=True,
    )
    active_detector = (
        YoloBroadcastDetector(config, device=detect_device())
        if detector is None
        else detector
    )
    method = team_classifier_method or config.team_classifier_method
    classifier, team_hex = _fit_team_classifier(video, config, active_detector, method, total_frames)
    print(
        f"[{clip_id}] Pass 1 selesai ({time.monotonic() - clip_t0:.1f}s), memulai Pass 2...",
        flush=True,
    )

    # Reset tracker and ball state so Pass 2 starts cleanly from frame 0.
    _reset_detector(active_detector)
    smoother = HomographySmoother(
        alpha=config.homography_smooth_alpha,
        max_hold_frames=config.homography_max_hold_frames,
        max_jump_m=config.homography_max_jump_m,
    )

    rows: list[dict[str, Any]] = []
    # Bucket player crops per (track_id, 2s window) and predict ONCE per clip
    # to avoid running SigLIP + UMAP.transform() on every single video frame.
    bucket_frames = max(1, int(round(fps * 2.0)))
    bucket_best_crop: dict[tuple[Any, ...], tuple[int, np.ndarray]] = {}
    player_row_buckets: list[tuple[int, tuple[Any, ...]]] = []
    valid_h_frames = 0
    num_frames = 0
    pass2_t0 = time.monotonic()

    cap = cv2.VideoCapture(str(video))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx = num_frames
            time_s = frame_idx / fps

            kpts_px, kpts_conf, dets, ball_xy_px = active_detector.detect_frame(frame_idx, frame)
            raw_h = estimate_homography(
                kpts_px,
                config.pitch,
                kpt_conf=kpts_conf,
                min_keypoints=config.min_homography_keypoints,
                min_conf=config.pitch_kpt_conf,
                max_reproj_error_m=config.max_homography_reproj_error_m,
            )
            h_res = smoother.update(raw_h)
            h_valid = bool(h_res.valid and h_res.matrix is not None)
            if h_valid:
                valid_h_frames += 1

            anchors_px: list[tuple[float, float]] = []
            parsed_dets: list[tuple[str, int, float, float, float, list[float]]] = []

            for det in dets:
                entity_type = _entity_type_for_class(int(det["class_id"]), config)
                if entity_type is None:
                    continue
                bbox = det["bbox"]
                anchor_x = (float(bbox[0]) + float(bbox[2])) / 2.0
                anchor_y = float(bbox[3])
                anchors_px.append((anchor_x, anchor_y))
                parsed_dets.append(
                    (entity_type, int(det["track_id"]), anchor_x, anchor_y, float(det["conf"]), bbox)
                )

            has_ball = ball_xy_px is not None and np.all(np.isfinite(ball_xy_px))
            if has_ball:
                bx, by = float(ball_xy_px[0]), float(ball_xy_px[1])
                anchors_px.append((bx, by))
            else:
                bx, by = float("nan"), float("nan")

            if h_valid and anchors_px:
                pts_m, in_bounds = project_points(
                    np.asarray(anchors_px, dtype=np.float64),
                    h_res.matrix,
                    config.pitch,
                    margin_m=config.homography_margin_m,
                )
            else:
                pts_m = np.full((len(anchors_px), 2), np.nan, dtype=np.float64)
                in_bounds = np.zeros(len(anchors_px), dtype=bool)

            for i, (entity_type, track_id, px_x, px_y, conf, bbox) in enumerate(parsed_dets):
                is_ok = bool(h_valid and in_bounds[i])
                row_idx = len(rows)
                rows.append(
                    {
                        "frame_idx": frame_idx,
                        "time_s": time_s,
                        "entity_type": entity_type,
                        "track_id": track_id,
                        "raw_team_id": -1,
                        "x_raw": float(pts_m[i, 0]) if is_ok else float("nan"),
                        "y_raw": float(pts_m[i, 1]) if is_ok else float("nan"),
                        "px_x": px_x,
                        "px_y": px_y,
                        "conf": conf,
                        "homography_valid": is_ok,
                        "is_interpolated": False,
                    }
                )
                if entity_type == "player" and classifier is not None:
                    crop = _crop_bbox(frame, bbox)
                    if crop.size > 0:
                        bkey: tuple[Any, ...] = (
                            ("tid", track_id, frame_idx // bucket_frames)
                            if track_id >= 0
                            else ("row", row_idx)
                        )
                        area = int(crop.shape[0] * crop.shape[1])
                        prev = bucket_best_crop.get(bkey)
                        if prev is None or area > prev[0]:
                            # Copy slice so full video frame buffer can be garbage-collected.
                            bucket_best_crop[bkey] = (area, crop.copy())
                        player_row_buckets.append((row_idx, bkey))

            if has_ball:
                ball_i = len(parsed_dets)
                ball_ok = bool(h_valid and in_bounds[ball_i])
                ball_xm = float(pts_m[ball_i, 0]) if ball_ok else float("nan")
                ball_ym = float(pts_m[ball_i, 1]) if ball_ok else float("nan")
                ball_conf = 1.0
            else:
                ball_ok = False
                ball_xm, ball_ym = float("nan"), float("nan")
                ball_conf = 0.0

            rows.append(
                {
                    "frame_idx": frame_idx,
                    "time_s": time_s,
                    "entity_type": "ball",
                    "track_id": -1,
                    "raw_team_id": -1,
                    "x_raw": ball_xm,
                    "y_raw": ball_ym,
                    "px_x": bx,
                    "px_y": by,
                    "conf": ball_conf,
                    "homography_valid": ball_ok,
                    "is_interpolated": False,
                }
            )
            num_frames += 1
            if num_frames % 100 == 0:
                elapsed_p2 = max(1e-6, time.monotonic() - pass2_t0)
                rate = num_frames / elapsed_p2
                denom = total_frames if total_frames > 0 else "?"
                print(
                    f"[{clip_id}] Pass 2: {num_frames}/{denom} frame ({rate:.1f} fps)",
                    flush=True,
                )
    finally:
        cap.release()

    if classifier is not None and bucket_best_crop:
        bucket_keys = list(bucket_best_crop.keys())
        unique_crops = [bucket_best_crop[k][1] for k in bucket_keys]
        print(
            f"[{clip_id}] Klasifikasi tim batch: {len(unique_crops)} crop unik...",
            flush=True,
        )
        preds = classifier.predict(unique_crops)
        key_to_team = {k: int(p) for k, p in zip(bucket_keys, preds)}
        for row_idx, bkey in player_row_buckets:
            rows[row_idx]["raw_team_id"] = key_to_team[bkey]

    tracks_df = pd.DataFrame(rows, columns=TRACK_COLUMNS)
    ball_mask = tracks_df["entity_type"] == "ball"
    if ball_mask.any():
        ball_idx = tracks_df.index[ball_mask].to_numpy()
        ball_frames = tracks_df.loc[ball_idx, "frame_idx"].to_numpy(dtype=np.int64)
        ball_xy_m = tracks_df.loc[ball_idx, ["x_raw", "y_raw"]].to_numpy(dtype=np.float64)
        cleaned_xy, is_interp, _ = clean_ball_trajectory(
            ball_frames,
            ball_xy_m,
            fps=fps,
            max_speed_mps=config.ball_max_speed_mps,
            max_gap_frames=config.ball_max_gap_frames,
        )
        tracks_df.loc[ball_idx, "x_raw"] = cleaned_xy[:, 0]
        tracks_df.loc[ball_idx, "y_raw"] = cleaned_xy[:, 1]
        tracks_df.loc[ball_idx, "is_interpolated"] = is_interp.astype(bool)
        tracks_df.loc[ball_idx, "homography_valid"] = (
            np.isfinite(cleaned_xy[:, 0]) & np.isfinite(cleaned_xy[:, 1])
        )

    inference = infer_clip_attack_direction(
        tracks_df,
        min_gk_frames=config.min_gk_frames,
        pitch_length_m=config.pitch.length_m,
    )
    tracks_df = assign_goalkeeper_teams(
        tracks_df,
        inference.team_0_attack_dir,
        pitch_length_m=config.pitch.length_m,
    )

    clip_id = video.stem
    events_df = extract_clip_events(tracks_df, clip_id=clip_id, fps=fps, config=config)

    tracks_path = config.tracks_dir / f"{clip_id}_tracks.parquet"
    events_path = config.events_dir / f"{clip_id}_events.csv"
    save_tracks(tracks_df, tracks_path)
    events_df.to_csv(events_path, index=False)

    upsert_clip_metadata(
        config.metadata_path,
        clip_id=clip_id,
        team_hex=team_hex,
        inference=inference,
        overwrite_verified=False,
    )

    qa_video_path: Path | None = None
    if write_qa_video:
        qa_video_path = _write_qa_video(
            video,
            config.videos_dir / f"{clip_id}_annotated.mp4",
            tracks_df,
            events_df,
            fps=fps,
            pitch=config.pitch,
        )

    valid_pct = (100.0 * valid_h_frames / num_frames) if num_frames > 0 else 0.0
    print(
        f"[{clip_id}] Selesai: {num_frames} frame, homografi {valid_pct:.1f}%, "
        f"{len(events_df)} event ({time.monotonic() - clip_t0:.1f}s)",
        flush=True,
    )
    return ClipExtractionSummary(
        clip_id=clip_id,
        status="processed",
        num_frames=num_frames,
        valid_homography_pct=round(valid_pct, 2),
        num_events=len(events_df),
        tracks_path=tracks_path,
        events_path=events_path,
        video_path=qa_video_path,
    )


def _summary_for_skipped_clip(clip_id: str, tracks_path: Path, events_path: Path, qa_path: Path) -> ClipExtractionSummary:
    tracks_df = load_tracks(tracks_path)
    frame_h = tracks_df.groupby("frame_idx")["homography_valid"].any() if not tracks_df.empty else pd.Series(dtype=bool)
    num_frames = int(len(frame_h))
    valid_pct = round(100.0 * float(frame_h.mean()), 2) if num_frames > 0 else 0.0
    num_events = len(pd.read_csv(events_path))
    return ClipExtractionSummary(
        clip_id=clip_id,
        status="skipped",
        num_frames=num_frames,
        valid_homography_pct=valid_pct,
        num_events=num_events,
        tracks_path=tracks_path,
        events_path=events_path,
        video_path=qa_path if qa_path.exists() else None,
    )


def run_batch_extraction(
    config: PipelineConfig,
    force_reprocess: bool = False,
    detector: FrameDetectorProtocol | None = None,
    team_classifier_method: str | None = None,
    write_qa_video: bool = True,
) -> list[ClipExtractionSummary]:
    """Batch-extract all MP4 clips in config.input_clips_dir and render team color swatches."""
    config.ensure_directories()
    summaries: list[ClipExtractionSummary] = []
    active_detector = detector

    clip_paths = sorted(
        (p for p in config.input_clips_dir.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"),
        key=lambda p: p.name.lower(),
    )
    for clip_path in clip_paths:
        clip_id = clip_path.stem
        tracks_path = config.tracks_dir / f"{clip_id}_tracks.parquet"
        events_path = config.events_dir / f"{clip_id}_events.csv"
        qa_path = config.videos_dir / f"{clip_id}_annotated.mp4"

        is_done = (
            tracks_path.exists()
            and tracks_path.stat().st_size > 0
            and events_path.exists()
            and events_path.stat().st_size > 0
        )
        if not force_reprocess and is_done:
            summaries.append(_summary_for_skipped_clip(clip_id, tracks_path, events_path, qa_path))
            continue

        if active_detector is None:
            active_detector = YoloBroadcastDetector(config, device=detect_device())

        summary = extract_clip(
            clip_path,
            config=config,
            detector=active_detector,
            team_classifier_method=team_classifier_method,
            write_qa_video=write_qa_video,
        )
        summaries.append(summary)

    if config.metadata_path.exists():
        meta_df = pd.read_csv(config.metadata_path, dtype=str, keep_default_na=False)
        render_team_swatches(meta_df, config.reports_dir / "clip_team_swatches.png")

    return summaries


def export_filtered_event_highlights(
    normalized_df: pd.DataFrame,
    input_clips_dir: str | Path,
    output_video_path: str | Path,
    max_events: int = 10,
    pad_seconds: float = 1.0,
) -> Path | None:
    """Export a concatenated MP4 highlight reel for filtered normalized events."""
    if normalized_df.empty:
        return None

    clips_dir = Path(input_clips_dir)
    out_path = Path(output_video_path)
    writer: cv2.VideoWriter | None = None
    target_size: tuple[int, int] | None = None
    frames_written = 0

    try:
        for row in normalized_df.head(max_events).itertuples(index=False):
            clip_path = clips_dir / f"{row.clip_id}.mp4"
            if not clip_path.exists():
                continue

            cap = cv2.VideoCapture(str(clip_path))
            try:
                if not cap.isOpened():
                    continue
                fps = float(cap.get(cv2.CAP_PROP_FPS))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                if fps <= 0.0 or total_frames <= 0 or width <= 0 or height <= 0:
                    continue

                if writer is None:
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    target_size = (width, height)
                    writer = cv2.VideoWriter(
                        str(out_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        target_size,
                    )
                    if not writer.isOpened():
                        writer.release()
                        writer = None
                        raise RuntimeError(f"Failed to open highlight VideoWriter for: {out_path}")

                start_f = max(0, int(round((float(row.start_time_s) - pad_seconds) * fps)))
                end_f = min(total_frames - 1, int(round((float(row.end_time_s) + pad_seconds) * fps)))
                dist_val = float(row.dist_to_goal_m)
                angle_val = float(row.pitch_angle_deg)
                dist_str = f"{dist_val:.1f}m" if np.isfinite(dist_val) else "N/A"
                angle_str = f"{angle_val:.0f} deg" if np.isfinite(angle_val) else "N/A"
                label = (
                    f"{row.clip_id} | {row.event_type} | {row.team_label} | "
                    f"dist={dist_str} | angle={angle_str}"
                )

                cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
                for _ in range(start_f, end_f + 1):
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if (frame.shape[1], frame.shape[0]) != target_size:
                        frame = cv2.resize(frame, target_size)
                    cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), (20, 20, 20), -1)
                    cv2.putText(
                        frame,
                        label,
                        (10, 23),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    writer.write(frame)
                    frames_written += 1
            finally:
                cap.release()
    finally:
        if writer is not None:
            writer.release()

    if writer is None or frames_written == 0:
        out_path.unlink(missing_ok=True)
        return None
    return out_path
