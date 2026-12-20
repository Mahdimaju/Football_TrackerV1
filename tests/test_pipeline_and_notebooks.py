from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import cv2
import nbformat
import numpy as np
import pandas as pd
import pytest

import football_tracker as ft
from football_tracker import (
    METADATA_COLUMNS,
    NORMALIZED_EVENT_COLUMNS,
    RAW_EVENT_COLUMNS,
    STARTER_CLIPS,
    STARTER_WEIGHTS,
    TRACK_COLUMNS,
    PitchGeometry,
    PipelineConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NB1_PATH = REPO_ROOT / "notebooks" / "01_extract_tracking.ipynb"
NB2_PATH = REPO_ROOT / "notebooks" / "02_directional_analysis.ipynb"
README_PATH = REPO_ROOT / "README.md"


def _make_dummy_video(path: Path, num_frames: int = 30, fps: float = 25.0) -> tuple[int, int]:
    """Create a 640x360 BGR MP4 clip with a green pitch and two colored jersey blocks."""
    width, height = 640, 360
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"

    for idx in range(num_frames):
        frame = np.full((height, width, 3), (40, 120, 40), dtype=np.uint8)
        # Team 0 (red jersey in BGR) on the left-center
        cv2.rectangle(frame, (220, 140), (260, 220), (20, 20, 230), -1)
        # Team 1 (blue jersey in BGR) on the right-center
        cv2.rectangle(frame, (380, 140), (420, 220), (230, 40, 20), -1)
        # Goalkeepers near each goal
        cv2.rectangle(frame, (55, 145), (85, 215), (0, 220, 220), -1)
        cv2.rectangle(frame, (555, 145), (585, 215), (220, 0, 220), -1)
        # Moving white ball
        ball_x = int(240 + (idx / max(1, num_frames - 1)) * 160)
        cv2.circle(frame, (ball_x, 215), 5, (255, 255, 255), -1)
        writer.write(frame)

    writer.release()
    return width, height


class _MockDetector:
    """Deterministic detector matching a simple linear pixel<->pitch homography."""

    def __init__(self, pitch: PitchGeometry, width: int = 640, height: int = 360, include_players: bool = True) -> None:
        self.pitch = pitch
        self.width = width
        self.height = height
        self.include_players = include_players
        self.reset_calls = 0
        self.detect_calls = 0
        # Linear map: x_m in [0, 105] -> px_x in [40, 600]; y_m in [0, 68] -> px_y in [40, 320]
        vertices = pitch.vertices()
        self.kpts_px = np.column_stack(
            [
                40.0 + (vertices[:, 0] / pitch.length_m) * (width - 80.0),
                40.0 + (vertices[:, 1] / pitch.width_m) * (height - 80.0),
            ]
        ).astype(np.float64)
        self.kpts_conf = np.full(len(vertices), 0.95, dtype=np.float64)

    def reset(self) -> None:
        self.reset_calls += 1

    def detect_frame(
        self, frame_idx: int, frame_bgr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, list[dict], np.ndarray | None]:
        self.detect_calls += 1
        dets: list[dict] = []
        if self.include_players:
            dets = [
                {"track_id": 10, "class_id": 2, "bbox": [220.0, 140.0, 260.0, 220.0], "conf": 0.92},
                {"track_id": 20, "class_id": 2, "bbox": [380.0, 140.0, 420.0, 220.0], "conf": 0.91},
                {"track_id": 1, "class_id": 1, "bbox": [55.0, 145.0, 85.0, 215.0], "conf": 0.89},
                {"track_id": 2, "class_id": 1, "bbox": [555.0, 145.0, 585.0, 215.0], "conf": 0.88},
                {"track_id": 99, "class_id": 3, "bbox": [300.0, 80.0, 330.0, 140.0], "conf": 0.85},
            ]
        ball_x = 240.0 + (frame_idx / 29.0) * 160.0
        ball_xy = np.array([ball_x, 215.0], dtype=np.float64)
        return self.kpts_px.copy(), self.kpts_conf.copy(), dets, ball_xy


class _ExplodingDetector:
    def reset(self) -> None:
        raise AssertionError("Detector should not be reset for skipped clips")

    def detect_frame(self, frame_idx: int, frame_bgr: np.ndarray):
        raise AssertionError("Detector should not be called for skipped clips")


def test_package_exports() -> None:
    required = [
        "ClipExtractionSummary",
        "FrameDetectorProtocol",
        "YoloBroadcastDetector",
        "detect_device",
        "download_starter_assets",
        "extract_clip",
        "run_batch_extraction",
        "export_filtered_event_highlights",
        "PipelineConfig",
        "normalize_events_with_metadata",
    ]
    for symbol in required:
        assert hasattr(ft, symbol), f"Missing export: {symbol}"
        assert symbol in ft.__all__, f"Export not listed in __all__: {symbol}"


def test_detect_device_handles_cpu_cuda_and_missing_torch(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import football_tracker.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "_ANNOUNCED_GPU", None)
    assert ft.detect_device(prefer_gpu=False) == "cpu"

    monkeypatch.setitem(sys.modules, "torch", None)
    assert ft.detect_device(prefer_gpu=True) == "cpu"

    cpu_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False, get_device_name=lambda i: "None")
    )
    monkeypatch.setitem(sys.modules, "torch", cpu_torch)
    assert ft.detect_device(prefer_gpu=True) == "cpu"

    gpu_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda i: "Tesla T4")
    )
    monkeypatch.setitem(sys.modules, "torch", gpu_torch)
    assert ft.detect_device(prefer_gpu=True) == "cuda"
    assert ft.detect_device(prefer_gpu=True) == "cuda"
    out = capsys.readouterr().out
    assert out.count("GPU CUDA aktif: Tesla T4") == 1


def test_download_starter_assets_skips_existing_and_defaults_to_four_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = PipelineConfig(drive_root=tmp_path)
    config.ensure_directories()

    weight_names = list(STARTER_WEIGHTS.keys())
    clip_names = list(STARTER_CLIPS.keys())

    # Existing non-empty weight and clip must be skipped; 0-byte file must be re-downloaded.
    (config.weights_dir / weight_names[0]).write_bytes(b"weights-data")
    (config.weights_dir / weight_names[1]).write_bytes(b"")
    (config.input_clips_dir / clip_names[0]).write_bytes(b"video-data")

    calls: list[tuple[str, str]] = []

    def fake_download(*, id: str, output: str, quiet: bool = False) -> str:
        calls.append((id, output))
        Path(output).write_bytes(b"downloaded")
        return output

    monkeypatch.setitem(sys.modules, "gdown", types.SimpleNamespace(download=fake_download))

    with pytest.raises(ValueError, match="Unknown starter clip"):
        ft.download_starter_assets(config, download_clips=True, clip_names=["nonexistent.mp4"])

    assets = ft.download_starter_assets(config, download_clips=True, clip_names=None)
    expected_keys = set(weight_names) | set(clip_names[:4])
    assert set(assets.keys()) == expected_keys
    assert clip_names[4] not in assets

    downloaded_names = {Path(out).name for _, out in calls}
    assert downloaded_names == {weight_names[1], weight_names[2], clip_names[1], clip_names[2], clip_names[3]}

    # Weights-only mode makes no extra calls when weights already exist.
    calls.clear()
    weights_only = ft.download_starter_assets(config, download_clips=False)
    assert set(weights_only.keys()) == set(weight_names)
    assert calls == []

    # Silent empty download raises RuntimeError instead of pretending success.
    empty_cfg = PipelineConfig(drive_root=tmp_path / "empty_dl")
    monkeypatch.setitem(
        sys.modules,
        "gdown",
        types.SimpleNamespace(download=lambda *, id, output, quiet=False: output),
    )
    with pytest.raises(RuntimeError, match="empty|failed"):
        ft.download_starter_assets(empty_cfg, download_clips=False)


def test_run_batch_extraction_end_to_end_skip_and_force_preserves_verified(tmp_path: Path) -> None:
    config = PipelineConfig(drive_root=tmp_path)
    config.ensure_directories()

    clip_id = "demo_clip"
    clip_path = config.input_clips_dir / f"{clip_id}.mp4"
    _make_dummy_video(clip_path, num_frames=30, fps=25.0)

    mock_detector = _MockDetector(config.pitch)
    summaries = ft.run_batch_extraction(
        config,
        force_reprocess=False,
        detector=mock_detector,
        team_classifier_method="hsv",
        write_qa_video=True,
    )

    assert len(summaries) == 1
    s = summaries[0]
    assert s.clip_id == clip_id
    assert s.status == "processed"
    assert s.num_frames == 30
    assert s.valid_homography_pct > 90.0
    assert s.tracks_path.exists() and s.tracks_path.stat().st_size > 0
    assert s.events_path.exists() and s.events_path.stat().st_size > 0
    assert s.video_path is not None and s.video_path.exists()
    assert config.metadata_path.exists()
    assert (config.reports_dir / "clip_team_swatches.png").exists()

    # Pass 1 and Pass 2 both trigger detector.reset()
    assert mock_detector.reset_calls >= 2

    tracks_df = ft.load_tracks(s.tracks_path)
    assert list(tracks_df.columns) == TRACK_COLUMNS
    assert set(tracks_df["entity_type"].unique()) == {"player", "goalkeeper", "referee", "ball"}

    events_df = pd.read_csv(s.events_path)
    assert list(events_df.columns) == RAW_EVENT_COLUMNS

    cap = cv2.VideoCapture(str(s.video_path))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) > 0
    cap.release()

    meta_df = pd.read_csv(config.metadata_path, dtype=str, keep_default_na=False)
    assert list(meta_df.columns) == METADATA_COLUMNS
    assert len(meta_df) == 1

    # Second run skips completed clip without touching detector
    skipped = ft.run_batch_extraction(
        config,
        force_reprocess=False,
        detector=_ExplodingDetector(),
        team_classifier_method="hsv",
        write_qa_video=True,
    )
    assert len(skipped) == 1
    assert skipped[0].status == "skipped"
    assert skipped[0].clip_id == clip_id

    # Mark metadata row as verified_by_user=True; force_reprocess=True must preserve edits
    meta_df.loc[0, "team_0_label"] = "Bayern"
    meta_df.loc[0, "team_0_attack_dir"] = "left_to_right"
    meta_df.loc[0, "verified_by_user"] = "True"
    meta_df.to_csv(config.metadata_path, index=False)

    reprocessed = ft.run_batch_extraction(
        config,
        force_reprocess=True,
        detector=_MockDetector(config.pitch),
        team_classifier_method="hsv",
        write_qa_video=False,
    )
    assert len(reprocessed) == 1
    assert reprocessed[0].status == "processed"

    meta_after = pd.read_csv(config.metadata_path, dtype=str, keep_default_na=False)
    assert meta_after.loc[0, "verified_by_user"] == "True"
    assert meta_after.loc[0, "team_0_label"] == "Bayern"
    assert meta_after.loc[0, "team_0_attack_dir"] == "left_to_right"


def test_extract_clip_handles_few_player_crops_gracefully(tmp_path: Path) -> None:
    config = PipelineConfig(drive_root=tmp_path)
    config.ensure_directories()

    clip_path = config.input_clips_dir / "empty_players.mp4"
    _make_dummy_video(clip_path, num_frames=12, fps=25.0)

    summary = ft.extract_clip(
        clip_path,
        config,
        detector=_MockDetector(config.pitch, include_players=False),
        team_classifier_method="hsv",
        write_qa_video=False,
    )
    assert summary.status == "processed"
    assert summary.num_frames == 12
    meta_df = pd.read_csv(config.metadata_path, dtype=str, keep_default_na=False)
    row = meta_df.loc[meta_df["clip_id"] == "empty_players"].iloc[0]
    assert (row["team_0_hex"], row["team_1_hex"]) == ("#FF1493", "#00BFFF")


def test_export_filtered_event_highlights(tmp_path: Path) -> None:
    empty_df = pd.DataFrame(columns=NORMALIZED_EVENT_COLUMNS)
    assert ft.export_filtered_event_highlights(empty_df, tmp_path, tmp_path / "out.mp4") is None

    row = {col: 0 for col in NORMALIZED_EVENT_COLUMNS}
    row.update(
        {
            "clip_id": "missing_clip",
            "event_type": "pass_completed",
            "team_label": "team_0",
            "start_time_s": 0.2,
            "end_time_s": 0.6,
            "dist_to_goal_m": 22.5,
            "pitch_angle_deg": 15.0,
        }
    )
    df_missing = pd.DataFrame([row])
    assert ft.export_filtered_event_highlights(df_missing, tmp_path, tmp_path / "missing.mp4") is None

    clips_dir = tmp_path / "clips"
    _make_dummy_video(clips_dir / "sample.mp4", num_frames=40, fps=25.0)
    row["clip_id"] = "sample"
    df_valid = pd.DataFrame([row])

    out_path = tmp_path / "highlights" / "demo_highlights.mp4"
    result = ft.export_filtered_event_highlights(df_valid, clips_dir, out_path, max_events=5, pad_seconds=0.2)
    assert result == out_path
    assert out_path.exists() and out_path.stat().st_size > 0

    cap = cv2.VideoCapture(str(out_path))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) > 0
    cap.release()


def _strip_notebook_magics(source: str) -> str:
    kept = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("!") or stripped.startswith("%"):
            kept.append("")
        else:
            kept.append(line)
    return "\n".join(kept)


@pytest.mark.parametrize("nb_path", [NB1_PATH, NB2_PATH])
def test_notebooks_are_valid_gpu_v4_indonesian_notebooks(nb_path: Path) -> None:
    assert nb_path.exists(), f"Missing notebook: {nb_path}"
    nb = nbformat.read(nb_path, as_version=4)

    assert nb.metadata.get("accelerator") == "GPU"
    assert nb.metadata.get("colab", {}).get("gpuType") == "T4"

    md_cells = [c for c in nb.cells if c.cell_type == "markdown"]
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(md_cells) >= 5
    assert len(code_cells) >= 4

    full_text = "\n".join(c.source for c in nb.cells)
    assert "ROBOFLOW_API_KEY" not in full_text

    for idx, cell in enumerate(code_cells):
        cleaned = _strip_notebook_magics(cell.source)
        ast.parse(cleaned, filename=f"{nb_path.name}#cell{idx}")


def test_notebook_contents_cover_required_workflow_steps() -> None:
    nb1 = nbformat.read(NB1_PATH, as_version=4)
    nb1_text = "\n".join(c.source for c in nb1.cells)
    for token in (
        "download_starter_assets",
        "run_batch_extraction",
        "clip_metadata.csv",
        "clip_team_swatches.png",
        "kaggle",
        "FORCE_REPROCESS",
    ):
        assert token in nb1_text, f"Notebook 1 missing token: {token}"

    nb2 = nbformat.read(NB2_PATH, as_version=4)
    nb2_text = "\n".join(c.source for c in nb2.cells)
    for token in (
        "clip_metadata.csv",
        "dtype=str",
        "keep_default_na=False",
        "normalize_events_with_metadata",
        "included_clips",
        "filtered_out_clips",
        "skipped_low_conf_clips",
        "missing_metadata_clips",
        "invalid_metadata_clips",
        "summarize_by_zone",
        "summarize_by_distance_band",
        "plot_event_vector_map",
        "plot_zone_consistency_map",
        "plot_zone_rose_grid",
        "plot_distance_band_roses",
        "export_filtered_event_highlights",
        "INCLUDE_RESTARTS",
        "INCLUDE_UNVERIFIED_LOW_CONF",
        "MIN_QUALITY",
        "ZONE_PRESET",
        "MIN_EVENTS",
        "EVENT_TYPES",
        "GROUP_BY_TEAM",
        "TEAM_FILTER",
    ):
        assert token in nb2_text, f"Notebook 2 missing token: {token}"


def test_indonesian_readme_exists_with_quick_start() -> None:
    assert README_PATH.exists()
    content = README_PATH.read_text(encoding="utf-8")
    for token in (
        "Google Colab",
        "01_extract_tracking.ipynb",
        "02_directional_analysis.ipynb",
        "clip_metadata.csv",
        "Kaggle",
        "pitch_angle_deg",
        "goal_relative_angle_deg",
        "pytest",
        ".MP4",
    ):
        assert token in content, f"README missing token: {token}"


class _PlayerBoxDetector(_MockDetector):
    """Detector exposing untracked Pass 1 player box sampling."""

    def __init__(self, pitch: PitchGeometry) -> None:
        super().__init__(pitch)
        self.player_box_calls = 0

    def detect_player_boxes(self, frame_bgr: np.ndarray) -> list[dict]:
        self.player_box_calls += 1
        return [
            {"track_id": -1, "class_id": 2, "bbox": [220.0, 140.0, 260.0, 220.0], "conf": 0.92},
            {"track_id": -1, "class_id": 2, "bbox": [380.0, 140.0, 420.0, 220.0], "conf": 0.91},
        ]


def test_pass1_uses_detect_player_boxes_and_ball_homography_valid_matches_cleanup(
    tmp_path: Path,
) -> None:
    config = PipelineConfig(drive_root=tmp_path)
    config.ensure_directories()
    clip_path = config.input_clips_dir / "uppercase_clip.MP4"
    _make_dummy_video(clip_path, num_frames=12, fps=25.0)
    (config.input_clips_dir / "notes.txt").write_text("ignore me", encoding="utf-8")

    class _GapAndSpikeDetector(_PlayerBoxDetector):
        def detect_frame(self, frame_idx: int, frame_bgr: np.ndarray):
            kpts, conf, dets, ball_xy = super().detect_frame(frame_idx, frame_bgr)
            if frame_idx in (4, 5):
                # Short 2-frame occlusion -> interpolated -> homography_valid must be True
                return kpts, conf, dets, None
            if frame_idx == 11:
                # Trailing teleport spike inside valid pitch bounds -> rejected, cannot extrapolate -> homography_valid must be False
                return kpts, conf, dets, np.array([590.0, 50.0], dtype=np.float64)
            return kpts, conf, dets, ball_xy

    det = _GapAndSpikeDetector(config.pitch)
    summaries = ft.run_batch_extraction(
        config,
        force_reprocess=False,
        detector=det,
        team_classifier_method="hsv",
        write_qa_video=False,
    )
    assert [s.clip_id for s in summaries] == ["uppercase_clip"]
    # Pass 1 used detect_player_boxes, so detect_frame ran only once per frame in Pass 2.
    assert det.player_box_calls > 0
    assert det.detect_calls == 12

    tracks_df = ft.load_tracks(summaries[0].tracks_path)
    ball_df = tracks_df[tracks_df["entity_type"] == "ball"].set_index("frame_idx")
    for interp_f in (4, 5):
        assert bool(ball_df.loc[interp_f, "is_interpolated"]) is True
        assert bool(ball_df.loc[interp_f, "homography_valid"]) is True
        assert np.isfinite(ball_df.loc[interp_f, "x_raw"])
    assert np.isnan(ball_df.loc[11, "x_raw"])
    assert bool(ball_df.loc[11, "homography_valid"]) is False


def test_qa_video_resets_ball_trail_on_missing_ball(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import football_tracker.pipeline as pipeline_mod

    clip_path = tmp_path / "qa_src.mp4"
    _make_dummy_video(clip_path, num_frames=4, fps=25.0)
    rows = []
    for f, bx in [(0, 100.0), (1, np.nan), (2, 300.0), (3, 310.0)]:
        rows.append(
            {
                "frame_idx": f,
                "time_s": f / 25.0,
                "entity_type": "ball",
                "track_id": -1,
                "raw_team_id": -1,
                "x_raw": 20.0 if np.isfinite(bx) else np.nan,
                "y_raw": 20.0 if np.isfinite(bx) else np.nan,
                "px_x": bx,
                "px_y": 150.0 if np.isfinite(bx) else np.nan,
                "conf": 1.0 if np.isfinite(bx) else 0.0,
                "homography_valid": bool(np.isfinite(bx)),
                "is_interpolated": False,
            }
        )
    tracks_df = pd.DataFrame(rows, columns=TRACK_COLUMNS)
    events_df = pd.DataFrame(columns=RAW_EVENT_COLUMNS)
    seen_trails: list[list[tuple[float, float]]] = []

    def fake_annotate(frame_bgr, frame_tracks_df, ball_trail_px, active_event_label=None, pitch=None):
        seen_trails.append(list(ball_trail_px))
        return frame_bgr

    monkeypatch.setattr(pipeline_mod, "annotate_qa_frame", fake_annotate)
    out = pipeline_mod._write_qa_video(
        clip_path, tmp_path / "qa_out.mp4", tracks_df, events_df, fps=25.0, pitch=PitchGeometry()
    )
    assert out.exists()
    assert seen_trails[0] == [(100.0, 150.0)]
    assert seen_trails[1] == []
    assert seen_trails[2] == [(300.0, 150.0)]
    assert seen_trails[3] == [(300.0, 150.0), (310.0, 150.0)]


def test_export_highlights_resizes_clips_and_formats_nan_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    _make_dummy_video(clips_dir / "c1.mp4", num_frames=20, fps=25.0)
    # Second clip has different resolution (320x180)
    c2_path = clips_dir / "c2.mp4"
    writer = cv2.VideoWriter(str(c2_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (320, 180))
    for _ in range(20):
        writer.write(np.zeros((180, 320, 3), dtype=np.uint8))
    writer.release()

    captured_labels: list[str] = []
    orig_put_text = cv2.putText

    def spy_put_text(img, text, *args, **kwargs):
        captured_labels.append(text)
        return orig_put_text(img, text, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", spy_put_text)

    r1 = {col: 0 for col in NORMALIZED_EVENT_COLUMNS}
    r1.update(
        {
            "clip_id": "c1",
            "event_type": "pass_completed",
            "team_label": "A",
            "start_time_s": 0.1,
            "end_time_s": 0.2,
            "dist_to_goal_m": float("nan"),
            "pitch_angle_deg": float("nan"),
        }
    )
    r2 = dict(r1, clip_id="c2", dist_to_goal_m=18.4, pitch_angle_deg=12.0)
    df = pd.DataFrame([r1, r2])

    out_path = tmp_path / "reel.mp4"
    res = ft.export_filtered_event_highlights(df, clips_dir, out_path, max_events=2, pad_seconds=0.05)
    assert res == out_path
    assert any("N/A" in lbl and "nan" not in lbl.lower() for lbl in captured_labels)
    assert any("18.4m" in lbl for lbl in captured_labels)

    cap = cv2.VideoCapture(str(out_path))
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 640
    assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 360
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) > 0
    cap.release()

    # Zero frames written (event far beyond clip end) deletes empty output file and returns None.
    r_empty = dict(r1, clip_id="c1", start_time_s=99.0, end_time_s=100.0)
    empty_out = tmp_path / "should_not_exist.mp4"
    assert ft.export_filtered_event_highlights(pd.DataFrame([r_empty]), clips_dir, empty_out, pad_seconds=0.0) is None
    assert not empty_out.exists()


def test_yolo_broadcast_detector_mocked_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = PipelineConfig(drive_root=tmp_path)
    config.ensure_directories()
    for name in STARTER_WEIGHTS:
        (config.weights_dir / name).write_bytes(b"pt")

    class _FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float32)

        def __len__(self):
            return len(self._arr)

        def __getitem__(self, idx):
            return _FakeTensor(self._arr[idx])

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    nms_seen: list[float] = []

    class _FakeDetections:
        def __init__(self, xyxy, class_id=None, confidence=None, tracker_id=None):
            self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
            self.class_id = None if class_id is None else np.asarray(class_id)
            self.confidence = None if confidence is None else np.asarray(confidence, dtype=np.float32)
            self.tracker_id = None if tracker_id is None else np.asarray(tracker_id)

        def __len__(self):
            return len(self.xyxy)

        def __getitem__(self, mask):
            return _FakeDetections(
                self.xyxy[mask],
                None if self.class_id is None else self.class_id[mask],
                None if self.confidence is None else self.confidence[mask],
                None if self.tracker_id is None else self.tracker_id[mask],
            )

        def with_nms(self, threshold=0.1):
            nms_seen.append(threshold)
            return self

        @classmethod
        def from_ultralytics(cls, result):
            return result

    tracker_state = {"instances": 0, "next_out": None}

    class _FakeByteTrack:
        def __init__(self, minimum_consecutive_frames=3):
            tracker_state["instances"] += 1

        def update_with_detections(self, dets):
            return tracker_state["next_out"]

    slicer_state = {"kwargs": None, "out": _FakeDetections([])}

    class _FakeSlicer:
        def __init__(self, callback, slice_wh, overlap_filter_strategy=None):
            slicer_state["kwargs"] = {
                "slice_wh": slice_wh,
                "overlap_filter_strategy": overlap_filter_strategy,
            }

        def __call__(self, frame):
            return slicer_state["out"]

    fake_sv = types.SimpleNamespace(
        Detections=_FakeDetections,
        ByteTrack=_FakeByteTrack,
        InferenceSlicer=_FakeSlicer,
        OverlapFilter=types.SimpleNamespace(NONE="none"),
    )

    model_calls = {"pitch": 0, "player": 0, "ball": 0}
    model_outputs = {"pitch": None, "player": None, "ball": _FakeDetections([])}

    class _FakeYOLO:
        def __init__(self, path: str):
            if "pitch" in path:
                self.kind = "pitch"
            elif "player" in path:
                self.kind = "player"
            else:
                self.kind = "ball"

        def predict(self, *args, **kwargs):
            model_calls[self.kind] += 1
            return [model_outputs[self.kind]]

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FakeYOLO))
    monkeypatch.setitem(sys.modules, "supervision", fake_sv)

    det = ft.YoloBroadcastDetector(config, device="cpu")
    assert slicer_state["kwargs"] == {"slice_wh": (640, 640), "overlap_filter_strategy": "none"}

    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    # Empty (1, 0, 2) pitch keypoints with conf=None
    model_outputs["pitch"] = types.SimpleNamespace(
        keypoints=types.SimpleNamespace(xy=_FakeTensor(np.zeros((1, 0, 2))), conf=None)
    )
    kpts, kconf = det._detect_pitch(frame)
    assert kpts.shape == (32, 2) and kconf.shape == (32,)
    assert np.all(kpts == 0) and np.all(kconf == 0)

    # Valid pitch keypoints with conf=None -> 1.0 where x>1 & y>1
    xy_valid = np.full((1, 32, 2), 10.0)
    xy_valid[0, 0] = [0.0, 0.0]
    model_outputs["pitch"] = types.SimpleNamespace(
        keypoints=types.SimpleNamespace(xy=_FakeTensor(xy_valid), conf=None)
    )
    kpts, kconf = det._detect_pitch(frame)
    assert kconf[0] == 0.0 and kconf[1] == 1.0

    # _detect_people guards class_id=None, tracker_id=None, tracker_id=-1, and ball class
    model_outputs["player"] = _FakeDetections(
        [[0, 0, 10, 20], [10, 0, 20, 20], [20, 0, 30, 20]],
        class_id=[0, 2, 2],
        confidence=[0.9, 0.8, 0.7],
    )
    tracker_state["next_out"] = _FakeDetections([[10, 0, 20, 20]], class_id=None, tracker_id=[5])
    assert det._detect_people(frame) == []
    tracker_state["next_out"] = _FakeDetections([[10, 0, 20, 20]], class_id=[2], tracker_id=None)
    assert det._detect_people(frame) == []
    tracker_state["next_out"] = _FakeDetections(
        [[10, 0, 20, 20], [20, 0, 30, 20]],
        class_id=[2, 2],
        confidence=[0.8, 0.7],
        tracker_id=[-1, 7],
    )
    people = det._detect_people(frame)
    assert len(people) == 1 and people[0]["track_id"] == 7

    # detect_player_boxes bypasses pitch, slicer, and ByteTrack
    pitch_before, tracks_before = model_calls["pitch"], tracker_state["instances"]
    model_outputs["player"] = _FakeDetections(
        [[0, 0, 10, 20], [10, 0, 20, 20], [20, 0, 30, 20]],
        class_id=[1, 2, 3],
        confidence=[0.9, 0.85, 0.8],
    )
    boxes = det.detect_player_boxes(frame)
    assert len(boxes) == 1 and boxes[0]["class_id"] == 2 and boxes[0]["track_id"] == -1
    assert model_calls["pitch"] == pitch_before
    assert tracker_state["instances"] == tracks_before

    # _detect_ball filters class_id, calls with_nms, tracks nearest centroid, and reset clears state
    slicer_state["out"] = _FakeDetections(
        [[90, 90, 110, 110], [290, 90, 310, 110], [150, 90, 170, 110]],
        class_id=[2, 0, 0],
        confidence=[0.99, 0.9, 0.6],
    )
    b1 = det._detect_ball(frame)
    assert np.allclose(b1, [300.0, 100.0])  # highest conf among ball class_id==0
    assert nms_seen == [config.ball_nms_threshold]

    slicer_state["out"] = _FakeDetections(
        [[90, 90, 110, 110], [285, 90, 305, 110]],
        class_id=[0, 0],
        confidence=[0.95, 0.5],
    )
    b2 = det._detect_ball(frame)
    assert np.allclose(b2, [295.0, 100.0])  # nearest centroid to previous (300, 100)

    det.reset()
    assert tracker_state["instances"] == tracks_before + 1
    b3 = det._detect_ball(frame)
    assert np.allclose(b3, [100.0, 100.0])  # after reset, highest conf wins again


def test_notebook_review_fixes_and_nb2_group_by_team_plots(tmp_path: Path) -> None:
    nb1 = nbformat.read(NB1_PATH, as_version=4)
    nb1_text = "\n".join(c.source for c in nb1.cells)
    assert "opencv-python-headless" not in nb1_text
    assert "trackers" in nb1_text
    assert "rglob" in nb1_text
    assert ".lower() == '.mp4'" in nb1_text or '.lower() == ".mp4"' in nb1_text

    nb2 = nbformat.read(NB2_PATH, as_version=4)
    nb2_text = "\n".join(c.source for c in nb2.cells)
    for token in ("REPO_URL", "pip install", "umap-learn>=0.5.7", "git", "clone"):
        assert token in nb2_text, f"Notebook 2 missing standalone setup token: {token}"

    # Verify NB2 plotting cell handles GROUP_BY_TEAM=True with multiple teams without crashing
    cfg = PipelineConfig(drive_root=tmp_path)
    cfg.ensure_directories()
    rows = []
    for team, x0 in [("A", 30.0), ("B", 60.0)]:
        for _ in range(6):
            rows.append(
                {
                    "team_label": team,
                    "event_type": "pass_completed",
                    "x_start": x0,
                    "y_start": 34.0,
                    "x_end": x0 + 12.0,
                    "y_end": 34.0,
                    "dist_to_goal_m": 105.0 - x0,
                    "event_length_m": 12.0,
                    "pitch_angle_deg": 0.0,
                    "goal_relative_angle_deg": 0.0,
                    "goal_relative_folded_deg": 0.0,
                }
            )
    norm_df = pd.DataFrame(rows)
    zs = ft.summarize_by_zone(norm_df, preset="6x3", min_events=5, group_by_team=True, pitch=cfg.pitch)
    ds = ft.summarize_by_distance_band(norm_df, min_events=5, group_by_team=True)

    plot_cell_src = next(c.source for c in nb2.cells if c.cell_type == "code" and "plot_zone_consistency_map" in c.source)
    ns = {
        "ft": ft,
        "config": cfg,
        "normalized_df": norm_df,
        "zone_summary_df": zs,
        "dist_summary_df": ds,
        "GROUP_BY_TEAM": True,
        "TEAM_FILTER": None,
        "ZONE_PRESET": "6x3",
        "MIN_EVENTS": 5,
    }
    # Stub IPython.display.Image/display so headless test executes the exact NB2 cell
    fake_ipython = types.SimpleNamespace(display=types.SimpleNamespace(Image=lambda filename: filename, display=lambda x: None))
    orig_ipython = sys.modules.get("IPython")
    orig_ipython_display = sys.modules.get("IPython.display")
    sys.modules["IPython"] = fake_ipython
    sys.modules["IPython.display"] = fake_ipython.display
    try:
        exec(compile(plot_cell_src, "nb2_plot_cell", "exec"), ns)
    finally:
        if orig_ipython is None:
            sys.modules.pop("IPython", None)
        else:
            sys.modules["IPython"] = orig_ipython
        if orig_ipython_display is None:
            sys.modules.pop("IPython.display", None)
        else:
            sys.modules["IPython.display"] = orig_ipython_display

    for name in (
        "01_event_vector_map.png",
        "02_zone_consistency_map.png",
        "03_zone_rose_grid.png",
        "04_distance_band_roses.png",
    ):
        assert (cfg.reports_dir / name).exists()

    # Also verify default GROUP_BY_TEAM=False with multi-team normalized_df succeeds
    ns["GROUP_BY_TEAM"] = False
    ns["zone_summary_df"] = ft.summarize_by_zone(norm_df, preset="6x3", min_events=5, group_by_team=False, pitch=cfg.pitch)
    ns["dist_summary_df"] = ft.summarize_by_distance_band(norm_df, min_events=5, group_by_team=False)
    try:
        sys.modules["IPython"] = fake_ipython
        sys.modules["IPython.display"] = fake_ipython.display
        exec(compile(plot_cell_src, "nb2_plot_cell_pooled", "exec"), ns)
    finally:
        if orig_ipython is None:
            sys.modules.pop("IPython", None)
        else:
            sys.modules["IPython"] = orig_ipython
        if orig_ipython_display is None:
            sys.modules.pop("IPython.display", None)
        else:
            sys.modules["IPython.display"] = orig_ipython_display


def test_yolo_broadcast_detector_supervision_031_trackers_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """supervision >= 0.31 removes sv.ByteTrack and renames OverlapFilter.NONE -> KEEP_ALL."""
    config = PipelineConfig(drive_root=tmp_path)
    config.ensure_directories()
    for name in STARTER_WEIGHTS:
        (config.weights_dir / name).write_bytes(b"pt")

    class _FakeDetections:
        def __init__(self, xyxy, class_id=None, confidence=None, tracker_id=None):
            self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
            self.class_id = None if class_id is None else np.asarray(class_id)
            self.confidence = None if confidence is None else np.asarray(confidence, dtype=np.float32)
            self.tracker_id = None if tracker_id is None else np.asarray(tracker_id)

        def __len__(self):
            return len(self.xyxy)

        def __getitem__(self, mask):
            return _FakeDetections(
                self.xyxy[mask],
                None if self.class_id is None else self.class_id[mask],
                None if self.confidence is None else self.confidence[mask],
                None if self.tracker_id is None else self.tracker_id[mask],
            )

        @classmethod
        def from_ultralytics(cls, result):
            return result

    slicer_seen: dict = {}

    class _FakeSlicer:
        def __init__(self, callback, slice_wh, overlap_filter=None):
            slicer_seen["overlap_filter"] = overlap_filter

        def __call__(self, frame):
            return _FakeDetections([])

    tracker_calls: list[str] = []

    class _FakeByteTrackTracker:
        def __init__(self, minimum_consecutive_frames=3):
            tracker_calls.append(f"init:{minimum_consecutive_frames}")

        def update(self, dets):
            tracker_calls.append("update")
            return _FakeDetections(
                [[10, 0, 20, 20], [20, 0, 30, 20]],
                class_id=[2, 2],
                confidence=[0.8, 0.9],
                tracker_id=[-1, 42],
            )

    class _FakeYOLO:
        def __init__(self, path: str):
            pass

        def predict(self, *args, **kwargs):
            return [
                _FakeDetections(
                    [[10, 0, 20, 20], [20, 0, 30, 20]],
                    class_id=[2, 2],
                    confidence=[0.8, 0.9],
                )
            ]

    # supervision >= 0.31: NO ByteTrack attribute, OverlapFilter.KEEP_ALL instead of NONE
    fake_sv = types.SimpleNamespace(
        Detections=_FakeDetections,
        InferenceSlicer=_FakeSlicer,
        OverlapFilter=types.SimpleNamespace(KEEP_ALL="keep_all"),
    )
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FakeYOLO))
    monkeypatch.setitem(sys.modules, "supervision", fake_sv)
    monkeypatch.setitem(
        sys.modules,
        "trackers",
        types.SimpleNamespace(ByteTrackTracker=_FakeByteTrackTracker),
    )

    det = ft.YoloBroadcastDetector(config, device="cpu")
    assert slicer_seen["overlap_filter"] == "keep_all"
    people = det._detect_people(np.zeros((100, 100, 3), dtype=np.uint8))
    assert len(people) == 1 and people[0]["track_id"] == 42
    det.reset()
    assert tracker_calls == [
        f"init:{config.tracker_min_consecutive_frames}",
        "update",
        f"init:{config.tracker_min_consecutive_frames}",
    ]

    # Clear ImportError message when trackers package is missing under supervision >= 0.31
    monkeypatch.setitem(sys.modules, "trackers", None)
    with pytest.raises(ImportError, match="trackers"):
        ft.YoloBroadcastDetector(config, device="cpu")


def test_extract_clip_batches_team_predict_once_per_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import football_tracker.pipeline as pipeline_mod

    config = PipelineConfig(drive_root=tmp_path)
    config.ensure_directories()
    clip_path = config.input_clips_dir / "batch_pred.mp4"
    _make_dummy_video(clip_path, num_frames=12, fps=25.0)

    predict_calls: list[int] = []
    orig_predict = pipeline_mod.TeamClassifier.predict

    def spy_predict(self, crops_bgr):
        predict_calls.append(len(crops_bgr))
        return orig_predict(self, crops_bgr)

    monkeypatch.setattr(pipeline_mod.TeamClassifier, "predict", spy_predict)
    det = _PlayerBoxDetector(config.pitch)
    summary = ft.extract_clip(
        clip_path, config, detector=det, team_classifier_method="hsv", write_qa_video=False
    )
    assert len(predict_calls) == 1
    assert predict_calls[0] == 2  # 2 tracked outfield players in one 2s bucket
    tracks_df = ft.load_tracks(summary.tracks_path)
    player_teams = tracks_df[tracks_df["entity_type"] == "player"]["raw_team_id"].unique()
    assert set(player_teams).issubset({0, 1}) and len(player_teams) == 2
