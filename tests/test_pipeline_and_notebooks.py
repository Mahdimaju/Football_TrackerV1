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


def test_detect_device_handles_cpu_cuda_and_missing_torch(monkeypatch: pytest.MonkeyPatch) -> None:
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
    ):
        assert token in content, f"README missing token: {token}"
