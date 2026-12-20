# Football Tracker & Directional Consistency Analysis Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a modular Python package and two GPU-enabled Google Colab notebooks that track football players and the ball with pre-trained YOLO models, map detections to 2D FIFA pitch coordinates (`105m x 68m`), extract open-play vs. restart passes and shots, and quantify directional consistency by pitch zone and distance to goal.

**Architecture:** Core tracking, homography gating, team clustering, event extraction, metadata re-normalization, circular directional statistics, and visualizations live in `src/football_tracker/`. Heavy GPU video inference runs in `notebooks/01_extract_tracking.ipynb` (persisting raw per-clip tracks, events, QA videos, jersey swatches, and `clip_metadata.csv` to Google Drive), while `notebooks/02_directional_analysis.ipynb` (also GPU-enabled) applies attack-direction normalization, team label merges, restart filtering, directional consistency analytics, charts, and filtered event clip exports without re-running YOLO.

**Tech Stack:** Python 3.10+, Ultralytics YOLO (`.pt` weights from `roboflow/sports`), Supervision (`ByteTrack`, `InferenceSlicer`), OpenCV, NumPy, Pandas, PyArrow, SciPy, scikit-learn, Matplotlib, Transformers (SigLIP) + UMAP on Colab GPU, `gdown`, `nbformat`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-20-football-tracker-directional-analysis-design.md`

## Global Constraints

- Both `notebooks/01_extract_tracking.ipynb` and `notebooks/02_directional_analysis.ipynb` must be configured for Google Colab GPU (`"accelerator": "GPU"`) with automatic CUDA device detection; local CPU tests must run without requiring PyTorch, Ultralytics, or a GPU.
- Use open/free Ultralytics `.pt` weights (`football-player-detection.pt`, `football-ball-detection.pt`, `football-pitch-detection.pt`; classes `0=ball, 1=goalkeeper, 2=player, 3=referee`) and starter Bundesliga clips from `roboflow/sports` via `gdown` with zero paid API keys.
- Standard 2D pitch coordinates are `105.0m` length (`x ∈ [0, 105]`) × `68.0m` width (`y ∈ [0, 68]`), using Roboflow's exact 32-keypoint index order (`0..31`).
- Notebook 1 persists RAW un-mirrored pitch coordinates and per-clip `raw_team_id ∈ {0, 1}` plus `clip_metadata.csv`; Notebook 2 performs attack-direction mirroring (`left → right` toward `(105.0, 34.0)`) and `team_label` joins so user metadata edits never require re-running GPU extraction.
- Default Drive layout: `/content/drive/MyDrive/FootballTracker/{weights,input_clips,outputs/{clip_metadata.csv,tracks,events,videos,reports}}`.
- Notebook markdown explanations, chart titles/legends, and `README.md` are written in Indonesian; Python code, module/function names, and CSV/Parquet column names use standard English.
- No training/fine-tuning YOLO from scratch, no cross-clip individual player Re-ID/OCR, no fine-grained near/far-post shot placement, and no external non-YOLO event datasets.

## Review Focus

1. **Re-running Notebook 1 preserves user edits in `clip_metadata.csv`:** Re-running batch extraction after adding new clips must never overwrite rows where `verified_by_user == True` or custom `team_0_label` / `team_1_label` values were set. *(Pinned in Task 5)*
2. **Collinear or inverted pitch keypoints:** Frames with `>= 4` detected keypoints lying on a single line or producing a reflected/exploding homography must be rejected (`homography_valid = False`) rather than emitting NaN or off-pitch coordinates. *(Pinned in Task 1)*
3. **Empty or fully filtered event tables in Notebook 2:** When all clips are filtered out (e.g., all `low` confidence unverified, or only throw-ins when `INCLUDE_RESTARTS = False`), summary functions and plotting functions must return empty typed DataFrames and clean placeholder figures without raising `KeyError` or `ZeroDivisionError`. *(Pinned in Tasks 6 & 7)*
4. **Circular wraparound at `±180°` and wing-folded symmetry:** Backward passes at `+175°` and `-175°` must produce circular mean `±180°` with `R > 0.99` (never `0°`), and symmetric left-wing (`y=5m`) and right-wing (`y=63m`) inward cutbacks at equal distance from goal must yield identical `goal_relative_folded_deg` and `R ≈ 1.0`. *(Pinned in Tasks 5 & 6)*
5. **Long ball occlusions and zero-player close-up frames:** Ball outages longer than the `10`-frame interpolation cap must break trajectories cleanly rather than fabricating a fake cross-gap pass, and close-up frames missing one team or all players must not crash team assignment or event extraction. *(Pinned in Tasks 2 & 4)*

---

## File Structure

| Path | Responsibility |
|---|---|
| `pyproject.toml` | Package definition (`football-tracker`), lightweight core deps, `[colab]` GPU extra, `[dev]` test deps, `pytest` config |
| `requirements-colab.txt` | Ready-to-install Colab GPU pip requirements |
| `src/football_tracker/__init__.py` | Top-level package exports |
| `src/football_tracker/config.py` | FIFA `105m x 68m` 32-keypoint `PitchGeometry`, `PipelineConfig`, Drive path helpers, verified `roboflow/sports` asset manifest |
| `src/football_tracker/homography.py` | Validated per-frame RANSAC homography estimation, geometric quality gating, temporal smoothing (`HomographySmoother`), pixel-to-pitch projection |
| `src/football_tracker/trajectory.py` | Ball physical-speed outlier rejection (`> 40 m/s`), `<= 10`-frame gap interpolation, velocity calculation, Parquet/CSV track I/O |
| `src/football_tracker/team.py` | GPU SigLIP+UMAP+KMeans and fallback torso HSV/Lab `TeamClassifier`, jersey hex extraction, non-circular `infer_clip_attack_direction` |
| `src/football_tracker/events.py` | Possession/release state machine (`extract_clip_events`), `pass_completed`/`pass_incomplete`/`shot`/`unresolved` & dead-ball restart classification |
| `src/football_tracker/metadata.py` | User-edit-safe `clip_metadata.csv` upsert, swatch sheet rendering, Notebook 2 normalization + dual angle frames (`pitch_angle_deg`, `goal_relative_angle_deg`, `goal_relative_folded_deg`) |
| `src/football_tracker/analytics.py` | `6x3`/`3x3` zone binning, distance-to-goal binning, circular directional consistency metrics (`R`, `H_norm`, 8-sector shares, reliability flag), summary tables |
| `src/football_tracker/visualization.py` | 2D pitch renderer, event vector map, zone consistency heatmap, zone & distance-band polar rose charts, OpenCV QA frame/radar annotator |
| `src/football_tracker/pipeline.py` | Asset downloader, CUDA detection, single-clip & checkpointed batch GPU extraction (`extract_clip`, `run_batch_extraction`) |
| `notebooks/01_extract_tracking.ipynb` | Colab GPU extraction notebook (Indonesian docs, Drive checkpointing, optional Kaggle DFL batch download cell) |
| `notebooks/02_directional_analysis.ipynb` | Colab GPU analysis notebook (Indonesian docs, toggles, normalization audit, charts, reports, filtered clip exporter) |
| `README.md` | Indonesian project overview, Colab GPU quick-start, batch scaling, and `clip_metadata.csv` review guide |
| `tests/test_*.py` | Deterministic CPU unit tests covering every module and notebook structure |

---

### Task 1: Project Scaffolding, Pitch Configuration & Validated Homography

**Files:**
- Create: `pyproject.toml`
- Create: `requirements-colab.txt`
- Create: `src/football_tracker/__init__.py`
- Create: `src/football_tracker/config.py`
- Create: `src/football_tracker/homography.py`
- Test: `tests/test_config_and_homography.py`

**Interfaces:**
- Consumes: none (foundation module)
- Produces:
  - `PitchGeometry` dataclass (`length_m=105.0`, `width_m=68.0`, `.vertices() -> np.ndarray` shape `(32, 2)` in exact Roboflow order `0..31`, `.edges() -> list[tuple[int, int]]`)
  - `PipelineConfig` dataclass (class IDs `ball_class_id=0`, `goalkeeper_class_id=1`, `player_class_id=2`, `referee_class_id=3`; homography, ball, event, restart, and analytics thresholds; path properties `drive_root`, `weights_dir`, `input_clips_dir`, `outputs_dir`, `tracks_dir`, `events_dir`, `videos_dir`, `reports_dir`, `metadata_path`)
  - `STARTER_WEIGHTS: dict[str, str]` and `STARTER_CLIPS: dict[str, str]` (verified Google Drive IDs from `roboflow/sports/examples/soccer/setup.sh`)
  - `HomographyResult` dataclass (`matrix: np.ndarray | None`, `valid: bool`, `num_keypoints: int`, `reproj_error_m: float`, `reason: str`)
  - `estimate_homography(pixel_kpts: np.ndarray, pitch: PitchGeometry, kpt_conf: np.ndarray | None = None, min_keypoints: int = 4, min_conf: float = 0.5, max_reproj_error_m: float = 2.0) -> HomographyResult`
  - `project_points(points_px: np.ndarray, matrix: np.ndarray, pitch: PitchGeometry, margin_m: float = 5.0) -> tuple[np.ndarray, np.ndarray]` (returns `(points_m, in_bounds_mask)`)
  - `HomographySmoother(alpha: float = 0.25, max_hold_frames: int = 12)` with `.update(result: HomographyResult) -> HomographyResult`

- [ ] **Step 1: Initialize git repo, packaging files (`pyproject.toml`, `requirements-colab.txt`), and install local dev dependencies**

Initialize git if `.git` does not exist. Create `pyproject.toml` using `src/` layout with lightweight core deps (`numpy`, `pandas`, `scipy`, `matplotlib`, `opencv-python-headless`, `scikit-learn`, `pyarrow`, `gdown`), `[colab]` extra (`ultralytics>=8.3.0`, `supervision>=0.25.0`, `transformers>=4.40.0`, `umap-learn>=0.5.6`, `tqdm>=4.66.0`), and `[dev]` extra (`pytest>=8.0.0`, `nbformat>=5.10.0`). Create `requirements-colab.txt`. Run `pip install -e ".[dev]"` and verify `pytest --version`.

- [ ] **Step 2: Write failing tests in `tests/test_config_and_homography.py`**

```python
import numpy as np
from football_tracker.config import PitchGeometry, PipelineConfig, STARTER_CLIPS, STARTER_WEIGHTS
from football_tracker.homography import HomographySmoother, estimate_homography, project_points

def test_pitch_geometry_has_32_fifa_vertices_in_roboflow_order():
    pitch = PitchGeometry()
    verts = pitch.vertices()
    assert verts.shape == (32, 2)
    assert np.allclose(verts[0], [0.0, 0.0])         # #1 top-left corner
    assert np.allclose(verts[8], [11.0, 34.0])       # #9 left penalty spot
    assert np.allclose(verts[13], [52.5, 0.0])       # #14 halfway top
    assert np.allclose(verts[21], [94.0, 34.0])      # #22 right penalty spot
    assert np.allclose(verts[29], [105.0, 68.0])     # #30 bottom-right corner
    assert np.allclose(verts[30], [52.5 - 9.15, 34.0])  # #31 center circle left
    assert np.allclose(verts[31], [52.5 + 9.15, 34.0])  # #32 center circle right

def test_starter_assets_include_three_weights_and_starter_clips():
    assert set(STARTER_WEIGHTS) == {
        "football-ball-detection.pt",
        "football-player-detection.pt",
        "football-pitch-detection.pt",
    }
    assert len(STARTER_CLIPS) >= 4
    cfg = PipelineConfig(drive_root="/tmp/ft")
    assert cfg.player_class_id == 2 and cfg.ball_class_id == 0

def test_homography_recovers_known_perspective_and_projects_points():
    pitch = PitchGeometry()
    verts = pitch.vertices()
    # Known synthetic perspective mapping pitch -> 1280x720 image
    H_true = np.array([[10.0, 0.5, 100.0], [0.0, 8.0, 80.0], [0.0, 0.001, 1.0]])
    hom = np.hstack([verts, np.ones((32, 1))]) @ H_true.T
    px = hom[:, :2] / hom[:, 2:3]
    res = estimate_homography(px, pitch)
    assert res.valid is True
    assert res.num_keypoints == 32
    assert res.reproj_error_m < 0.1
    projected, in_bounds = project_points(px[:5], res.matrix, pitch)
    assert np.all(in_bounds)
    assert np.allclose(projected, verts[:5], atol=0.1)

def test_homography_rejects_collinear_and_inverted_keypoints():
    pitch = PitchGeometry()
    # Review Focus #2: 6 keypoints all on x=0 left goal line (collinear)
    px_collinear = np.zeros((32, 2))
    for idx in range(6):
        px_collinear[idx] = [100.0, 50.0 + idx * 80.0]
    res_col = estimate_homography(px_collinear, pitch)
    assert res_col.valid is False
    # Inverted orientation (mirror x in image)
    verts = pitch.vertices()
    px_inv = np.column_stack([1200.0 - verts[:, 0] * 10.0, 50.0 + verts[:, 1] * 8.0])
    res_inv = estimate_homography(px_inv, pitch)
    assert res_inv.valid is False

def test_homography_smoother_holds_short_outage_and_expires_long_outage():
    pitch = PitchGeometry()
    verts = pitch.vertices()
    px = np.column_stack([100.0 + verts[:, 0] * 10.0, 50.0 + verts[:, 1] * 8.0])
    valid_res = estimate_homography(px, pitch)
    bad_res = estimate_homography(np.zeros((32, 2)), pitch)
    smoother = HomographySmoother(alpha=0.5, max_hold_frames=2)
    assert smoother.update(valid_res).valid is True
    assert smoother.update(bad_res).valid is True   # held frame 1
    assert smoother.update(bad_res).valid is True   # held frame 2
    assert smoother.update(bad_res).valid is False  # expired on frame 3
```

- [ ] **Step 3: Run tests to verify failure**

Run: `pytest tests/test_config_and_homography.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'football_tracker'`

- [ ] **Step 4: Implement `config.py`, `homography.py`, and `__init__.py`**

In `src/football_tracker/config.py`: define `PitchGeometry` with FIFA dimensions (`105.0m x 68.0m`, penalty box `16.5m x 40.32m`, goal box `5.5m x 18.32m`, centre circle `9.15m`, penalty spot `11.0m`) and `.vertices()` in Roboflow's exact 32-keypoint order (`#1..#32`), `PipelineConfig` with all spec defaults, and `STARTER_WEIGHTS` / `STARTER_CLIPS` with verified Google Drive IDs from `roboflow/sports/examples/soccer/setup.sh`.
In `src/football_tracker/homography.py`: filter undetected keypoints (`(x > 1) & (y > 1)` and `conf >= min_conf`), verify non-collinearity of both source and target points (2D covariance rank / singular value ratio check), fit `cv2.findHomography(..., cv2.RANSAC, 5.0)`, verify positive orientation Jacobian (`det(J) > 0` at pitch center), verify median reprojection error in meters `<= max_reproj_error_m`, and implement `project_points` + `HomographySmoother` (normalized EMA blending on `H / H[2, 2]` with `max_hold_frames` hold expiry).

- [ ] **Step 5: Run tests to verify pass**

Run: `pytest tests/test_config_and_homography.py -v`
Expected: 5 PASSED

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml requirements-colab.txt src/football_tracker/__init__.py src/football_tracker/config.py src/football_tracker/homography.py tests/test_config_and_homography.py
git commit -m "feat: scaffold package, FIFA 32-keypoint pitch config, and validated homography"
```

---

### Task 2: Ball Trajectory Cleaning & Frame-Level Track Persistence

**Files:**
- Create: `src/football_tracker/trajectory.py`
- Test: `tests/test_trajectory.py`

**Interfaces:**
- Consumes: `PipelineConfig` from `config.py`
- Produces:
  - `clean_ball_trajectory(frames: np.ndarray, ball_xy_m: np.ndarray, fps: float, max_speed_mps: float = 40.0, max_gap_frames: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]` (returns `(cleaned_xy_m, is_interpolated_mask, speed_mps)` with `NaN` across unbridged gaps)
  - `TRACK_COLUMNS: list[str]` (`["frame_idx", "time_s", "entity_type", "track_id", "raw_team_id", "x_raw", "y_raw", "px_x", "px_y", "conf", "homography_valid", "is_interpolated"]`)
  - `save_tracks(tracks_df: pd.DataFrame, path: str | Path) -> Path` and `load_tracks(path: str | Path) -> pd.DataFrame` (Parquet with schema validation)

- [ ] **Step 1: Write failing tests in `tests/test_trajectory.py`**

```python
import numpy as np
import pandas as pd
from football_tracker.trajectory import TRACK_COLUMNS, clean_ball_trajectory, load_tracks, save_tracks

def test_ball_cleaner_rejects_teleport_outlier_and_interpolates_short_gap():
    fps = 25.0
    frames = np.arange(15)
    # Moving smoothly at 10 m/s (0.4 m/frame) along x
    xy = np.column_stack([20.0 + frames * 0.4, np.full(15, 34.0)])
    xy[5] = [90.0, 10.0]          # impossible teleport (> 40 m/s)
    xy[8:11] = np.nan             # 3-frame short gap (<= 10)
    cleaned, interp_mask, speed = clean_ball_trajectory(frames, xy, fps=fps)
    assert np.allclose(cleaned[5], [22.0, 34.0], atol=0.1)
    assert bool(interp_mask[5]) is True
    assert np.all(interp_mask[8:11])
    assert np.allclose(cleaned[9], [23.6, 34.0], atol=0.1)
    assert np.allclose(speed[1:14], 10.0, atol=1.0)

def test_ball_cleaner_does_not_interpolate_long_gaps():
    # Review Focus #5: gap > 10 frames stays NaN so no fake pass bridges outage
    frames = np.arange(30)
    xy = np.column_stack([20.0 + frames * 0.5, np.full(30, 34.0)])
    xy[5:20] = np.nan  # 15-frame gap > max_gap_frames=10
    cleaned, interp_mask, speed = clean_ball_trajectory(frames, xy, fps=25.0, max_gap_frames=10)
    assert np.all(np.isnan(cleaned[5:20]))
    assert not np.any(interp_mask[5:20])
    assert np.all(np.isnan(speed[5:21]))

def test_save_and_load_tracks_parquet_roundtrip(tmp_path):
    df = pd.DataFrame([{
        "frame_idx": 0, "time_s": 0.0, "entity_type": "ball", "track_id": -1,
        "raw_team_id": -1, "x_raw": 52.5, "y_raw": 34.0, "px_x": 640.0, "px_y": 360.0,
        "conf": 0.85, "homography_valid": True, "is_interpolated": False,
    }])
    out = save_tracks(df, tmp_path / "sample_tracks.parquet")
    loaded = load_tracks(out)
    assert list(loaded.columns) == TRACK_COLUMNS
    assert len(loaded) == 1
    assert loaded.loc[0, "x_raw"] == 52.5
```

- [ ] **Step 2: Run tests to verify failure**

Run: `pytest tests/test_trajectory.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'football_tracker.trajectory'`

- [ ] **Step 3: Implement `src/football_tracker/trajectory.py`**

Implement `clean_ball_trajectory` (iterative outlier pass comparing implied velocity against last accepted valid position so single-frame spikes exceeding `max_speed_mps` become `NaN`, followed by linear interpolation ONLY across interior contiguous `NaN` runs of length `<= max_gap_frames`, plus finite-difference `speed_mps` computed strictly within contiguous valid segments) and `save_tracks` / `load_tracks` enforcing `TRACK_COLUMNS`.

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest tests/test_trajectory.py -v`
Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/football_tracker/trajectory.py tests/test_trajectory.py
git commit -m "feat: add ball trajectory outlier cleaning, bounded gap interpolation, and track I/O"
```

---

### Task 3: Team Jersey Classification & Non-Circular Attack-Direction Inference

**Files:**
- Create: `src/football_tracker/team.py`
- Test: `tests/test_team.py`

**Interfaces:**
- Consumes: `TRACK_COLUMNS` from `trajectory.py`
- Produces:
  - `TeamClassifier(method: str = "siglip", device: str = "cuda", random_state: int = 42)` with `.fit(crops_bgr: list[np.ndarray]) -> TeamClassifier`, `.predict(crops_bgr: list[np.ndarray]) -> np.ndarray`, `.team_hex_colors() -> tuple[str, str]` (supports `"siglip"` GPU embeddings + UMAP + KMeans with lazy `torch`/`transformers`/`umap` import, and `"hsv"` fast torso Lab/HSV KMeans with green-pitch pixel masking for CPU tests & lightweight fallback)
  - `AttackDirectionInference` dataclass (`team_0_attack_dir: str`, `direction_confidence: str`, `direction_reason: str`)
  - `infer_clip_attack_direction(tracks_df: pd.DataFrame, min_gk_frames: int = 5) -> AttackDirectionInference`
  - `assign_goalkeeper_teams(tracks_df: pd.DataFrame, team_0_attack_dir: str) -> pd.DataFrame` (assigns GK `raw_team_id` strictly from which goal end they defend—left goal `< 30m` belongs to `left_to_right` team, right goal `> 75m` belongs to `right_to_left` team—after `infer_clip_attack_direction`, avoiding circularity)

- [ ] **Step 1: Write failing tests in `tests/test_team.py`**

```python
import numpy as np
import pandas as pd
from football_tracker.team import TeamClassifier, assign_goalkeeper_teams, infer_clip_attack_direction

def _jersey_crop(bgr_color: tuple[int, int, int]) -> np.ndarray:
    img = np.full((80, 40, 3), (40, 140, 40), dtype=np.uint8)  # green pitch bg
    img[15:55, 8:32] = bgr_color                               # torso jersey
    return img

def test_hsv_team_classifier_separates_red_and_blue_jerseys_and_exports_hex():
    red_crops = [_jersey_crop((20, 20, 210)) for _ in range(8)]
    blue_crops = [_jersey_crop((210, 40, 20)) for _ in range(8)]
    clf = TeamClassifier(method="hsv", device="cpu").fit(red_crops + blue_crops)
    preds = clf.predict(red_crops[:3] + blue_crops[:3])
    assert len(set(preds[:3])) == 1
    assert len(set(preds[3:])) == 1
    assert preds[0] != preds[3]
    hex0, hex1 = clf.team_hex_colors()
    assert hex0.startswith("#") and len(hex0) == 7
    assert hex1.startswith("#") and len(hex1) == 7 and hex0 != hex1

def test_infer_attack_direction_high_confidence_from_gk_and_backline():
    rows = []
    for f in range(10):
        # GK near left goal (x=6), Team 0 backline closer to left (x=18..35), Team 1 higher (x=45..70)
        rows.append({"frame_idx": f, "time_s": f / 25.0, "entity_type": "goalkeeper", "track_id": 99, "raw_team_id": -1, "x_raw": 6.0, "y_raw": 34.0, "homography_valid": True})
        for i, x in enumerate([18.0, 22.0, 30.0, 35.0]):
            rows.append({"frame_idx": f, "time_s": f / 25.0, "entity_type": "player", "track_id": i, "raw_team_id": 0, "x_raw": x, "y_raw": 20.0 + i * 8, "homography_valid": True})
        for i, x in enumerate([45.0, 52.0, 60.0, 70.0]):
            rows.append({"frame_idx": f, "time_s": f / 25.0, "entity_type": "player", "track_id": 10 + i, "raw_team_id": 1, "x_raw": x, "y_raw": 20.0 + i * 8, "homography_valid": True})
    df = pd.DataFrame(rows)
    res = infer_clip_attack_direction(df, min_gk_frames=5)
    assert res.team_0_attack_dir == "left_to_right"
    assert res.direction_confidence == "high"
    assert res.direction_reason == "gk_and_backline"
    updated = assign_goalkeeper_teams(df, res.team_0_attack_dir)
    assert (updated.loc[updated["entity_type"] == "goalkeeper", "raw_team_id"] == 0).all()

def test_infer_attack_direction_midfield_clip_without_gk_returns_low_confidence():
    rows = []
    for f in range(15):
        rows.append({"frame_idx": f, "time_s": f / 25.0, "entity_type": "player", "track_id": 1, "raw_team_id": 0, "x_raw": 42.0 + f * 0.2, "y_raw": 30.0, "homography_valid": True})
        rows.append({"frame_idx": f, "time_s": f / 25.0, "entity_type": "player", "track_id": 2, "raw_team_id": 1, "x_raw": 62.0 + f * 0.2, "y_raw": 38.0, "homography_valid": True})
        rows.append({"frame_idx": f, "time_s": f / 25.0, "entity_type": "ball", "track_id": -1, "raw_team_id": -1, "x_raw": 43.0 + f * 0.5, "y_raw": 30.0, "homography_valid": True})
    res = infer_clip_attack_direction(pd.DataFrame(rows), min_gk_frames=5)
    assert res.direction_confidence == "low"
    assert res.direction_reason == "midfield_heuristic"
    assert res.team_0_attack_dir in {"left_to_right", "right_to_left"}
```

- [ ] **Step 2: Run tests to verify failure**

Run: `pytest tests/test_team.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'football_tracker.team'`

- [ ] **Step 3: Implement `src/football_tracker/team.py`**

Implement `TeamClassifier`:
- Extract upper-torso crop (`y ∈ [15%, 60%]`, `x ∈ [20%, 80%]`), mask green grass pixels in HSV (`H ∈ [35, 85]`, `S > 40`, `V > 40`) to compute representative median RGB hex per cluster.
- When `method == "siglip"`, lazily load `google/siglip-base-patch16-224` on `device` (`cuda` in Colab) + UMAP (`n_components=3`) + `KMeans(n_clusters=2)`. When `method == "hsv"`, compute masked torso Lab/HSV mean features + `KMeans(n_clusters=2)`. Handle `< 2` crops safely without crashing.
Implement non-circular `infer_clip_attack_direction`:
- Filter `homography_valid == True`; check outfield players (`entity_type == "player"`) only for team backlines (15th percentile `x` on left end, 85th percentile `x` on right end).
- Primary cue (`gk_and_backline`, `high` confidence): if GK sightings near left goal (`x < 20m`) or right goal (`x > 85m`) occur on `>= min_gk_frames`, pair that GK end with the outfield team whose backline is closer to that goal line.
- Fallback (`midfield_heuristic`, `low` confidence): compare mean outfield `x` ordering + net ball `dx` during proximity to each team.
Implement `assign_goalkeeper_teams` using resolved `team_0_attack_dir`.

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest tests/test_team.py -v`
Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/football_tracker/team.py tests/test_team.py
git commit -m "feat: add GPU/HSV team jersey classifier and non-circular attack-direction inference"
```

---

### Task 4: Pass, Shot & Dead-Ball Restart Event Extractor

**Files:**
- Create: `src/football_tracker/events.py`
- Test: `tests/test_events.py`

**Interfaces:**
- Consumes: `PipelineConfig` from `config.py`, `TRACK_COLUMNS` from `trajectory.py`
- Produces:
  - `RAW_EVENT_COLUMNS: list[str]` (`["clip_id", "event_idx", "event_type", "play_context", "is_restart", "raw_team_id", "passer_track_id", "receiver_track_id", "start_frame", "end_frame", "start_time_s", "end_time_s", "x_start_raw", "y_start_raw", "x_end_raw", "y_end_raw", "nearest_opponent_m", "ball_peak_speed_mps", "interpolated_ratio", "quality_flag"]`)
  - `extract_clip_events(tracks_df: pd.DataFrame, clip_id: str, fps: float, config: PipelineConfig | None = None) -> pd.DataFrame`

- [ ] **Step 1: Write failing tests in `tests/test_events.py`**

```python
import numpy as np
import pandas as pd
from football_tracker.events import RAW_EVENT_COLUMNS, extract_clip_events

def _build_synthetic_clip(ball_xy, players_spec, fps=25.0):
    """players_spec: list of (track_id, entity_type, team_id, x, y)"""
    rows = []
    for f, (bx, by) in enumerate(ball_xy):
        rows.append({
            "frame_idx": f, "time_s": f / fps, "entity_type": "ball",
            "track_id": -1, "raw_team_id": -1, "x_raw": bx, "y_raw": by,
            "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False,
        })
        for tid, etype, team, px, py in players_spec:
            rows.append({
                "frame_idx": f, "time_s": f / fps, "entity_type": etype,
                "track_id": tid, "raw_team_id": team, "x_raw": px, "y_raw": py,
                "px_x": 0.0, "px_y": 0.0, "conf": 0.9, "homography_valid": True, "is_interpolated": False,
            })
    return pd.DataFrame(rows)

def test_extracts_open_play_completed_pass_and_nearest_opponent():
    # Frames 0-4: carrier at (50, 34); frames 5-19: ball flies to teammate at (65, 24); frames 20-25: teammate holds
    ball = [(50.0, 34.0)] * 5 + [
        (50.0 + (i + 1) * 1.0, 34.0 - (i + 1) * (10.0 / 15.0)) for i in range(15)
    ] + [(65.0, 24.0)] * 6
    players = [
        (1, "player", 0, 50.0, 34.0),   # passer
        (2, "player", 0, 65.0, 24.0),   # teammate receiver
        (3, "player", 1, 54.0, 34.0),   # opponent 4.0m away at release
    ]
    events = extract_clip_events(_build_synthetic_clip(ball, players), clip_id="c1", fps=25.0)
    assert list(events.columns) == RAW_EVENT_COLUMNS
    assert len(events) == 1
    ev = events.iloc[0]
    assert ev["event_type"] == "pass_completed"
    assert ev["play_context"] == "open_play"
    assert bool(ev["is_restart"]) is False
    assert ev["raw_team_id"] == 0
    assert np.isclose(ev["nearest_opponent_m"], 4.0, atol=0.5)
    assert ev["quality_flag"] == "high"

def test_extracts_shot_entering_goal_mouth():
    # Release from (86, 34) toward right goal mouth (104, 35) at high speed
    ball = [(86.0, 34.0)] * 5 + [
        (86.0 + (i + 1) * 1.2, 34.0 + (i + 1) * (1.0 / 15.0)) for i in range(15)
    ] + [(104.0, 35.0)] * 4
    players = [
        (1, "player", 0, 86.0, 34.0),
        (9, "goalkeeper", 1, 103.5, 35.0),
    ]
    events = extract_clip_events(_build_synthetic_clip(ball, players), clip_id="c2", fps=25.0)
    assert len(events) == 1
    assert events.iloc[0]["event_type"] == "shot"
    assert events.iloc[0]["play_context"] == "open_play"

def test_tags_touchline_throw_in_as_restart():
    # 15 frames stationary on touchline y=1.0m (>= 0.5s dwell), then thrown inward to (52, 12)
    ball = [(50.0, 1.0)] * 16 + [
        (50.0 + (i + 1) * 0.2, 1.0 + (i + 1) * 1.1) for i in range(10)
    ] + [(52.0, 12.0)] * 5
    players = [(1, "player", 0, 50.0, 1.0), (2, "player", 0, 52.0, 12.0)]
    events = extract_clip_events(_build_synthetic_clip(ball, players), clip_id="c3", fps=25.0)
    assert len(events) == 1
    assert events.iloc[0]["play_context"] == "restart_throw_in"
    assert bool(events.iloc[0]["is_restart"]) is True

def test_events_do_not_bridge_long_ball_outage():
    # Review Focus #5: 18 NaN ball frames between possessions produce unresolved/no fake pass
    ball = [(30.0, 34.0)] * 5 + [(np.nan, np.nan)] * 18 + [(70.0, 34.0)] * 6
    players = [(1, "player", 0, 30.0, 34.0), (2, "player", 0, 70.0, 34.0)]
    events = extract_clip_events(_build_synthetic_clip(ball, players), clip_id="c4", fps=25.0)
    assert not ((events["event_type"] == "pass_completed") & (events["quality_flag"] == "high")).any()
```

- [ ] **Step 2: Run tests to verify failure**

Run: `pytest tests/test_events.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'football_tracker.events'`

- [ ] **Step 3: Implement `src/football_tracker/events.py`**

Implement the possession/release state machine in `extract_clip_events`:
- Per valid frame, identify the nearest player/GK (`entity_type in {"player", "goalkeeper"}`, `raw_team_id in {0, 1}`) within `possession_radius_m = 2.5`; confirm possession after `min_possession_frames = 3` consecutive frames.
- Detect ball release when ball separates beyond `possession_radius_m` (or speed spikes `>= 5.0 m/s` away from possessor).
- Track ball flight across contiguous valid frames (stopping cleanly as `unresolved` with `quality_flag = "low"` if ball becomes `NaN` for `> 5` frames before reception).
- Classify outcome: `shot` (released within `<= 40.0m` of either goal mouth AND ball enters/projects into goal corridor `x <= 5m` or `x >= 100m`, `y ∈ [24m, 44m]` moving toward that goal line, or saved by opposing GK in goal area), `pass_completed` (`travel >= 3.0m`, received by same-team different track ID), `pass_incomplete` (`travel >= 3.0m`, received by opponent or exits touchline), else `unresolved`.
- Classify `play_context` (`restart_throw_in`, `restart_corner`, `restart_goal_kick`, `restart_other`, `open_play`) and `is_restart` using the exact spec thresholds (`<= 2.5m` touchline, `<= 4.0m` corner, 6-yard goal box `x <= 6` or `x >= 99` & `y ∈ [24, 44]`, stationary dwell `speed < 1.0 m/s` for `>= 0.5s` or `>= 1.5s` inside pitch, or preceding ball-track gap `>= 1.0s`).
- Record `nearest_opponent_m` at release (`NaN` if no opposing player visible on that frame — Review Focus #5) and `quality_flag = "high"` when `interpolated_ratio <= 0.4` and outcome is not `unresolved`, else `"low"`.

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest tests/test_events.py -v`
Expected: 4 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/football_tracker/events.py tests/test_events.py
git commit -m "feat: add pass, shot, and dead-ball restart kinematic event extractor"
```

---

### Task 5: `clip_metadata.csv` Persistence, Swatches & Dual-Frame Normalization

**Files:**
- Create: `src/football_tracker/metadata.py`
- Test: `tests/test_metadata.py`

**Interfaces:**
- Consumes: `PitchGeometry` from `config.py`, `RAW_EVENT_COLUMNS` from `events.py`, `AttackDirectionInference` from `team.py`
- Produces:
  - `METADATA_COLUMNS: list[str]` (`["clip_id", "team_0_hex", "team_1_hex", "team_0_label", "team_1_label", "team_0_attack_dir", "direction_confidence", "direction_reason", "verified_by_user"]`)
  - `upsert_clip_metadata(metadata_path: str | Path, clip_id: str, team_hex: tuple[str, str], inference: AttackDirectionInference, overwrite_verified: bool = False) -> pd.DataFrame`
  - `render_team_swatches(metadata_df: pd.DataFrame, output_path: str | Path) -> Path`
  - `NORMALIZED_EVENT_COLUMNS: list[str]` (adds `team_label`, `attack_dir`, `direction_confidence`, `verified_by_user`, `x_start`, `y_start`, `x_end`, `y_end`, `dist_to_goal_m`, `event_length_m`, `pitch_angle_deg`, `goal_relative_angle_deg`, `goal_relative_folded_deg`)
  - `normalize_events_with_metadata(raw_events_df: pd.DataFrame, metadata_df: pd.DataFrame, pitch: PitchGeometry | None = None, include_unverified_low_conf: bool = False, include_restarts: bool = False, min_quality: str = "high") -> tuple[pd.DataFrame, dict[str, list[str]]]` (returns `(normalized_df, audit_report)` where `audit_report` lists `included_clips`, `skipped_low_conf_clips`, `missing_metadata_clips`)

- [ ] **Step 1: Write failing tests in `tests/test_metadata.py`**

```python
import numpy as np
import pandas as pd
from football_tracker.metadata import (
    METADATA_COLUMNS,
    normalize_events_with_metadata,
    render_team_swatches,
    upsert_clip_metadata,
)
from football_tracker.team import AttackDirectionInference

def test_upsert_preserves_user_verified_rows_and_custom_labels(tmp_path):
    # Review Focus #1: re-running Notebook 1 never clobbers verified user edits
    meta_path = tmp_path / "clip_metadata.csv"
    inf1 = AttackDirectionInference("left_to_right", "low", "midfield_heuristic")
    df = upsert_clip_metadata(meta_path, "clip_a", ("#FF0000", "#0000FF"), inf1)
    assert list(df.columns) == METADATA_COLUMNS
    # User edits clip_a in Drive CSV
    df.loc[df["clip_id"] == "clip_a", "team_0_label"] = "Bayern"
    df.loc[df["clip_id"] == "clip_a", "team_0_attack_dir"] = "right_to_left"
    df.loc[df["clip_id"] == "clip_a", "verified_by_user"] = True
    df.to_csv(meta_path, index=False)
    # Notebook 1 re-runs clip_a and adds clip_b
    updated = upsert_clip_metadata(meta_path, "clip_a", ("#EE0000", "#0000EE"), inf1)
    updated = upsert_clip_metadata(meta_path, "clip_b", ("#FFFFFF", "#111111"), AttackDirectionInference("left_to_right", "high", "gk_and_backline"))
    row_a = updated[updated["clip_id"] == "clip_a"].iloc[0]
    assert row_a["team_0_label"] == "Bayern"
    assert row_a["team_0_attack_dir"] == "right_to_left"
    assert bool(row_a["verified_by_user"]) is True
    assert len(updated) == 2

def test_normalize_mirrors_right_to_left_and_filters_low_conf_and_restarts():
    meta = pd.DataFrame([
        {"clip_id": "c1", "team_0_hex": "#FF0000", "team_1_hex": "#0000FF", "team_0_label": "Bayern", "team_1_label": "BVB", "team_0_attack_dir": "right_to_left", "direction_confidence": "high", "direction_reason": "gk_and_backline", "verified_by_user": False},
        {"clip_id": "c2", "team_0_hex": "#FFFFFF", "team_1_hex": "#000000", "team_0_label": "c2_team_0", "team_1_label": "c2_team_1", "team_0_attack_dir": "left_to_right", "direction_confidence": "low", "direction_reason": "midfield_heuristic", "verified_by_user": False},
    ])
    raw = pd.DataFrame([
        {"clip_id": "c1", "event_idx": 0, "event_type": "pass_completed", "play_context": "open_play", "is_restart": False, "raw_team_id": 0, "passer_track_id": 1, "receiver_track_id": 2, "start_frame": 10, "end_frame": 25, "start_time_s": 0.4, "end_time_s": 1.0, "x_start_raw": 25.0, "y_start_raw": 34.0, "x_end_raw": 15.0, "y_end_raw": 34.0, "nearest_opponent_m": 3.0, "ball_peak_speed_mps": 15.0, "interpolated_ratio": 0.0, "quality_flag": "high"},
        {"clip_id": "c1", "event_idx": 1, "event_type": "pass_completed", "play_context": "restart_throw_in", "is_restart": True, "raw_team_id": 0, "passer_track_id": 1, "receiver_track_id": 2, "start_frame": 30, "end_frame": 40, "start_time_s": 1.2, "end_time_s": 1.6, "x_start_raw": 50.0, "y_start_raw": 1.0, "x_end_raw": 50.0, "y_end_raw": 10.0, "nearest_opponent_m": 4.0, "ball_peak_speed_mps": 12.0, "interpolated_ratio": 0.0, "quality_flag": "high"},
        {"clip_id": "c2", "event_idx": 0, "event_type": "pass_completed", "play_context": "open_play", "is_restart": False, "raw_team_id": 0, "passer_track_id": 1, "receiver_track_id": 2, "start_frame": 10, "end_frame": 25, "start_time_s": 0.4, "end_time_s": 1.0, "x_start_raw": 50.0, "y_start_raw": 34.0, "x_end_raw": 60.0, "y_end_raw": 34.0, "nearest_opponent_m": 5.0, "ball_peak_speed_mps": 14.0, "interpolated_ratio": 0.0, "quality_flag": "high"},
    ])
    norm, audit = normalize_events_with_metadata(raw, meta)
    assert len(norm) == 1
    assert audit["skipped_low_conf_clips"] == ["c2"]
    row = norm.iloc[0]
    assert row["team_label"] == "Bayern"
    # Mirrored from (25, 34) -> (15, 34) to (80, 34) -> (90, 34)
    assert np.isclose(row["x_start"], 80.0) and np.isclose(row["x_end"], 90.0)
    assert np.isclose(row["dist_to_goal_m"], 25.0)
    assert np.isclose(row["pitch_angle_deg"], 0.0, atol=1e-6)

def test_wing_folded_angle_aligns_symmetric_cutbacks(tmp_path):
    # Review Focus #4: left wing (85, 10) -> (90, 25) and right wing (85, 58) -> (90, 43) are symmetric inward passes
    meta = pd.DataFrame([
        {"clip_id": "c1", "team_0_hex": "#FF0000", "team_1_hex": "#0000FF", "team_0_label": "T0", "team_1_label": "T1", "team_0_attack_dir": "left_to_right", "direction_confidence": "high", "direction_reason": "gk_and_backline", "verified_by_user": True},
    ])
    raw = pd.DataFrame([
        {"clip_id": "c1", "event_idx": 0, "event_type": "pass_completed", "play_context": "open_play", "is_restart": False, "raw_team_id": 0, "passer_track_id": 1, "receiver_track_id": 2, "start_frame": 1, "end_frame": 10, "start_time_s": 0.0, "end_time_s": 0.4, "x_start_raw": 85.0, "y_start_raw": 10.0, "x_end_raw": 90.0, "y_end_raw": 25.0, "nearest_opponent_m": 3.0, "ball_peak_speed_mps": 15.0, "interpolated_ratio": 0.0, "quality_flag": "high"},
        {"clip_id": "c1", "event_idx": 1, "event_type": "pass_completed", "play_context": "open_play", "is_restart": False, "raw_team_id": 0, "passer_track_id": 3, "receiver_track_id": 4, "start_frame": 11, "end_frame": 20, "start_time_s": 0.5, "end_time_s": 0.9, "x_start_raw": 85.0, "y_start_raw": 58.0, "x_end_raw": 90.0, "y_end_raw": 43.0, "nearest_opponent_m": 3.0, "ball_peak_speed_mps": 15.0, "interpolated_ratio": 0.0, "quality_flag": "high"},
    ])
    norm, _ = normalize_events_with_metadata(raw, meta)
    assert np.isclose(norm.iloc[0]["goal_relative_folded_deg"], norm.iloc[1]["goal_relative_folded_deg"], atol=1e-6)
    assert norm.iloc[0]["goal_relative_folded_deg"] > 0.0  # inward toward center
    swatch_file = render_team_swatches(meta, tmp_path / "swatches.png")
    assert swatch_file.exists() and swatch_file.stat().st_size > 0
```

- [ ] **Step 2: Run tests to verify failure**

Run: `pytest tests/test_metadata.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'football_tracker.metadata'`

- [ ] **Step 3: Implement `src/football_tracker/metadata.py`**

Implement:
- `upsert_clip_metadata`: loads existing CSV if present, preserves existing rows where `verified_by_user == True` (unless `overwrite_verified=True`) and preserves non-default `team_0_label`/`team_1_label`, defaults unedited labels to `<clip_id>_team_0` / `<clip_id>_team_1`, writes CSV atomically.
- `render_team_swatches`: saves a compact Matplotlib PNG grid showing each `clip_id`, `team_0_hex` & `team_1_hex` color patches, inferred attack arrow, and confidence tag (`high`/`low`) with Indonesian caption.
- `normalize_events_with_metadata`: computes team-specific attack direction (`team_1` is always opposite of `team_0_attack_dir`), filters unverified `low` clips (unless `include_unverified_low_conf=True`), filters `is_restart` (unless `include_restarts=True`), filters quality, mirrors `right_to_left` coordinates (`x = 105 - x_raw`, `y = 68 - y_raw`), and computes:
  - `pitch_angle_deg = degrees(atan2(-(y_end - y_start), x_end - x_start))` (`0°` = `+x`, `+90°` = toward top/left touchline `y=0`, `-90°` = toward bottom/right touchline `y=68`).
  - `goal_relative_angle_deg`: signed angle from goal vector `g = (105 - x_start, 34 - y_start)` to displacement `d = (x_end - x_start, y_end - y_start)` computed via `degrees(atan2(gx * dy - gy * dx, gx * dx + gy * dy))` in `(-180°, 180°]` (`0°` = straight at goal).
  - `goal_relative_folded_deg`: equals `-goal_relative_angle_deg` when `y_start > 34.0` else `goal_relative_angle_deg`, so positive (`+`) always means **further inward toward pitch center** and negative (`-`) always means **wider toward the near touchline** on both wings.

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest tests/test_metadata.py -v`
Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/football_tracker/metadata.py tests/test_metadata.py
git commit -m "feat: add clip_metadata upsert, swatch preview, and dual-frame event normalization"
```

---

### Task 6: Directional Consistency Circular Statistics & Zone/Distance Aggregation

**Files:**
- Create: `src/football_tracker/analytics.py`
- Test: `tests/test_analytics.py`

**Interfaces:**
- Consumes: `PitchGeometry` from `config.py`, `NORMALIZED_EVENT_COLUMNS` from `metadata.py`
- Produces:
  - `ZONE_SECTOR_LABELS: list[str]` (`["Forward", "Forward-Left", "Left", "Back-Left", "Backward", "Back-Right", "Right", "Forward-Right"]`)
  - `DISTANCE_SECTOR_LABELS: list[str]` (`["Toward Goal", "Goal-Inside", "Inside/Center", "Back-Inside", "Away from Goal", "Back-Outside", "Outside/Wide", "Goal-Outside"]`)
  - `DISTANCE_BAND_EDGES: list[float]` (`[0.0, 15.0, 25.0, 35.0, 50.0, float("inf")]`) & `DISTANCE_BAND_LABELS: list[str]` (`["0-15m", "15-25m", "25-35m", "35-50m", "50m+"]`)
  - `assign_pitch_zones(df: pd.DataFrame, preset: str = "6x3", pitch: PitchGeometry | None = None) -> pd.DataFrame` (adds `zone_col`, `zone_row`, `zone_id`)
  - `assign_distance_bands(df: pd.DataFrame) -> pd.DataFrame` (adds `distance_band`)
  - `compute_directional_consistency(angles_deg: np.ndarray, event_types: np.ndarray | None = None, sector_labels: list[str] = ZONE_SECTOR_LABELS, min_events: int = 5) -> dict` (returns `n_events`, `shot_share_pct`, `mean_angle_deg`, `resultant_length_r`, `normalized_entropy`, `dominant_direction`, `dominant_share_pct`, `sector_counts`, `consistency_label`, `reliability_flag`)
  - `summarize_by_zone(normalized_df: pd.DataFrame, preset: str = "6x3", min_events: int = 5, group_by_team: bool = False) -> pd.DataFrame`
  - `summarize_by_distance_band(normalized_df: pd.DataFrame, min_events: int = 5, group_by_team: bool = False) -> pd.DataFrame`

- [ ] **Step 1: Write failing tests in `tests/test_analytics.py`**

```python
import numpy as np
import pandas as pd
from football_tracker.analytics import (
    DISTANCE_SECTOR_LABELS,
    compute_directional_consistency,
    summarize_by_distance_band,
    summarize_by_zone,
)
from football_tracker.metadata import NORMALIZED_EVENT_COLUMNS

def test_circular_stats_handle_180_degree_wraparound():
    # Review Focus #4: +175° and -175° average to ±180° (Backward), NOT 0° (Forward)
    angles = np.array([175.0, -175.0, 178.0, -178.0, 180.0])
    stats = compute_directional_consistency(angles, min_events=5)
    assert abs(abs(stats["mean_angle_deg"]) - 180.0) < 1.0
    assert stats["resultant_length_r"] > 0.99
    assert stats["dominant_direction"] == "Backward"
    assert stats["consistency_label"] == "High"
    assert stats["reliability_flag"] == "reliable"

def test_uniform_8_directions_yield_low_r_and_high_entropy():
    angles = np.array([0.0, 45.0, 90.0, 135.0, 180.0, -135.0, -90.0, -45.0])
    stats = compute_directional_consistency(angles, min_events=5)
    assert stats["resultant_length_r"] < 0.05
    assert np.isclose(stats["normalized_entropy"], 1.0, atol=1e-6)
    assert stats["consistency_label"] == "Low"

def test_low_sample_flag_and_shot_share_in_distance_summary():
    df = pd.DataFrame([
        {"x_start": 88.0, "y_start": 34.0, "dist_to_goal_m": 17.0, "pitch_angle_deg": 0.0, "goal_relative_folded_deg": 5.0, "event_type": "shot", "team_label": "T0"},
        {"x_start": 88.0, "y_start": 34.0, "dist_to_goal_m": 17.0, "pitch_angle_deg": 10.0, "goal_relative_folded_deg": 8.0, "event_type": "pass_completed", "team_label": "T0"},
    ])
    dist_tbl = summarize_by_distance_band(df, min_events=5)
    row = dist_tbl[dist_tbl["distance_band"] == "15-25m"].iloc[0]
    assert row["n_events"] == 2
    assert row["reliability_flag"] == "low_sample"
    assert np.isclose(row["shot_share_pct"], 50.0)
    assert row["dominant_direction"] == DISTANCE_SECTOR_LABELS[0]  # Toward Goal

def test_summarize_empty_events_returns_typed_schema():
    # Review Focus #3: empty filtered DataFrame does not crash
    empty = pd.DataFrame(columns=NORMALIZED_EVENT_COLUMNS)
    z_tbl = summarize_by_zone(empty, preset="6x3", min_events=5)
    d_tbl = summarize_by_distance_band(empty, min_events=5)
    assert len(z_tbl) == 0 and "resultant_length_r" in z_tbl.columns
    assert len(d_tbl) == 0 and "distance_band" in d_tbl.columns
```

- [ ] **Step 2: Run tests to verify failure**

Run: `pytest tests/test_analytics.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'football_tracker.analytics'`

- [ ] **Step 3: Implement `src/football_tracker/analytics.py`**

Implement:
- `assign_pitch_zones`: supports `"6x3"` (6 length bins `17.5m` × 3 width corridors) and `"3x3"` (3 length bins `35.0m` × 3 width corridors), clamping out-of-edge coordinates to `[0, length_m]` / `[0, width_m]`, naming `zone_id` cleanly (e.g., `Z_C0_R0` .. `Z_C5_R2`).
- `compute_directional_consistency`: circular mean via `atan2(mean(sin θ), mean(cos θ))`, `R = hypot(mean(cos θ), mean(sin θ))`, 8-sector bucketing centered on multiples of `45°` (`[-22.5°, +22.5°)` = sector 0, counter-clockwise), normalized Shannon entropy `H / log(8)`, consistency categories (`R >= 0.70 -> "High"`, `R >= 0.40 -> "Moderate"`, else `"Low"`), `reliability_flag` (`"reliable"` if `n >= min_events` else `"low_sample"`).
- `summarize_by_zone` (using `pitch_angle_deg` + `ZONE_SECTOR_LABELS`) and `summarize_by_distance_band` (using `goal_relative_folded_deg` + `DISTANCE_SECTOR_LABELS`), gracefully returning empty schema-valid DataFrames when input is empty.

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest tests/test_analytics.py -v`
Expected: 4 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/football_tracker/analytics.py tests/test_analytics.py
git commit -m "feat: add directional consistency circular statistics and zone/distance summaries"
```

---

### Task 7: 2D Pitch Maps, Polar Rose Charts & Annotated QA Video Renderer

**Files:**
- Create: `src/football_tracker/visualization.py`
- Test: `tests/test_visualization.py`

**Interfaces:**
- Consumes: `PitchGeometry` from `config.py`, `summarize_by_zone`, `summarize_by_distance_band`, `ZONE_SECTOR_LABELS`, `DISTANCE_SECTOR_LABELS` from `analytics.py`
- Produces:
  - `draw_pitch_2d(ax: matplotlib.axes.Axes, pitch: PitchGeometry | None = None, line_color: str = "#FFFFFF", pitch_color: str = "#2E7D32") -> matplotlib.axes.Axes`
  - `plot_event_vector_map(normalized_df: pd.DataFrame, save_path: str | Path | None = None, title: str = "Peta Arah Operan & Tendangan (Ternormalisasi Kiri -> Kanan)") -> matplotlib.figure.Figure`
  - `plot_zone_consistency_map(zone_summary_df: pd.DataFrame, preset: str = "6x3", save_path: str | Path | None = None) -> matplotlib.figure.Figure`
  - `plot_zone_rose_grid(normalized_df: pd.DataFrame, zone_summary_df: pd.DataFrame, top_k: int = 6, save_path: str | Path | None = None) -> matplotlib.figure.Figure`
  - `plot_distance_band_roses(normalized_df: pd.DataFrame, dist_summary_df: pd.DataFrame, save_path: str | Path | None = None) -> matplotlib.figure.Figure`
  - `annotate_qa_frame(frame_bgr: np.ndarray, frame_tracks_df: pd.DataFrame, ball_trail_px: list[tuple[float, float]], active_event_label: str | None = None, pitch: PitchGeometry | None = None) -> np.ndarray`

- [ ] **Step 1: Write failing tests in `tests/test_visualization.py`**

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from football_tracker.analytics import summarize_by_distance_band, summarize_by_zone
from football_tracker.metadata import NORMALIZED_EVENT_COLUMNS
from football_tracker.visualization import (
    annotate_qa_frame,
    plot_distance_band_roses,
    plot_event_vector_map,
    plot_zone_consistency_map,
    plot_zone_rose_grid,
)

def test_all_four_analysis_plots_render_and_save_png(tmp_path):
    df = pd.DataFrame([
        {"x_start": 80.0, "y_start": 15.0, "x_end": 92.0, "y_end": 28.0, "dist_to_goal_m": 31.4, "pitch_angle_deg": -47.0, "goal_relative_folded_deg": 12.0, "event_type": "pass_completed", "team_label": "T0"},
        {"x_start": 82.0, "y_start": 16.0, "x_end": 94.0, "y_end": 29.0, "dist_to_goal_m": 29.2, "pitch_angle_deg": -47.0, "goal_relative_folded_deg": 15.0, "event_type": "pass_completed", "team_label": "T0"},
        {"x_start": 90.0, "y_start": 34.0, "x_end": 104.0, "y_end": 35.0, "dist_to_goal_m": 15.0, "pitch_angle_deg": -4.0, "goal_relative_folded_deg": 4.0, "event_type": "shot", "team_label": "T0"},
    ])
    z_sum = summarize_by_zone(df, preset="6x3", min_events=2)
    d_sum = summarize_by_distance_band(df, min_events=2)
    paths = [tmp_path / f"p{i}.png" for i in range(4)]
    figs = [
        plot_event_vector_map(df, save_path=paths[0]),
        plot_zone_consistency_map(z_sum, preset="6x3", save_path=paths[1]),
        plot_zone_rose_grid(df, z_sum, top_k=3, save_path=paths[2]),
        plot_distance_band_roses(df, d_sum, save_path=paths[3]),
    ]
    for fig, p in zip(figs, paths):
        assert p.exists() and p.stat().st_size > 0
        plt.close(fig)

def test_plots_handle_empty_events_gracefully(tmp_path):
    # Review Focus #3: empty normalized_df renders clean placeholder figure without error
    empty = pd.DataFrame(columns=NORMALIZED_EVENT_COLUMNS)
    z_sum = summarize_by_zone(empty, preset="6x3")
    d_sum = summarize_by_distance_band(empty)
    for fn, args in [
        (plot_event_vector_map, (empty,)),
        (plot_zone_consistency_map, (z_sum, "6x3")),
        (plot_zone_rose_grid, (empty, z_sum)),
        (plot_distance_band_roses, (empty, d_sum)),
    ]:
        fig = fn(*args)
        assert fig is not None
        plt.close(fig)

def test_annotate_qa_frame_draws_radar_and_event_callout():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    tracks = pd.DataFrame([
        {"entity_type": "player", "track_id": 7, "raw_team_id": 0, "x_raw": 52.5, "y_raw": 34.0, "px_x": 320.0, "px_y": 200.0, "homography_valid": True},
        {"entity_type": "ball", "track_id": -1, "raw_team_id": -1, "x_raw": 54.0, "y_raw": 34.0, "px_x": 340.0, "px_y": 200.0, "homography_valid": True},
    ])
    out = annotate_qa_frame(frame, tracks, ball_trail_px=[(330.0, 200.0), (340.0, 200.0)], active_event_label="PASS #1")
    assert out.shape == frame.shape
    assert int(out.sum()) > 0
```

- [ ] **Step 2: Run tests to verify failure**

Run: `pytest tests/test_visualization.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'football_tracker.visualization'`

- [ ] **Step 3: Implement `src/football_tracker/visualization.py`**

Implement all 6 functions using pure Matplotlib + OpenCV (zero heavy extra dependencies):
- Indonesian titles, legends, and clear placeholder messages (`"Belum ada event yang memenuhi filter"`) when input DataFrames are empty.
- `plot_zone_consistency_map`: colors each grid cell by `resultant_length_r`, overlays diagonal hatching + muted grey for `reliability_flag == "low_sample"`, draws a mean-direction arrow scaled by `R`, and annotates `n=<n_events>` & `R=<val>`.
- `plot_zone_rose_grid` and `plot_distance_band_roses`: 8-sector polar bar charts with exact `ZONE_SECTOR_LABELS` / `DISTANCE_SECTOR_LABELS`, clearly annotating `n`, `R`, `dominant_direction`, and `shot_share_pct`.
- `annotate_qa_frame`: draws player circles/IDs colored by `raw_team_id` (`0`, `1`, referee), ball trail polyline, optional top-left event callout banner, and a translucent bottom-center 2D tactical radar mini-map showing projected positions on `105m x 68m`.

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest tests/test_visualization.py -v`
Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/football_tracker/visualization.py tests/test_visualization.py
git commit -m "feat: add 2D pitch vector/consistency plots, polar rose charts, and QA frame annotator"
```

---

### Task 8: Colab GPU Batch Pipeline, GPU Notebooks & Indonesian Quick-Start README

**Files:**
- Create: `src/football_tracker/pipeline.py`
- Create: `notebooks/01_extract_tracking.ipynb`
- Create: `notebooks/02_directional_analysis.ipynb`
- Create: `README.md`
- Test: `tests/test_pipeline_and_notebooks.py`

**Interfaces:**
- Consumes: `PitchGeometry`, `PipelineConfig`, `STARTER_WEIGHTS`, `STARTER_CLIPS` (`config.py`); `estimate_homography`, `project_points`, `HomographySmoother` (`homography.py`); `clean_ball_trajectory`, `save_tracks` (`trajectory.py`); `TeamClassifier`, `infer_clip_attack_direction`, `assign_goalkeeper_teams` (`team.py`); `extract_clip_events` (`events.py`); `upsert_clip_metadata`, `render_team_swatches`, `normalize_events_with_metadata` (`metadata.py`); `annotate_qa_frame` (`visualization.py`)
- Produces:
  - `detect_device(prefer_gpu: bool = True) -> str` (returns `"cuda"` when PyTorch CUDA is available, else `"cpu"`, printing GPU name when available)
  - `download_starter_assets(config: PipelineConfig, download_clips: bool = True, clip_names: list[str] | None = None) -> dict[str, Path]` (uses `gdown`, skips existing non-empty files)
  - `ClipExtractionSummary` dataclass (`clip_id`, `status`, `num_frames`, `valid_homography_pct`, `num_events`, `tracks_path`, `events_path`, `video_path`)
  - `FrameDetectorProtocol`: `.detect_frame(frame_idx: int, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict], np.ndarray | None]` returning `(pitch_kpts_32x2, pitch_conf_32, dets, ball_xy_px)` where each `det` dict has `{"track_id": int, "class_id": int, "bbox": [x1, y1, x2, y2], "conf": float}` (injectable so real YOLO+`InferenceSlicer`+`ByteTrack` runs on Colab GPU while unit tests inject a deterministic mock detector on CPU!)
  - `extract_clip(video_path: str | Path, config: PipelineConfig, detector: FrameDetectorProtocol | None = None, team_classifier_method: str | None = None, write_qa_video: bool = True) -> ClipExtractionSummary`
  - `run_batch_extraction(config: PipelineConfig, force_reprocess: bool = False, detector: FrameDetectorProtocol | None = None, team_classifier_method: str | None = None) -> list[ClipExtractionSummary]` (scans `config.input_clips_dir/*.mp4`, skips clips whose `<clip_id>_events.csv` & `<clip_id>_tracks.parquet` already exist unless `force_reprocess=True`, upserts `clip_metadata.csv`, refreshes `clip_team_swatches.png`)
  - `export_filtered_event_highlights(normalized_df: pd.DataFrame, input_clips_dir: str | Path, output_video_path: str | Path, max_events: int = 10, pad_seconds: float = 1.0) -> Path | None` (helper for Notebook 2 optional highlight clip export)

- [ ] **Step 1: Write failing tests in `tests/test_pipeline_and_notebooks.py`**

```python
import ast
from pathlib import Path
import cv2
import nbformat
import numpy as np
import pandas as pd
from football_tracker.config import PipelineConfig
from football_tracker.pipeline import run_batch_extraction

def _write_dummy_mp4(path: Path, num_frames: int = 26, fps: float = 25.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 180))
    for _ in range(num_frames):
        frame = np.full((180, 320, 3), (40, 140, 40), dtype=np.uint8)
        writer.write(frame)
    writer.release()

class _MockDetector:
    """Deterministic CPU detector emitting synthetic pitch kpts, 2 teams, GK, and a pass."""
    def detect_frame(self, frame_idx: int, frame_bgr: np.ndarray):
        # Returns (pitch_kpts_32x2, pitch_conf_32, player_dets, ball_xy_px_or_None)
        from football_tracker.config import PitchGeometry
        verts = PitchGeometry().vertices()
        kpts = np.column_stack([20.0 + verts[:, 0] * 2.5, 10.0 + verts[:, 1] * 2.2])
        conf = np.ones(32, dtype=float)
        # Ball moves from player 1 (50, 34) to player 2 (65, 24)
        if frame_idx < 5:
            bx, by = 50.0, 34.0
        elif frame_idx < 20:
            t = (frame_idx - 4) / 15.0
            bx, by = 50.0 + 15.0 * t, 34.0 - 10.0 * t
        else:
            bx, by = 65.0, 24.0
        ball_px = np.array([20.0 + bx * 2.5, 10.0 + by * 2.2])
        dets = [
            {"track_id": 1, "class_id": 2, "bbox": [135, 70, 155, 105], "conf": 0.9, "color_bgr": (20, 20, 210)},
            {"track_id": 2, "class_id": 2, "bbox": [172, 48, 192, 83], "conf": 0.9, "color_bgr": (20, 20, 210)},
            {"track_id": 3, "class_id": 2, "bbox": [210, 70, 230, 105], "conf": 0.9, "color_bgr": (210, 40, 20)},
            {"track_id": 9, "class_id": 1, "bbox": [25, 70, 45, 105], "conf": 0.9, "color_bgr": (20, 210, 210)},
        ]
        # Paint torso colors onto frame so HSV TeamClassifier separates teams
        for d in dets:
            x1, y1, x2, y2 = d["bbox"]
            frame_bgr[y1:y2, x1:x2] = d["color_bgr"]
        return kpts, conf, dets, ball_px

def test_batch_extraction_checkpoints_and_skips_completed_clips(tmp_path):
    cfg = PipelineConfig(drive_root=str(tmp_path))
    cfg.input_clips_dir.mkdir(parents=True, exist_ok=True)
    _write_dummy_mp4(cfg.input_clips_dir / "clip_01.mp4")

    res1 = run_batch_extraction(cfg, detector=_MockDetector(), team_classifier_method="hsv")
    assert len(res1) == 1 and res1[0].status == "processed"
    assert res1[0].tracks_path.exists() and res1[0].events_path.exists() and res1[0].video_path.exists()
    assert (cfg.outputs_dir / "clip_metadata.csv").exists()
    assert (cfg.reports_dir / "clip_team_swatches.png").exists()

    # Second run skips already-processed clip
    res2 = run_batch_extraction(cfg, force_reprocess=False, detector=_MockDetector(), team_classifier_method="hsv")
    assert res2[0].status == "skipped"

def test_colab_notebooks_have_gpu_metadata_valid_python_and_indonesian_docs():
    repo_root = Path(__file__).resolve().parents[1]
    for nb_name in ["01_extract_tracking.ipynb", "02_directional_analysis.ipynb"]:
        nb_path = repo_root / "notebooks" / nb_name
        assert nb_path.exists(), f"Missing {nb_path}"
        nb = nbformat.read(nb_path, as_version=4)
        assert nb.metadata.get("accelerator") == "GPU"
        md_cells = [c.source for c in nb.cells if c.cell_type == "markdown"]
        assert len(md_cells) >= 3
        for cell in nb.cells:
            if cell.cell_type == "code":
                cleaned = "\n".join(
                    line for line in cell.source.splitlines()
                    if not line.lstrip().startswith(("!", "%"))
                )
                ast.parse(cleaned)
                assert "ROBOFLOW_API_KEY" not in cell.source
```

- [ ] **Step 2: Run tests to verify failure**

Run: `pytest tests/test_pipeline_and_notebooks.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'football_tracker.pipeline'`

- [ ] **Step 3: Implement `src/football_tracker/pipeline.py`, both GPU Colab notebooks, and `README.md`**

- In `src/football_tracker/pipeline.py`:
  - Implement `YoloBroadcastDetector` (lazy imports of `ultralytics.YOLO` and `supervision`: player model `imgsz=1280` + `sv.ByteTrack(minimum_consecutive_frames=3)`, ball model with `sv.InferenceSlicer(slice_wh=(640, 640))` + `.with_nms(threshold=0.1)` + nearest-centroid candidate filter, pitch keypoint model returning `(32, 2)` + confidence; runs on CUDA GPU with automatic device check).
  - Implement `download_starter_assets`, `extract_clip` (2-pass per clip: pass 1 collects strided outfield crops to fit `TeamClassifier(method="siglip")` on GPU; pass 2 runs tracking + homography + ball cleaning + attack-direction inference + GK assignment + `extract_clip_events` + `save_tracks` + `<clip_id>_events.csv` + QA MP4 + `upsert_clip_metadata`), `run_batch_extraction`, and `export_filtered_event_highlights`.
- Generate `notebooks/01_extract_tracking.ipynb` (Colab GPU metadata `"accelerator": "GPU"` + `"colab": {"gpuType": "T4"}`, Indonesian markdown headers & instructions):
  1. Cek GPU CUDA & mount Google Drive.
  2. Install paket & `football_tracker` dari repo/Drive.
  3. Konfigurasi folder Google Drive & unduh otomatis 3 model YOLO + klip sampel Bundesliga (`download_starter_assets`).
  4. Sel opsional: unduh batch tambahan dari Kaggle DFL Bundesliga Data Shootout ke `input_clips/`.
  5. Jalankan `run_batch_extraction` (checkpoint otomatis per klip, skip klip selesai kecuali `FORCE_REPROCESS=True`).
  6. Tampilkan `clip_metadata.csv`, gambar `clip_team_swatches.png`, dan panduan singkat cara mengecek/mengoreksi klip berstatus `direction_confidence == "low"` atau menamai tim lintas klip sebelum lanjut ke Notebook 2.
- Generate `notebooks/02_directional_analysis.ipynb` (Colab GPU metadata `"accelerator": "GPU"`, Indonesian markdown headers & instructions):
  1. Cek GPU CUDA, mount Google Drive, dan muat paket `football_tracker`.
  2. Panel konfigurasi interaktif (`INCLUDE_RESTARTS=False`, `INCLUDE_UNVERIFIED_LOW_CONF=False`, `ZONE_PRESET="6x3"`, `MIN_EVENTS=5`, `EVENT_TYPES=["pass_completed", "pass_incomplete", "shot"]`, `TEAM_FILTER=None`).
  3. Muat `clip_metadata.csv` + seluruh `events/*_events.csv`, jalankan `normalize_events_with_metadata`, simpan `all_events_normalized.csv`, dan cetak laporan audit klip yang ikut vs. yang dilewati.
  4. Tabel ringkasan konsistensi arah per zona & per jarak ke gawang (`summarize_by_zone`, `summarize_by_distance_band`) + ekspor CSV ke `outputs/reports/`.
  5. Visualisasi lengkap (simpan PNG ke `outputs/reports/`): Peta panah operan & tendangan 2D, Heatmap konsistensi zona `R` + panah arah rata-rata, Diagram mawar/polar top zona, dan Diagram mawar/polar per rentang jarak ke gawang (`0–15m` s.d. `50m+`).
  6. Sel opsional: ekspor video kompilasi highlight kejadian terfilter (`export_filtered_event_highlights`) untuk inspeksi visual cepat.
- Write `README.md` in clear Indonesian explaining project purpose, Google Colab GPU workflow (upload/clone repo → run Notebook 1 → optional review `clip_metadata.csv` → run Notebook 2), how to scale with Kaggle DFL Bundesliga batches, and how to run local CPU tests (`pytest`).

- [ ] **Step 4: Run full test suite to verify every test passes**

Run: `pytest -v`
Expected: ALL tests across all 8 test files PASS with 0 errors and 0 skipped failures.

- [ ] **Step 5: Commit**

```bash
git add src/football_tracker/pipeline.py notebooks/01_extract_tracking.ipynb notebooks/02_directional_analysis.ipynb README.md tests/test_pipeline_and_notebooks.py
git commit -m "feat: add Colab GPU extraction pipeline, both GPU notebooks, and Indonesian README"
```
