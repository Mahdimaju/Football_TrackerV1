# Design Document: Football Tracker & Pass/Shot Directional Consistency Analysis

Date: 2026-12-20
Status: Approved
Workspace: `d:\KULIAH\Data Science for Me\Football Tracker`

---

## 1. Intent and the Why

The user wants to build a computer vision and sports analytics project using **YOLO** to track football players and the ball from match video, and analyze the extracted tracking data to answer a specific behavioral/tactical question:

> **From a given pitch position (zone) or distance, do players consistently pass or shoot in the same direction, or do their directional choices vary?**

The user does not have their own match video clips (we source public clips for them) and does not have a local machine capable of running GPU-heavy video inference, so the entire project runs on **Google Colab with GPU compute units** (both extraction and analysis notebooks configured for GPU).

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Colab GPU-first, zero-friction starter pipeline:** Run smoothly on Google Colab GPU runtimes (T4 / L4 / A100 using the user's Colab compute units, with both notebooks configured for GPU) using open/free pre-trained football YOLO `.pt` weights (`player`, `ball`, `pitch keypoints`) and 4 starter Bundesliga broadcast clips downloadable directly inside Colab without paid API keys.
2. **Scalable batch extraction with crash/reset resilience:** Keep extraction and analysis cleanly decoupled into two GPU-enabled Colab notebooks (`01_extract_tracking.ipynb` and `02_directional_analysis.ipynb`). Save per-clip raw outputs (frame-level 2D tracks, extracted pass/shot events, clip metadata with team swatches & attack-direction confidence, and annotated QA videos) to Google Drive so browser disconnects never lose completed work, and so the user can smoothly batch-process larger sets of broadcast clips (e.g., 20–100+ clips from Kaggle's DFL Bundesliga Data Shootout) using their compute units to accumulate statistically strong sample sizes.
3. **Accurate 2D pitch mapping & team separation:** Track players, goalkeepers, and the ball; separate Team 0 vs. Team 1 via jersey appearance (excluding referees); project video pixel detections onto real 2D pitch coordinates (`105m x 68m`) via per-frame pitch keypoint detection and homography, with quality filtering and temporal smoothing.
4. **Automatic pass & shot event extraction with restart tagging:** Identify ball possession, release, trajectory, and outcome to extract `pass` and `shot` events (evaluated as 2D tactical choice directions) with raw start/end `(x, y)` pitch coordinates, distance to target goal, distance to nearest opposing player at release, event quality tags, and simple dead-ball restart classification (`open_play` vs. `restart_throw_in`, `restart_corner`, `restart_goal_kick`, `restart_other`).
5. **Lightweight optional QA/override bridge (`clip_metadata.csv`):** Allow Notebook 2 to run immediately out-of-the-box using Notebook 1's auto-inferred attack directions, while also letting the user inspect/fix flagged low-confidence clips or assign consistent real team names across clips in a tiny CSV file—applying re-normalization in Notebook 2 without re-running GPU extraction.
6. **Directional consistency analysis & clear visuals:** Aggregate events across clips (overall, and per team within a clip or across clips sharing user-assigned team labels) by pitch zone and distance-to-goal band. Quantify directional consistency using circular statistics and 8-sector directional distributions (using appropriate reference frames for zones vs. semicircular distance bands), accompanied by 2D pitch arrow maps, per-zone & per-distance polar/rose charts, summary tables, and visual QA overlay videos.

### Non-Goals
- Training or fine-tuning YOLO models from scratch on Google Colab.
- Individual player identity tracking across clips or matches (jersey number OCR, facial/appearance Re-ID).
- Fine-grained shot placement into goal corners (near-post vs. far-post / top vs. bottom corner), because planar 2D ground-homography cannot account for airborne ball height parallax in front of the goal.
- Real-time / live video streaming inference.
- Building a hosted web application or backend service (outputs live in Colab notebooks, Python modules, CSV/Parquet files, PNG charts, and MP4 verification videos).
- Mixing external non-YOLO event datasets (such as StatsBomb Open Data) into the analysis.

### Anti-Goals (Failure Modes to Explicitly Prevent)
- **Garbage-in coordinates:** Passing bad homography frames (e.g., zoomed-in replays or frames with too few reliable pitch keypoints) into distance/direction calculations, creating teleporting coordinates or impossible pass lengths.
- **Misleading certainty on tiny samples:** Claiming "100% consistent direction!" for a pitch zone or distance band that only observed 1–2 events from the 4 starter clips, without prominently reporting sample size `n` and low-sample warnings.
- **Silent directional cancellation or inversion:**
  - Averaging left-to-right and right-to-left attacking teams without normalizing attack direction.
  - Using arbitrary per-clip `team_0`/`team_1` IDs across different clips as if they were the same club.
  - Averaging raw `+x` angles across left-wing and right-wing locations in the same distance-to-goal band (where symmetric inward cutbacks cancel out to `R ≈ 0`).
- **Dead-ball bias in wide zones:** Letting Bundesliga throw-ins near the touchline inflate wide-zone directional consistency by default.
- **Unverifiable black-box extraction:** Outputting pass/shot CSVs without a visual overlay video and jersey swatch preview.
- **Colab session data loss:** Processing multiple clips in memory without per-clip checkpointing to Google Drive.

---

## 3. Constraints

- **Compute environment:** Google Colab with paid/abundant GPU compute units (e.g., NVIDIA T4, L4, or A100; both notebooks configured with `"accelerator": "GPU"` in Colab metadata and automatic CUDA device utilization). Local PC is only used for editing/viewing notebooks, reading reports, or running lightweight CPU unit tests.
- **Video clips:** No user-supplied clips initially. Must auto-fetch the 4 public Bundesliga starter clips (`roboflow/sports` `setup.sh` Google Drive IDs via `gdown`), and support batch processing of additional `.mp4` broadcast clips placed in Google Drive (with clear helper instructions/cells for pulling batches from Kaggle DFL Bundesliga Data Shootout).
- **Pre-trained weights & libraries:** Must use open, free Ultralytics YOLO `.pt` weights (`football-player-detection.pt`, `football-ball-detection.pt`, `football-pitch-detection.pt` — standard classes: `0=ball, 1=goalkeeper, 2=player, 3=referee`) and open-source Python packages (`ultralytics`, `supervision`, `opencv-python`, `scipy`, `numpy`, `pandas`, `matplotlib`, `gdown`, etc.) with **no paid API keys required**.
- **Storage & persistence:** Google Drive mounted in Colab (`/content/drive/MyDrive/FootballTracker/` by default, configurable) acts as the persistent store for input clips, weights cache, per-clip tracks, event CSVs, `clip_metadata.csv`, QA videos, and visual reports.
- **Language `[Designer's call]`:** Notebook markdown documentation, narrative explanations, chart titles/legends, and user-facing README in Indonesian (matching the user's language); Python code, module/function names, and CSV/Parquet column names in clean standard English.

---

## 4. Approaches Considered

Three realistic architectures were evaluated and presented to the user:

1. **Approach A — Pure YOLO Pipeline on Broadcast Clips, Phased from 4 Starter Clips → Batch DFL Bundesliga *(Selected by user, recommended)***
   - **How it works:** Two decoupled GPU-enabled Colab notebooks backed by a modular Python package and Google Drive checkpoints. Notebook 1 (GPU) runs 3 pre-trained football YOLO models (player, sliced ball detection, pitch keypoints) + ByteTrack + GPU-accelerated team jersey clustering + 2D homography + automatic pass/shot extraction with restart tagging, saving per-clip raw tracks/events/QA video + `clip_metadata.csv` to Drive. Notebook 2 (GPU) reads `clip_metadata.csv` and all clip CSVs, applies attack-direction normalization and team labels, and runs directional consistency metrics, visualizations, and optional filtered visual clip/replay exports. Starts immediately with 4 zero-login Bundesliga clips and scales seamlessly to 20–100+ DFL Bundesliga clips using the user's Colab compute units.
   - **Trade-offs:** 100% authentic YOLO-derived analytics, high ball-detection recall via GPU sliced inference, and crash-safe via Drive checkpoints. Requires homography quality gating, ball trajectory smoothing, and optional quick review of low-confidence midfield clips.

2. **Approach B — Pure YOLO Pipeline on Fixed Wide-Angle Full-Pitch Footage (`SoccerTrack`) *(Rejected)***
   - **How it works:** Use fixed panoramic/drone full-pitch video where all 22 players remain in frame and pitch homography is calibrated once per match.
   - **Trade-offs:** Cleaner static geometry and continuous long footage, but massive 4K/fisheye video files strain free Colab resources, tiny ball pixels degrade YOLO ball recall, and broadcast-trained YOLO weights lose accuracy on top-down/fisheye views without fine-tuning.

3. **Approach C — Hybrid: YOLO Pipeline on Sample Clips + External Open Event Data Validation *(Rejected)***
   - **How it works:** Same YOLO pipeline as Approach A, plus an adapter letting the analysis notebook ingest public StatsBomb Open Data (thousands of passes/shots) for large-scale statistical comparison.
   - **Trade-offs:** Immediate access to thousands of shots/passes without waiting on Colab GPU, but introduces dual data sources that dilute the pure YOLO-tracking focus.

**Why Approach A won:** Keeps the project 100% faithful to YOLO tracking and analyzing its own extracted data, leverages the user's Colab GPU compute units cleanly for higher-accuracy inference and larger clip batches without fine-tuning overhead, and preserves progress via per-clip Drive checkpointing.

---

## 5. System Architecture & Decisions

### 5.1 What the User Decided
- **Core analytical question:** Test whether from a given pitch position or distance, players consistently pass or shoot in the same direction.
- **Analysis granularity:** Aggregate by pitch position and distance (overall, and per team via jersey color), NOT per individual player across clips.
- **Pipeline approach:** Approach A (pure YOLO on broadcast clips, starting with 4 starter clips and scalable to batches on Google Colab + Google Drive).
- **Compute & data sourcing:** Google Colab GPU for **both** notebooks (user has plenty of Colab compute units); public clips sourced automatically.
- **Shot direction scope:** Evaluate shots as **2D pitch-plane tactical choice direction** (alongside passes from the same zone/distance band), NOT fine-grained near-post/far-post goal-frame placement.
- **Cross-clip team & direction QA:** Include an optional lightweight **`clip_metadata.csv`** generated by Notebook 1 (with auto-inferred attack directions and jersey swatches) so the user can quickly verify/flip flagged clips or assign shared team names before Notebook 2 without re-running GPU extraction.
- **Dead-ball restarts:** Tag and separate simple restarts (throw-ins, corners, goal kicks, stationary restarts) so Notebook 2 defaults to **open play**, with a simple toggle to include/inspect restarts.

### 5.2 Concrete Design Decisions & Designer Calls `[Designer's call]`

#### A. Repository & Colab Execution Structure `[Designer's call]`
Keep core logic in a clean Python package (`src/football_tracker/`) imported by both Colab notebooks (cloned from GitHub or synced from Drive):
- `src/football_tracker/` — modular Python code (config, detection/tracking, team classification, pitch homography, non-circular attack-direction inference, trajectory smoothing, pass/shot + restart event extractor, metadata re-normalizer, directional consistency analytics, pitch & rose plotting, video annotator).
- `notebooks/01_extract_tracking.ipynb` — Google Colab **GPU** notebook: mounts Drive, verifies CUDA GPU availability, downloads weights & 4 starter clips (skipping cached files), processes all `.mp4` files in Drive `input_clips/` using GPU-accelerated YOLO (including tiled/sliced ball inference and GPU team embedding clustering, skipping already-extracted clips unless `FORCE_REPROCESS=True`), writes per-clip raw tracks, raw events, QA video, jersey color swatch summary, and appends/updates `clip_metadata.csv` (preserving any prior user edits to existing clips!).
- `notebooks/02_directional_analysis.ipynb` — Google Colab **GPU** notebook: mounts Drive, verifies CUDA GPU availability, loads `clip_metadata.csv` + all `events/*_events.csv`, applies user-verified or high-confidence attack-direction mirroring and team labels on the fly, filters by `INCLUDE_RESTARTS` (default `False`), event type, quality flag, team label, and grid resolution, then generates directional consistency tables, 2D pitch arrow maps, polar/rose charts, distance-band charts, and optional filtered highlight/annotated-event exports.
- `tests/` — CPU-only unit tests covering pure geometry, homography validation, non-circular attack-direction inference, pass/shot + restart state machine on synthetic trajectories, metadata re-normalization, dual reference-frame angles, and circular consistency metrics.

#### B. Raw-vs-Normalized Storage & `clip_metadata.csv` Contract `[Designer's call]`
To ensure editing attack direction or team labels NEVER requires re-running GPU YOLO extraction:
- **Notebook 1 saves RAW (un-mirrored) pitch coordinates** (`x_start_raw`, `y_start_raw`, `x_end_raw`, `y_end_raw` on the standard `105m x 68m` pitch) and per-clip cluster IDs (`raw_team_id` ∈ `{0, 1}`) in `<clip_id>_events.csv` and `<clip_id>_tracks.parquet`.
- **Notebook 1 maintains `outputs/clip_metadata.csv`** with one row per clip:
  - `clip_id`, `team_0_hex`, `team_1_hex`, `team_0_label` (default `<clip_id>_team_0`), `team_1_label` (default `<clip_id>_team_1`), `team_0_attack_dir` (`left_to_right` | `right_to_left`), `direction_confidence` (`high` | `low`), `direction_reason` (e.g., `gk_and_backline`, `midfield_heuristic`), `verified_by_user` (`False` | `True`).
  - Notebook 1 also renders a visual swatch sheet (`outputs/reports/clip_team_swatches.png`) showing each clip's `team_0` and `team_1` jersey color patches alongside the inferred attack arrows.
- **Non-circular attack-direction inference (breaking GK/team circularity) `[Designer's call]`:**
  1. Fit team clustering on **outfield players only** (`PLAYER_CLASS_ID = 2`), ignoring goalkeepers and referees.
  2. When at least one goalkeeper (`GOALKEEPER_CLASS_ID = 1`) is detected near a goal end (`x < 20m` or `x > 85m`) across sufficient valid frames, match that GK to whichever outfield cluster (`team_0` vs `team_1`) has the closer **defensive backline** (15th percentile `x` on left end, 85th percentile `x` on right end). The team defending the left goal attacks `left_to_right`, the opponent attacks `right_to_left`, tagged `direction_confidence = "high"`.
  3. When no GK is reliably seen (midfield-only clip), fall back to a multi-cue heuristic (mean outfield `x` ordering + net ball progression during team possessions) and explicitly tag `direction_confidence = "low"`.
- **Notebook 2 consumption rules:**
  - By default (`INCLUDE_UNVERIFIED_LOW_CONF = False`), clips with `direction_confidence == "low"` AND `verified_by_user == False` are excluded from consistency aggregation (with a clear summary printout listing which clips were skipped and how to verify them in `clip_metadata.csv`).
  - Multi-clip aggregation defaults to **overall** across all included clips. Per-team breakdown automatically groups by `team_label` (so unedited clips stay isolated as `<clip_id>_team_0/1` without silently corrupting cross-clip stats, while any clips where the user assigns matching labels like `"Bayern"` are cleanly merged!).

#### C. Pitch Coordinate System, Dual Reference Frames, Zones & Distances `[Designer's call]`
- **Standard 2D pitch:** `105.0m` (`x ∈ [0, 105]`) × `68.0m` (`y ∈ [0, 68]`), normalized in Notebook 2 so **every analyzed event attacks left → right** toward opponent goal center `(105.0, 34.0)` (for `right_to_left` attacks, mirror `x = 105 - x_raw`, `y = 68 - y_raw`, and mirror nearest-opponent coordinates identically).
- **Dual directional reference frames (solving distance-band wing cancellation):**
  Every normalized event computes **two complementary angles** in `(-180°, +180°]`:
  1. **`pitch_angle_deg` (used for 2D Pitch Zone Analysis):** `0°` = straight downfield (`+x`), `+90°` = toward top/left touchline (`y = 0`), `-90°` = toward bottom/right touchline (`y = 68`), `±180°` = straight backward (`-x`). Because left wing, center, and right wing are separate zone cells, `pitch_angle_deg` maps directly onto visual arrows on the 2D pitch.
  2. **`goal_relative_folded_deg` (used for Semicircular Distance-to-Goal Band Analysis):**
     - First compute `goal_relative_angle_deg`: signed angle of the ball displacement vector relative to the vector from `(x_start, y_start)` directly to opponent goal center `(105, 34)` (`0°` = straight toward goal).
     - Then fold left/right wing symmetry (`y_start > 34` flips the sign) so that across the entire distance arc: `0°` = **straight toward goal**, positive angles (`+1°` to `+179°`) = **toward the center/inside of the pitch** (e.g., inward cutback/cross/switch), negative angles (`-1°` to `-179°`) = **wider toward the near touchline/outside**, and `±180°` = **away from goal**. This prevents identical left-wing and right-wing inward passes at `20m` from cancelling each other out!
     - Raw `goal_relative_angle_deg` is also saved for inspection.
- **Pitch zone grids:** Configurable presets:
  - Default **`6 x 3` (18 zones)**: 6 length bands (`17.5m` each) × 3 width corridors (left wing `y < 22.67m`, center, right wing `y > 45.33m`).
  - Optional **`3 x 3` (9 zones)** preset for exploratory analysis on small clip sets (e.g., 4 starter clips).
- **Distance definitions:**
  - **Primary distance (`dist_to_goal_m`):** Euclidean distance from normalized `(x_start, y_start)` to opponent goal center `(105, 34)`, binned into: `0–15m`, `15–25m`, `25–35m`, `35–50m`, `50m+`.
  - **Secondary context distances** stored on every event: `nearest_opponent_m` (distance to closest opposing player at release) and `event_length_m` (ball travel distance).

#### D. Tracking, Homography Gating, Event Detection & Restart Tagging `[Designer's call]`
- **Homography gating & smoothing:**
  - Accept per-frame homography only when `>= 4` (prefer `>= 6`) high-confidence pitch keypoints are detected AND the projection passes sanity checks (positive Jacobian / non-inverted orientation, reprojection error below threshold, projected detections within buffered pitch bounds `[-5, 110] x [-5, 73]`).
  - Smooth valid homography matrices/projected coordinates temporally; mark failing frames `homography_valid = False` (interpolate short gaps `<= 0.5s`, break tracks cleanly across longer gaps).
- **Ball tracking & trajectory cleanup:**
  - Dedicated `football-ball-detection.pt` with **GPU tiled/sliced inference (`InferenceSlicer`) enabled by default** (leveraging Colab GPU compute units for much higher recall on tiny fast-moving broadcast balls) + physical speed outlier rejection (`> 40 m/s` jump discarded) + short-gap interpolation (`<= 10` frames).
- **Pass & shot state machine:**
  - **Possession:** nearest player/GK within `<= 2.5m` in 2D pitch space for `>= 3` consecutive frames.
  - **Release:** ball separates beyond release radius with velocity spike (`>= 5 m/s`, configurable).
  - **Outcome classification:**
    - `pass_completed`: travels `>= 3.0m`, next possessed by a teammate (same `raw_team_id`, different track ID).
    - `pass_incomplete`: travels `>= 3.0m`, next possessed by an opponent (outside shot criteria) or exits touchline.
    - `shot`: release within attacking zone (`dist_to_goal_m <= 40m`), ball travels rapidly toward the opponent goal mouth (`x >= 100m` and `y ∈ [24m, 44m]` or velocity trajectory intersects goal-line corridor `[28m, 40m]`), ending near goal, saved by opposing GK, or exiting behind the goal line.
    - `unresolved`: ball lost before outcome (logged with `quality_flag = "low"`, excluded from main consistency charts by default).
- **Simple dead-ball restart tagging (User-decided Option A):**
  - Tag `play_context` and boolean `is_restart`:
    - `restart_throw_in`: release within `<= 2.5m` of touchline (`y <= 2.5m` or `y >= 65.5m`) after out-of-bounds / track gap `>= 1.0s` or stationary ball dwell (`speed < 1.0 m/s` for `>= 0.5s`).
    - `restart_corner`: release within `<= 4.0m` of a corner flag after pause/gap.
    - `restart_goal_kick`: release inside 6-yard goal area (`x <= 6m` or `x >= 99m`, `y ∈ [24m, 44m]`) after pause/gap.
    - `restart_other`: stationary ball dwell `>= 1.5s` inside the pitch (free kick / kickoff).
    - `open_play`: all other releases.
  - Notebook 2 defaults to `INCLUDE_RESTARTS = False` (open play only), with a one-line toggle to include or compare restarts.

#### E. Directional Consistency Metrics & Visual Outputs `[Designer's call]`
- **Metrics per Pitch Zone** (using `pitch_angle_deg`) and **per Distance-to-Goal Band** (using `goal_relative_folded_deg`):
  1. **8-Sector Distribution:** `dominant_direction` and `dominant_share_pct` across 8 `45°` sectors (zone labels: `Forward`, `Forward-Left`, `Left`, `Back-Left`, `Backward`, `Back-Right`, `Right`, `Forward-Right`; distance-band labels: `Toward Goal`, `Goal-Inside`, `Inside/Center`, `Back-Inside`, `Away from Goal`, `Back-Outside`, `Outside/Wide`, `Goal-Outside`).
  2. **Mean Resultant Length (`R ∈ [0, 1]`):**
     $$R = \frac{1}{n}\sqrt{\left(\sum_{i=1}^{n}\cos\theta_i\right)^2 + \left(\sum_{i=1}^{n}\sin\theta_i\right)^2}$$
     - `R ≥ 0.70` → **High consistency** (sangat konsisten ke satu arah).
     - `0.40 ≤ R < 0.70` → **Moderate tendency** (ada arah kecenderungan, tapi masih bervariasi).
     - `R < 0.40` → **Low consistency / varied** (arah menyebar / sulit ditebak).
  3. **Normalized Directional Entropy (`H_norm ∈ [0, 1]`):** Shannon entropy over 8 sectors divided by `log(8)`.
  4. **Circular Mean Angle (`mean_angle_deg`)**, **Sample Size (`n_events`)**, **`shot_share_pct`** (shown in combined `pass + shot` views so shot frequency vs. pass direction tendency is clear without shot-only sector tautology), and **Reliability Flag** (`reliable` if `n >= 5`, `low_sample` if `n < 5`, configurable).
- **Persistent Google Drive layout:**
  ```
  /content/drive/MyDrive/FootballTracker/
    weights/            # cached .pt files
    input_clips/        # starter 4 clips + any batch DFL/user clips
    outputs/
      clip_metadata.csv # auto-filled + optionally user-verified attack dir & team names
      tracks/           # <clip_id>_tracks.parquet (raw 2D pitch tracks)
      events/           # <clip_id>_events.csv (raw events) + all_events_normalized.csv
      videos/           # <clip_id>_annotated.mp4 (visual QA video)
      reports/          # clip_team_swatches.png, pitch maps, rose charts, summary CSVs
  ```
- **Visualizations in Notebook 2:**
  1. **2D Pitch Pass & Shot Vector Map:** Normalized arrows colored by event type (`pass_completed`, `pass_incomplete`, `shot`) or team, filterable by zone/distance/restart toggle.
  2. **Zone Consistency Heatmap + Mean Direction Arrows:** 2D pitch grid colored by `R` (hatched/greyed when `n < min_events`) with an arrow in each zone pointing in `mean_angle_deg`, arrow length scaled by `R`, and `n` annotated.
  3. **Polar / Rose Diagrams:** 8-sector directional rose charts for top populated pitch zones (pitch-axis frame) and for each distance-to-goal band (`0–15m`, `15–25m`, `25–35m`, `35–50m`, `50m+`, using folded goal-relative frame).
  4. **Summary Tables (DataFrame + CSV export):** Zone summary and distance-band summary tables with `n`, `shot_share_pct`, dominant direction, dominant share %, `R`, `H_norm`, consistency category, and reliability flag.

---

## 6. What's Left to the Builder

- **Detector & tracker tuning:** Exact YOLO confidence/IoU thresholds, GPU batch/half-precision settings, ball `InferenceSlicer` tile size/overlap, ByteTrack parameters, and homography smoothing filter choice (EMA vs. median window vs. RANSAC reprojection threshold), all centralized in a single config dataclass so values are easy to tune across T4/L4/A100 GPUs.
- **Team classifier implementation:** Prefer GPU-accelerated **SigLIP visual embeddings + UMAP + KMeans** (much more resilient to stadium shadows and broadcast lighting than raw color clustering, comfortably supported by Colab GPU compute units), with a fast torso HSV/Lab fallback option in config if needed.
- **Exact plotting library & styling:** Using `matplotlib` directly or `mplsoccer` for crisp 2D pitch rendering and polar rose subplots, keeping dependencies lightweight and conflict-free on current Google Colab Python environments.
- **Exact `roboflow/sports` dependency handling:** Either installing `roboflow/sports` cleanly if dependency versions stay compatible with current Colab PyTorch/Ultralytics, or implementing the 32-keypoint `SoccerPitchConfiguration` and `ViewTransformer` homography cleanly in `src/football_tracker/` to avoid brittle upstream dependency conflicts.
- **Automated testing:** Designing deterministic CPU unit tests with synthetic pitch trajectories (straight passes, diagonal cutbacks, shots, throw-ins/corners/goal-kicks, mirrored team attacks, low-confidence midfield fallback, metadata overrides, wing-folded distance-band angles, noisy homography frames, high-R vs. uniform-angle synthetic datasets) plus an end-to-end Colab smoke check on 1 starter clip.
