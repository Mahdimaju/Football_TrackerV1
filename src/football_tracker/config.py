from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Verified Google Drive file IDs from roboflow/sports/examples/soccer/setup.sh
STARTER_WEIGHTS: dict[str, str] = {
    "football-ball-detection.pt": "1isw4wx-MK9h9LMr36VvIWlJD6ppUvw7V",
    "football-player-detection.pt": "17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q",
    "football-pitch-detection.pt": "1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf",
}

STARTER_CLIPS: dict[str, str] = {
    "0bfacc_0.mp4": "12TqauVZ9tLAv8kWxTTBFWtgt2hNQ4_ZF",
    "2e57b9_0.mp4": "19PGw55V8aA6GZu5-Aac5_9mCy3fNxmEf",
    "08fd33_0.mp4": "1OG8K6wqUw9t7lp9ms1M48DxRhwTYciK-",
    "573e61_0.mp4": "1yYPKuXbHsCxqjA9G-S6aeR2Kcnos8RPU",
    "121364_0.mp4": "1vVwjW1dE1drIdd4ZSILfbCGPD4weoNiu",
}


@dataclass(frozen=True)
class PitchGeometry:
    """Standard FIFA pitch geometry (meters) using Roboflow's 32-keypoint order."""

    length_m: float = 105.0
    width_m: float = 68.0
    penalty_box_length_m: float = 16.5
    penalty_box_width_m: float = 40.32
    goal_box_length_m: float = 5.5
    goal_box_width_m: float = 18.32
    centre_circle_radius_m: float = 9.15
    penalty_spot_distance_m: float = 11.0
    goal_width_m: float = 7.32

    @property
    def left_goal_center(self) -> tuple[float, float]:
        return (0.0, self.width_m / 2.0)

    @property
    def right_goal_center(self) -> tuple[float, float]:
        return (self.length_m, self.width_m / 2.0)

    def vertices(self) -> np.ndarray:
        """Return (32, 2) pitch coordinates in meters matching Roboflow keypoints #1..#32."""
        L = self.length_m
        W = self.width_m
        PBL = self.penalty_box_length_m
        PBW = self.penalty_box_width_m
        GBL = self.goal_box_length_m
        GBW = self.goal_box_width_m
        CCR = self.centre_circle_radius_m
        PSD = self.penalty_spot_distance_m

        return np.array(
            [
                (0.0, 0.0),                        # #1  (0)
                (0.0, (W - PBW) / 2.0),            # #2  (1)
                (0.0, (W - GBW) / 2.0),            # #3  (2)
                (0.0, (W + GBW) / 2.0),            # #4  (3)
                (0.0, (W + PBW) / 2.0),            # #5  (4)
                (0.0, W),                          # #6  (5)
                (GBL, (W - GBW) / 2.0),            # #7  (6)
                (GBL, (W + GBW) / 2.0),            # #8  (7)
                (PSD, W / 2.0),                    # #9  (8)
                (PBL, (W - PBW) / 2.0),            # #10 (9)
                (PBL, (W - GBW) / 2.0),            # #11 (10)
                (PBL, (W + GBW) / 2.0),            # #12 (11)
                (PBL, (W + PBW) / 2.0),            # #13 (12)
                (L / 2.0, 0.0),                    # #14 (13)
                (L / 2.0, W / 2.0 - CCR),          # #15 (14)
                (L / 2.0, W / 2.0 + CCR),          # #16 (15)
                (L / 2.0, W),                      # #17 (16)
                (L - PBL, (W - PBW) / 2.0),        # #18 (17)
                (L - PBL, (W - GBW) / 2.0),        # #19 (18)
                (L - PBL, (W + GBW) / 2.0),        # #20 (19)
                (L - PBL, (W + PBW) / 2.0),        # #21 (20)
                (L - PSD, W / 2.0),                # #22 (21)
                (L - GBL, (W - GBW) / 2.0),        # #23 (22)
                (L - GBL, (W + GBW) / 2.0),        # #24 (23)
                (L, 0.0),                          # #25 (24)
                (L, (W - PBW) / 2.0),              # #26 (25)
                (L, (W - GBW) / 2.0),              # #27 (26)
                (L, (W + GBW) / 2.0),              # #28 (27)
                (L, (W + PBW) / 2.0),              # #29 (28)
                (L, W),                            # #30 (29)
                (L / 2.0 - CCR, W / 2.0),          # #31 (30)
                (L / 2.0 + CCR, W / 2.0),          # #32 (31)
            ],
            dtype=np.float64,
        )

    def edges(self) -> list[tuple[int, int]]:
        """Return 0-based vertex index pairs tracing straight pitch markings."""
        return [
            (0, 1), (1, 2), (2, 3), (3, 4), (4, 5),
            (2, 6), (3, 7), (6, 7),
            (1, 9), (4, 12), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 24),
            (5, 16), (16, 29),
            (13, 14), (14, 15), (15, 16),
            (17, 18), (18, 19), (19, 20), (17, 25), (20, 28),
            (22, 23), (22, 26), (23, 27),
            (24, 25), (25, 26), (26, 27), (27, 28), (28, 29),
        ]


@dataclass
class PipelineConfig:
    """Central configuration for tracking, homography, events, analytics, and Drive paths."""

    drive_root: str | Path = "/content/drive/MyDrive/FootballTracker"
    pitch: PitchGeometry = field(default_factory=PitchGeometry)

    # YOLO model class IDs (roboflow/sports player detector)
    ball_class_id: int = 0
    goalkeeper_class_id: int = 1
    player_class_id: int = 2
    referee_class_id: int = 3

    # Detector & tracker defaults
    player_conf: float = 0.3
    ball_conf: float = 0.25
    pitch_kpt_conf: float = 0.5
    player_imgsz: int = 1280
    ball_slice_wh: tuple[int, int] = (640, 640)
    ball_nms_threshold: float = 0.1
    tracker_min_consecutive_frames: int = 3

    # Homography gating & temporal smoothing
    min_homography_keypoints: int = 4
    max_homography_reproj_error_m: float = 2.0
    homography_margin_m: float = 5.0
    homography_smooth_alpha: float = 0.25
    homography_max_hold_frames: int = 12
    homography_max_jump_m: float = 15.0

    # Ball trajectory cleanup
    ball_max_speed_mps: float = 40.0
    ball_max_gap_frames: int = 10

    # Team clustering & attack direction
    team_classifier_method: str = "siglip"
    min_gk_frames: int = 5

    # Pass/shot & restart kinematic thresholds
    possession_radius_m: float = 2.5
    min_possession_frames: int = 3
    release_speed_mps: float = 5.0
    min_pass_distance_m: float = 3.0
    shot_max_dist_to_goal_m: float = 40.0
    max_flight_nan_frames: int = 5
    max_high_quality_interp_ratio: float = 0.4
    restart_touchline_margin_m: float = 2.5
    restart_corner_radius_m: float = 4.0
    restart_goal_area_x_m: float = 6.0
    restart_stationary_speed_mps: float = 1.0
    restart_edge_dwell_s: float = 0.5
    restart_pitch_dwell_s: float = 1.5
    restart_gap_s: float = 1.0

    # Directional consistency analytics
    zone_preset: str = "6x3"
    min_zone_events: int = 5
    high_consistency_r: float = 0.70
    moderate_consistency_r: float = 0.40

    def __post_init__(self) -> None:
        self.drive_root = Path(self.drive_root)

    @property
    def weights_dir(self) -> Path:
        return Path(self.drive_root) / "weights"

    @property
    def input_clips_dir(self) -> Path:
        return Path(self.drive_root) / "input_clips"

    @property
    def outputs_dir(self) -> Path:
        return Path(self.drive_root) / "outputs"

    @property
    def tracks_dir(self) -> Path:
        return self.outputs_dir / "tracks"

    @property
    def events_dir(self) -> Path:
        return self.outputs_dir / "events"

    @property
    def videos_dir(self) -> Path:
        return self.outputs_dir / "videos"

    @property
    def reports_dir(self) -> Path:
        return self.outputs_dir / "reports"

    @property
    def metadata_path(self) -> Path:
        return self.outputs_dir / "clip_metadata.csv"

    def ensure_directories(self) -> None:
        for directory in (
            self.weights_dir,
            self.input_clips_dir,
            self.outputs_dir,
            self.tracks_dir,
            self.events_dir,
            self.videos_dir,
            self.reports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
