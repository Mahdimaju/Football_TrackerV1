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
from football_tracker.team import (
    AttackDirectionInference,
    TeamClassifier,
    assign_goalkeeper_teams,
    infer_clip_attack_direction,
)
from football_tracker.trajectory import (
    TRACK_COLUMNS,
    clean_ball_trajectory,
    load_tracks,
    save_tracks,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "PitchGeometry",
    "PipelineConfig",
    "STARTER_CLIPS",
    "STARTER_WEIGHTS",
    "HomographyResult",
    "HomographySmoother",
    "estimate_homography",
    "project_points",
    "AttackDirectionInference",
    "TeamClassifier",
    "assign_goalkeeper_teams",
    "infer_clip_attack_direction",
    "TRACK_COLUMNS",
    "clean_ball_trajectory",
    "load_tracks",
    "save_tracks",
]
