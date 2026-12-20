from football_tracker.config import (
    PitchGeometry,
    PipelineConfig,
    STARTER_CLIPS,
    STARTER_WEIGHTS,
)
from football_tracker.events import (
    RAW_EVENT_COLUMNS,
    extract_clip_events,
)
from football_tracker.homography import (
    HomographyResult,
    HomographySmoother,
    estimate_homography,
    project_points,
)
from football_tracker.metadata import (
    METADATA_COLUMNS,
    NORMALIZED_EVENT_COLUMNS,
    normalize_events_with_metadata,
    render_team_swatches,
    upsert_clip_metadata,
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
    "RAW_EVENT_COLUMNS",
    "extract_clip_events",
    "HomographyResult",
    "HomographySmoother",
    "estimate_homography",
    "project_points",
    "METADATA_COLUMNS",
    "NORMALIZED_EVENT_COLUMNS",
    "normalize_events_with_metadata",
    "render_team_swatches",
    "upsert_clip_metadata",
    "AttackDirectionInference",
    "TeamClassifier",
    "assign_goalkeeper_teams",
    "infer_clip_attack_direction",
    "TRACK_COLUMNS",
    "clean_ball_trajectory",
    "load_tracks",
    "save_tracks",
]
