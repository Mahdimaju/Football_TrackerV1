from football_tracker.analytics import (
    DISTANCE_BAND_EDGES,
    DISTANCE_BAND_LABELS,
    DISTANCE_SECTOR_LABELS,
    DISTANCE_SUMMARY_COLUMNS,
    ZONE_PRESETS,
    ZONE_SECTOR_LABELS,
    ZONE_SUMMARY_COLUMNS,
    assign_distance_bands,
    assign_pitch_zones,
    compute_directional_consistency,
    sector_counts_for_angles,
    summarize_by_distance_band,
    summarize_by_zone,
)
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
from football_tracker.visualization import (
    annotate_qa_frame,
    draw_pitch_2d,
    plot_distance_band_roses,
    plot_event_vector_map,
    plot_zone_consistency_map,
    plot_zone_rose_grid,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DISTANCE_BAND_EDGES",
    "DISTANCE_BAND_LABELS",
    "DISTANCE_SECTOR_LABELS",
    "DISTANCE_SUMMARY_COLUMNS",
    "ZONE_PRESETS",
    "ZONE_SECTOR_LABELS",
    "ZONE_SUMMARY_COLUMNS",
    "assign_distance_bands",
    "assign_pitch_zones",
    "compute_directional_consistency",
    "sector_counts_for_angles",
    "summarize_by_distance_band",
    "summarize_by_zone",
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
    "annotate_qa_frame",
    "draw_pitch_2d",
    "plot_distance_band_roses",
    "plot_event_vector_map",
    "plot_zone_consistency_map",
    "plot_zone_rose_grid",
]
