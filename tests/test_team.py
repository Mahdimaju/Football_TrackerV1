from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd
import pytest

from football_tracker import (
    AttackDirectionInference as TopLevelAttackDirectionInference,
    TeamClassifier as TopLevelTeamClassifier,
    assign_goalkeeper_teams as top_level_assign_goalkeeper_teams,
    infer_clip_attack_direction as top_level_infer_clip_attack_direction,
)
from football_tracker.team import (
    AttackDirectionInference,
    TeamClassifier,
    assign_goalkeeper_teams,
    infer_clip_attack_direction,
)


def _jersey_crop(bgr_color: tuple[int, int, int], size: tuple[int, int] = (80, 40)) -> np.ndarray:
    h, w = size
    img = np.full((h, w, 3), (40, 140, 40), dtype=np.uint8)  # green pitch bg
    y1, y2 = int(h * 0.1875), int(h * 0.6875)
    x1, x2 = int(w * 0.2), int(w * 0.8)
    img[y1:y2, x1:x2] = bgr_color
    return img


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    assert hex_color.startswith("#") and len(hex_color) == 7
    return (int(hex_color[1:3], 16), int(hex_color[3:5], 16), int(hex_color[5:7], 16))


def test_hsv_team_classifier_separates_red_and_blue_jerseys_and_exports_hex():
    red_crops = [_jersey_crop((20, 20, 210)) for _ in range(8)]
    blue_crops = [_jersey_crop((210, 40, 20)) for _ in range(8)]
    clf = TeamClassifier(method="hsv", device="cpu").fit(red_crops + blue_crops)
    preds = clf.predict(red_crops[:3] + blue_crops[:3])

    assert preds.dtype == np.int64
    assert len(set(preds[:3])) == 1
    assert len(set(preds[3:])) == 1
    assert preds[0] != preds[3]

    hex0, hex1 = clf.team_hex_colors()
    assert hex0.startswith("#") and len(hex0) == 7
    assert hex1.startswith("#") and len(hex1) == 7 and hex0 != hex1

    # Hex color index must align with predicted cluster IDs
    red_rgb = _hex_to_rgb(clf.team_hex_colors()[int(preds[0])])
    blue_rgb = _hex_to_rgb(clf.team_hex_colors()[int(preds[3])])
    assert red_rgb[0] > 180 and red_rgb[2] < 50
    assert blue_rgb[2] > 180 and blue_rgb[0] < 50

    # Shuffled fit order produces identical canonical cluster IDs and hex colors
    clf_rev = TeamClassifier(method="hsv", device="cpu").fit(blue_crops + red_crops)
    assert clf_rev.team_hex_colors() == clf.team_hex_colors()
    np.testing.assert_array_equal(clf_rev.predict(red_crops[:3] + blue_crops[:3]), preds)


def test_hsv_team_classifier_handles_green_jersey_fallback_and_red_hue_wraparound():
    # Green jersey causes >95% of torso pixels to match HSV grass mask; fallback preserves jersey color
    green_crops = [_jersey_crop((30, 195, 45)) for _ in range(6)]
    white_crops = [_jersey_crop((235, 235, 235)) for _ in range(6)]
    clf_gw = TeamClassifier(method="hsv", device="cpu").fit(green_crops + white_crops)
    preds_gw = clf_gw.predict(green_crops[:2] + white_crops[:2])
    assert len(set(preds_gw[:2])) == 1
    assert len(set(preds_gw[2:])) == 1
    assert preds_gw[0] != preds_gw[2]
    green_rgb = _hex_to_rgb(clf_gw.team_hex_colors()[int(preds_gw[0])])
    white_rgb = _hex_to_rgb(clf_gw.team_hex_colors()[int(preds_gw[2])])
    assert green_rgb[1] > green_rgb[0] + 100 and green_rgb[1] > green_rgb[2] + 100
    assert min(white_rgb) > 200

    # Red jerseys spanning H=0 and H=179 boundary must cluster together against yellow
    red_a = _jersey_crop((25, 15, 220))  # slightly pinkish-red (H near 179)
    red_b = _jersey_crop((15, 25, 220))  # slightly orangish-red (H near 2)
    yellow_a = _jersey_crop((20, 215, 225))
    yellow_b = _jersey_crop((25, 220, 215))
    clf_ry = TeamClassifier(method="hsv", device="cpu").fit(
        [red_a, red_b] * 4 + [yellow_a, yellow_b] * 4
    )
    preds_ry = clf_ry.predict([red_a, red_b, yellow_a, yellow_b])
    assert preds_ry[0] == preds_ry[1]
    assert preds_ry[2] == preds_ry[3]
    assert preds_ry[0] != preds_ry[2]


def test_team_classifier_handles_empty_malformed_tiny_and_degenerate_inputs():
    red_crops = [_jersey_crop((20, 20, 210)) for _ in range(5)]
    blue_crops = [_jersey_crop((210, 40, 20)) for _ in range(5)]
    empty_crop = np.empty((0, 0, 3), dtype=np.uint8)
    bad_shape_crop = np.zeros((10, 10), dtype=np.uint8)
    nan_float_crop = np.full((20, 20, 3), np.nan, dtype=np.float32)
    tiny_crop = np.full((2, 2, 3), (20, 20, 210), dtype=np.uint8)

    # Validation errors
    with pytest.raises(ValueError, match="method"):
        TeamClassifier(method="invalid_method")
    with pytest.raises(ValueError, match="batch_size"):
        TeamClassifier(method="hsv", batch_size=0)

    unfitted = TeamClassifier(method="hsv")
    with pytest.raises(RuntimeError):
        unfitted.predict(red_crops)
    with pytest.raises(RuntimeError):
        unfitted.team_hex_colors()

    # Mixed valid + malformed crops during fit and predict
    clf = TeamClassifier(method="hsv", device="cpu").fit(
        red_crops + [empty_crop, bad_shape_crop, nan_float_crop] + blue_crops
    )
    empty_pred = clf.predict([])
    assert empty_pred.shape == (0,) and empty_pred.dtype == np.int64

    mixed_pred = clf.predict([red_crops[0], empty_crop, bad_shape_crop, nan_float_crop, tiny_crop, blue_crops[0]])
    assert mixed_pred.shape == (6,) and mixed_pred.dtype == np.int64
    assert set(mixed_pred.tolist()).issubset({0, 1})
    assert mixed_pred[0] != mixed_pred[5]
    assert mixed_pred[4] == mixed_pred[0]

    # < 2 valid crops and identical single-team crops must not crash
    for small_batch in ([], [empty_crop], [red_crops[0]], [red_crops[0]] * 4):
        deg_clf = TeamClassifier(method="hsv", device="cpu").fit(small_batch)
        deg_preds = deg_clf.predict([red_crops[0], empty_crop])
        assert deg_preds.shape == (2,) and deg_preds.dtype == np.int64
        assert set(deg_preds.tolist()).issubset({0, 1})
        h0, h1 = deg_clf.team_hex_colors()
        assert h0.startswith("#") and len(h0) == 7
        assert h1.startswith("#") and len(h1) == 7


def test_siglip_team_classifier_lazy_imports_batches_and_separates_clusters(monkeypatch):
    # Ensure team.py did not eagerly require torch/transformers/umap on CPU import
    recorded = {"processor_id": None, "model_id": None, "device": None, "batch_sizes": [], "umap_fit": 0}

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)

        def to(self, device: str) -> "_FakeTensor":
            recorded["device"] = device
            return self

        def detach(self) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _FakeNoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args) -> None:
            return None

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.no_grad = lambda: _FakeNoGrad()

    class _FakeProcessor:
        @classmethod
        def from_pretrained(cls, model_id: str) -> "_FakeProcessor":
            recorded["processor_id"] = model_id
            return cls()

        def __call__(self, images: list[np.ndarray], return_tensors: str = "pt") -> dict[str, _FakeTensor]:
            assert return_tensors == "pt"
            recorded["batch_sizes"].append(len(images))
            # Encode mean RGB of each crop as a 4D feature tensor
            feats = np.stack([img.mean(axis=(0, 1)) / 255.0 for img in images], axis=0)
            return {"pixel_values": _FakeTensor(feats)}

    class _FakeVisionModel:
        @classmethod
        def from_pretrained(cls, model_id: str) -> "_FakeVisionModel":
            recorded["model_id"] = model_id
            return cls()

        def to(self, device: str) -> "_FakeVisionModel":
            recorded["device"] = device
            return self

        def eval(self) -> "_FakeVisionModel":
            return self

        def __call__(self, pixel_values: _FakeTensor) -> types.SimpleNamespace:
            return types.SimpleNamespace(pooler_output=pixel_values)

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoImageProcessor = _FakeProcessor
    fake_transformers.SiglipVisionModel = _FakeVisionModel

    class _FakeUMAP:
        def __init__(self, n_components: int = 3, random_state: int | None = None, **kwargs) -> None:
            self.n_components = n_components
            self.random_state = random_state

        def fit_transform(self, x: np.ndarray) -> np.ndarray:
            recorded["umap_fit"] += 1
            return np.asarray(x, dtype=np.float64)[:, : self.n_components]

        def transform(self, x: np.ndarray) -> np.ndarray:
            return np.asarray(x, dtype=np.float64)[:, : self.n_components]

    fake_umap = types.ModuleType("umap")
    fake_umap.UMAP = _FakeUMAP

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "umap", fake_umap)

    red_crops = [_jersey_crop((20, 20, 210)) for _ in range(5)]
    blue_crops = [_jersey_crop((210, 40, 20)) for _ in range(5)]

    # device="cuda" should gracefully resolve to "cpu" when CUDA is unavailable
    clf = TeamClassifier(method="siglip", device="cuda", batch_size=4, random_state=42)
    clf.fit(red_crops + blue_crops)
    preds = clf.predict(red_crops[:2] + blue_crops[:2])

    assert recorded["processor_id"] == "google/siglip-base-patch16-224"
    assert recorded["model_id"] == "google/siglip-base-patch16-224"
    assert recorded["device"] == "cpu"
    assert recorded["batch_sizes"][:3] == [4, 4, 2]
    assert recorded["umap_fit"] == 1
    assert preds[0] == preds[1] and preds[2] == preds[3] and preds[0] != preds[2]
    hex0, hex1 = clf.team_hex_colors()
    assert hex0 != hex1 and hex0.startswith("#") and hex1.startswith("#")

    # Small valid sample (n=3 < 5) skips UMAP cleanly without eigsh crash
    small_clf = TeamClassifier(method="siglip", device="cpu", batch_size=2).fit(
        [red_crops[0], red_crops[1], blue_crops[0]]
    )
    small_preds = small_clf.predict([red_crops[0], blue_crops[0]])
    assert small_preds[0] != small_preds[1]


def test_infer_attack_direction_high_confidence_from_gk_and_backline():
    rows = []
    for f in range(10):
        # GK near left goal (x=6), Team 0 backline closer to left (x=18..35), Team 1 higher (x=45..70)
        rows.append({
            "frame_idx": f, "time_s": f / 25.0, "entity_type": "goalkeeper",
            "track_id": 99, "raw_team_id": -1, "x_raw": 6.0, "y_raw": 34.0, "homography_valid": True,
        })
        for i, x in enumerate([18.0, 22.0, 30.0, 35.0]):
            rows.append({
                "frame_idx": f, "time_s": f / 25.0, "entity_type": "player",
                "track_id": i, "raw_team_id": 0, "x_raw": x, "y_raw": 20.0 + i * 8, "homography_valid": True,
            })
        for i, x in enumerate([45.0, 52.0, 60.0, 70.0]):
            rows.append({
                "frame_idx": f, "time_s": f / 25.0, "entity_type": "player",
                "track_id": 10 + i, "raw_team_id": 1, "x_raw": x, "y_raw": 20.0 + i * 8, "homography_valid": True,
            })
    df = pd.DataFrame(rows)
    res = infer_clip_attack_direction(df, min_gk_frames=5)
    assert isinstance(res, AttackDirectionInference)
    assert res.team_0_attack_dir == "left_to_right"
    assert res.direction_confidence == "high"
    assert res.direction_reason == "gk_and_backline"
    updated = assign_goalkeeper_teams(df, res.team_0_attack_dir)
    assert (updated.loc[updated["entity_type"] == "goalkeeper", "raw_team_id"] == 0).all()
    # Original df must not be mutated
    assert (df.loc[df["entity_type"] == "goalkeeper", "raw_team_id"] == -1).all()


def test_infer_attack_direction_right_gk_and_non_circularity():
    rows = []
    for f in range(8):
        # Right goal GK (x=99) with deliberately misleading pre-filled raw_team_id=1 must be ignored
        rows.append({
            "frame_idx": f, "time_s": f / 25.0, "entity_type": "goalkeeper",
            "track_id": 99, "raw_team_id": 1, "x_raw": 99.0, "y_raw": 34.0, "homography_valid": True,
        })
        # Team 0 defends right end (backline 80..90), Team 1 attacks toward right (55..70)
        for i, x in enumerate([76.0, 82.0, 86.0, 90.0]):
            rows.append({
                "frame_idx": f, "time_s": f / 25.0, "entity_type": "player",
                "track_id": i, "raw_team_id": 0, "x_raw": x, "y_raw": 20.0 + i * 8, "homography_valid": True,
            })
        for i, x in enumerate([50.0, 58.0, 64.0, 70.0]):
            rows.append({
                "frame_idx": f, "time_s": f / 25.0, "entity_type": "player",
                "track_id": 10 + i, "raw_team_id": 1, "x_raw": x, "y_raw": 20.0 + i * 8, "homography_valid": True,
            })
    df = pd.DataFrame(rows)
    res = infer_clip_attack_direction(df, min_gk_frames=5)
    assert res.team_0_attack_dir == "right_to_left"
    assert res.direction_confidence == "high"
    assert res.direction_reason == "gk_and_backline"

    updated = assign_goalkeeper_teams(df, res.team_0_attack_dir)
    assert (updated.loc[updated["entity_type"] == "goalkeeper", "raw_team_id"] == 0).all()


def test_infer_attack_direction_dual_gks_agreement_and_contradiction():
    # Case 1: Both GKs visible and both ends agree -> high confidence
    agree_rows = []
    for f in range(6):
        agree_rows.append({"frame_idx": f, "entity_type": "goalkeeper", "raw_team_id": -1, "x_raw": 5.0, "y_raw": 34.0, "homography_valid": True})
        agree_rows.append({"frame_idx": f, "entity_type": "goalkeeper", "raw_team_id": -1, "x_raw": 99.0, "y_raw": 34.0, "homography_valid": True})
        for x in (20.0, 28.0, 35.0):
            agree_rows.append({"frame_idx": f, "entity_type": "player", "raw_team_id": 0, "x_raw": x, "y_raw": 30.0, "homography_valid": True})
        for x in (68.0, 76.0, 85.0):
            agree_rows.append({"frame_idx": f, "entity_type": "player", "raw_team_id": 1, "x_raw": x, "y_raw": 38.0, "homography_valid": True})
    res_agree = infer_clip_attack_direction(pd.DataFrame(agree_rows), min_gk_frames=5)
    assert res_agree.team_0_attack_dir == "left_to_right"
    assert res_agree.direction_confidence == "high"
    assert res_agree.direction_reason == "gk_and_backline"

    # Case 2: Both GKs visible, but Team 0 brackets Team 1 (contradictory backlines) -> low confidence
    contra_rows = []
    for f in range(6):
        contra_rows.append({"frame_idx": f, "entity_type": "goalkeeper", "raw_team_id": -1, "x_raw": 5.0, "y_raw": 34.0, "homography_valid": True})
        contra_rows.append({"frame_idx": f, "entity_type": "goalkeeper", "raw_team_id": -1, "x_raw": 99.0, "y_raw": 34.0, "homography_valid": True})
        for x in (15.0, 50.0, 90.0):
            contra_rows.append({"frame_idx": f, "entity_type": "player", "raw_team_id": 0, "x_raw": x, "y_raw": 30.0, "homography_valid": True})
        for x in (45.0, 50.0, 55.0):
            contra_rows.append({"frame_idx": f, "entity_type": "player", "raw_team_id": 1, "x_raw": x, "y_raw": 38.0, "homography_valid": True})
    res_contra = infer_clip_attack_direction(pd.DataFrame(contra_rows), min_gk_frames=5)
    assert res_contra.direction_confidence == "low"
    assert res_contra.direction_reason == "midfield_heuristic"


def test_infer_attack_direction_midfield_clip_without_gk_returns_low_confidence():
    rows = []
    for f in range(15):
        rows.append({
            "frame_idx": f, "time_s": f / 25.0, "entity_type": "player",
            "track_id": 1, "raw_team_id": 0, "x_raw": 42.0 + f * 0.2, "y_raw": 30.0, "homography_valid": True,
        })
        rows.append({
            "frame_idx": f, "time_s": f / 25.0, "entity_type": "player",
            "track_id": 2, "raw_team_id": 1, "x_raw": 62.0 + f * 0.2, "y_raw": 38.0, "homography_valid": True,
        })
        rows.append({
            "frame_idx": f, "time_s": f / 25.0, "entity_type": "ball",
            "track_id": -1, "raw_team_id": -1, "x_raw": 43.0 + f * 0.5, "y_raw": 30.0, "homography_valid": True,
        })
    res = infer_clip_attack_direction(pd.DataFrame(rows), min_gk_frames=5)
    assert res.direction_confidence == "low"
    assert res.direction_reason == "midfield_heuristic"
    assert res.team_0_attack_dir == "left_to_right"

    # Ball proximity tie-breaker when outfield mean x is equal: Team 0 dribbles left -> right_to_left
    tie_rows = []
    for f in range(10):
        tie_rows.append({"frame_idx": f, "entity_type": "player", "raw_team_id": 0, "x_raw": 52.5 - f * 0.4, "y_raw": 34.0, "homography_valid": True})
        tie_rows.append({"frame_idx": f, "entity_type": "player", "raw_team_id": 1, "x_raw": 52.5 - f * 0.4, "y_raw": 45.0, "homography_valid": True})
        tie_rows.append({"frame_idx": f, "entity_type": "ball", "raw_team_id": -1, "x_raw": 52.0 - f * 0.4, "y_raw": 34.0, "homography_valid": True})
    res_tie = infer_clip_attack_direction(pd.DataFrame(tie_rows), min_gk_frames=5)
    assert res_tie.direction_confidence == "low"
    assert res_tie.direction_reason == "midfield_heuristic"
    assert res_tie.team_0_attack_dir == "right_to_left"

    # Strong outfield x-ordering (Team 0 on right) is not flipped by a short backward pass
    backpass_rows = []
    for f in range(10):
        backpass_rows.append({"frame_idx": f, "entity_type": "player", "raw_team_id": 0, "x_raw": 65.0, "y_raw": 34.0, "homography_valid": True})
        backpass_rows.append({"frame_idx": f, "entity_type": "player", "raw_team_id": 1, "x_raw": 35.0, "y_raw": 34.0, "homography_valid": True})
        backpass_rows.append({"frame_idx": f, "entity_type": "ball", "raw_team_id": -1, "x_raw": 65.0 + f * 0.25, "y_raw": 34.0, "homography_valid": True})
    res_bp = infer_clip_attack_direction(pd.DataFrame(backpass_rows), min_gk_frames=5)
    assert res_bp.direction_confidence == "low"
    assert res_bp.direction_reason == "midfield_heuristic"
    assert res_bp.team_0_attack_dir == "right_to_left"


def test_infer_attack_direction_ignores_invalid_homography_single_team_and_empty_tracks():
    # GK rows exist, but homography_valid=False -> must fall back to low confidence
    rows = []
    for f in range(8):
        rows.append({"frame_idx": f, "entity_type": "goalkeeper", "raw_team_id": -1, "x_raw": 5.0, "y_raw": 34.0, "homography_valid": False})
        rows.append({"frame_idx": f, "entity_type": "player", "raw_team_id": 0, "x_raw": 25.0, "y_raw": 34.0, "homography_valid": True})
        rows.append({"frame_idx": f, "entity_type": "player", "raw_team_id": 1, "x_raw": 65.0, "y_raw": 34.0, "homography_valid": True})
    res_inv = infer_clip_attack_direction(pd.DataFrame(rows), min_gk_frames=5)
    assert res_inv.direction_confidence == "low"
    assert res_inv.direction_reason == "midfield_heuristic"

    # Only 1 outfield team visible despite valid GK -> falls back to low confidence
    one_team = [
        {"frame_idx": f, "entity_type": "goalkeeper", "raw_team_id": -1, "x_raw": 5.0, "y_raw": 34.0, "homography_valid": True}
        for f in range(6)
    ] + [
        {"frame_idx": f, "entity_type": "player", "raw_team_id": 0, "x_raw": 25.0, "y_raw": 34.0, "homography_valid": True}
        for f in range(6)
    ]
    res_one = infer_clip_attack_direction(pd.DataFrame(one_team), min_gk_frames=5)
    assert res_one.direction_confidence == "low"
    assert res_one.direction_reason == "midfield_heuristic"

    # Duplicate GK detections on a single frame do not satisfy min_gk_frames=5 distinct frames
    dup_frame_gk = [
        {"frame_idx": 0, "entity_type": "goalkeeper", "raw_team_id": -1, "x_raw": 6.0, "y_raw": 34.0, "homography_valid": True}
        for _ in range(10)
    ] + [
        {"frame_idx": 0, "entity_type": "player", "raw_team_id": 0, "x_raw": 20.0, "y_raw": 34.0, "homography_valid": True},
        {"frame_idx": 0, "entity_type": "player", "raw_team_id": 1, "x_raw": 70.0, "y_raw": 34.0, "homography_valid": True},
    ]
    res_dup = infer_clip_attack_direction(pd.DataFrame(dup_frame_gk), min_gk_frames=5)
    assert res_dup.direction_confidence == "low"
    assert res_dup.direction_reason == "midfield_heuristic"

    # Ambiguous overlapping backlines (< 2m margin) despite valid GK -> falls back to low confidence
    ambig_rows = []
    for f in range(6):
        ambig_rows.append({"frame_idx": f, "entity_type": "goalkeeper", "raw_team_id": -1, "x_raw": 6.0, "y_raw": 34.0, "homography_valid": True})
        ambig_rows.append({"frame_idx": f, "entity_type": "player", "raw_team_id": 0, "x_raw": 20.0, "y_raw": 30.0, "homography_valid": True})
        ambig_rows.append({"frame_idx": f, "entity_type": "player", "raw_team_id": 1, "x_raw": 20.5, "y_raw": 38.0, "homography_valid": True})
    res_ambig = infer_clip_attack_direction(pd.DataFrame(ambig_rows), min_gk_frames=5)
    assert res_ambig.direction_confidence == "low"
    assert res_ambig.direction_reason == "midfield_heuristic"

    # Empty DataFrame never crashes
    res_empty = infer_clip_attack_direction(pd.DataFrame())
    assert res_empty.direction_confidence == "low"
    assert res_empty.direction_reason == "midfield_heuristic"
    assert res_empty.team_0_attack_dir in {"left_to_right", "right_to_left"}


def test_assign_goalkeeper_teams_goal_zones_midfield_nan_invalid_and_exports():
    df = pd.DataFrame([
        {"frame_idx": 0, "entity_type": "goalkeeper", "raw_team_id": -1, "x_raw": 8.0, "y_raw": 34.0, "homography_valid": True},
        {"frame_idx": 1, "entity_type": "goalkeeper", "raw_team_id": -1, "x_raw": 96.0, "y_raw": 34.0, "homography_valid": True},
        {"frame_idx": 2, "entity_type": "goalkeeper", "raw_team_id": -1, "x_raw": 52.0, "y_raw": 34.0, "homography_valid": True},
        {"frame_idx": 3, "entity_type": "goalkeeper", "raw_team_id": -1, "x_raw": np.nan, "y_raw": 34.0, "homography_valid": True},
        {"frame_idx": 4, "entity_type": "goalkeeper", "raw_team_id": -1, "x_raw": 5.0, "y_raw": 34.0, "homography_valid": False},
        {"frame_idx": 5, "entity_type": "player", "raw_team_id": 1, "x_raw": 10.0, "y_raw": 34.0, "homography_valid": True},
        {"frame_idx": 6, "entity_type": "referee", "raw_team_id": -1, "x_raw": 10.0, "y_raw": 34.0, "homography_valid": True},
    ])

    ltr = assign_goalkeeper_teams(df, "left_to_right")
    assert ltr["raw_team_id"].tolist() == [0, 1, -1, -1, -1, 1, -1]

    rtl = assign_goalkeeper_teams(df, "right_to_left")
    assert rtl["raw_team_id"].tolist() == [1, 0, -1, -1, -1, 1, -1]

    # Unsigned integer raw_team_id safely promotes to signed int64 so -1 never wraps
    uint_df = pd.DataFrame({
        "frame_idx": [0, 1],
        "entity_type": ["goalkeeper", "goalkeeper"],
        "raw_team_id": np.array([0, 1], dtype=np.uint8),
        "x_raw": [50.0, 8.0],
        "homography_valid": [True, True],
    })
    uint_out = assign_goalkeeper_teams(uint_df, "left_to_right")
    assert uint_out["raw_team_id"].tolist() == [-1, 0]

    with pytest.raises(ValueError, match="team_0_attack_dir"):
        assign_goalkeeper_teams(df, "up_to_down")

    # Top-level exports match module symbols
    assert TopLevelTeamClassifier is TeamClassifier
    assert TopLevelAttackDirectionInference is AttackDirectionInference
    assert top_level_infer_clip_attack_direction is infer_clip_attack_direction
    assert top_level_assign_goalkeeper_teams is assign_goalkeeper_teams
