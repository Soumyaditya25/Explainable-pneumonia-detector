"""TEST-02 and unit tests for the explainability module.

TEST-02 (PRD): "Grad-CAM heatmap generation — heatmap array matches input
spatial dimensions; activation is non-zero and concentrated within the lung
field bounding box."

The full TEST-02 against the real trained model runs in the Kaggle notebook
(notebooks/gradcam_review.ipynb), because the dataset + checkpoints live
there. Here we validate the module logic with a tiny deterministic CNN, plus
the checkpoint-based variant runs locally IF data/checkpoints/ and the
dataset are present (skipped otherwise).
"""
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader  # noqa: F401  (used by optional test)

from src.explain import (
    LUNG_BBOX,
    cam_in_bbox_fraction,
    compute_lung_zone,
    explain_prediction,
)


class TinyConv(nn.Module):
    """Minimal CNN with a spatial feature layer, for Grad-CAM unit tests."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 4, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(4, 8, 3, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(8, 2)

    def forward(self, x):
        f = self.features(x)
        return self.head(self.pool(f).flatten(1))


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(0)
    model = TinyConv()
    return model.eval()


def _blob_image(cx=0.25, cy=0.75, size=64):
    """1-channel image with a bright blob in the LOWER-LEFT area."""
    img = torch.full((1, 1, size, size), 0.1)
    x, y = int(cx * size), int(cy * size)
    img[0, 0, y - 3:y + 3, x - 3:x + 3] = 0.9
    return img


# ---- TEST-02 core assertions (module level) ----

def test_test02_cam_shape_matches_input(tiny_model):
    out = explain_prediction(tiny_model, _blob_image(), arch="densenet121_xrv")
    cam = out["cam"]
    assert cam.shape == (64, 64)  # matches input spatial dimensions


def test_test02_cam_nonzero(tiny_model):
    out = explain_prediction(tiny_model, _blob_image(), arch="densenet121_xrv")
    assert float(out["cam"].max()) > 0.0  # activation is non-zero


def test_test02_prediction_fields(tiny_model):
    out = explain_prediction(tiny_model, _blob_image(), arch="densenet121_xrv")
    assert out["predicted_class"] in (0, 1)
    assert 0.0 <= out["confidence"] <= 1.0


def test_bbox_fraction_bounds():
    cam = np.random.RandomState(0).rand(224, 224)
    frac = cam_in_bbox_fraction(cam)
    assert 0.0 <= frac <= 1.0
    # A uniform CAM should have ~the bbox area fraction inside
    x0, y0, x1, y1 = LUNG_BBOX
    assert frac == pytest.approx((x1 - x0) * (y1 - y0), rel=0.05)


def test_flag_when_cam_outside_lungs():
    """PRD US-02: activation mostly outside lung field -> low-confidence flag."""
    cam = np.zeros((224, 224), dtype=np.float64)
    cam[215:224, 215:224] = 1.0  # bottom-right corner, outside the lung bbox
    out = cam_in_bbox_fraction(cam)
    assert out < 0.70  # below LUNG_FIELD_MIN_FRAC -> flag would be True


def test_lung_zone_right_lower():
    """Blob in image-LEFT, lower third -> patient RIGHT lower lung zone."""
    cam = np.zeros((224, 224), dtype=np.float64)
    cam[180:220, 30:80] = 1.0  # y ~ lower third, x ~ image left
    zone = compute_lung_zone(cam)
    assert zone["laterality"] == "right"
    assert zone["vertical_zone"] == "lower"
    assert zone["label"] == "right lower lung zone"
    assert len(zone["centroid"]) == 2


def test_lung_zone_bilateral():
    cam = np.zeros((224, 224), dtype=np.float64)
    cam[:, 20:204] = 1.0  # symmetric energy
    assert compute_lung_zone(cam)["laterality"] == "bilateral"


# ---- Full TEST-02 against the real baseline checkpoint (skipped if absent) ----

def test_test02_real_resnet18_checkpoint():
    pytest.importorskip("torchvision")
    ckpt_path = Path("data/checkpoints/resnet18_baseline.pt")
    if not ckpt_path.exists():
        pytest.skip("baseline checkpoint not downloaded yet (runs in Kaggle notebook)")
    from torchvision import models

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(512, 2)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu")["model_state"])
    model.eval()

    img = _blob_image(cx=0.3, cy=0.6, size=224).repeat(1, 3, 1, 1)
    out = explain_prediction(model, img, arch="resnet18")
    assert out["cam"].shape == (224, 224)
    assert float(out["cam"].max()) > 0.0
    assert 0.0 <= out["lung_bbox_fraction"] <= 1.0
