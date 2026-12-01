"""Explainability package: Grad-CAM heatmaps, lung-zone mapping, low-confidence flag."""
from .gradcam import (
    LUNG_BBOX,
    LUNG_FIELD_MIN_FRAC,
    cam_in_bbox_fraction,
    compute_lung_zone,
    explain_prediction,
    get_target_layer,
    make_overlay,
)

__all__ = [
    "LUNG_BBOX",
    "LUNG_FIELD_MIN_FRAC",
    "cam_in_bbox_fraction",
    "compute_lung_zone",
    "explain_prediction",
    "get_target_layer",
    "make_overlay",
]
