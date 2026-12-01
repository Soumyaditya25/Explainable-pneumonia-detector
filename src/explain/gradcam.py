"""Grad-CAM explanation module (PRD TR-003, TEST-02).

Works with both project models:
  - arch="resnet18":        raw torchvision ResNet-18 with .fc replaced (baseline)
  - arch="densenet121_xrv": DenseNetBinary wrapper (.features + .head) from Phase 2

The CAM is a 224x224 float array in [0, 1]. From it we derive:
  - the lung-zone centroid (laterality + upper/middle/lower zone) -> feeds the LLM prompt
  - the fraction of CAM energy inside the lung-field bounding box  -> drives the
    low-confidence-explanation flag (PRD US-02: "if Grad-CAM activation falls
    mostly outside the lung-field region, surface a flag").
"""
from __future__ import annotations

import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# Lung-field bounding box in fractional image coordinates (x0, y0, x1, y1).
# Lungs occupy roughly the central 80% of width and the upper 90% of height
# in AP/PA pediatric chest X-rays. Tuned during the manual review (Phase 3).
LUNG_BBOX = (0.10, 0.05, 0.90, 0.90)

# PRD US-02: flag when most of the activation is OUTSIDE the lung fields.
LUNG_FIELD_MIN_FRAC = 0.70

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def get_target_layer(model: torch.nn.Module, arch: str) -> torch.nn.Module:
    """Return the final convolutional block for Grad-CAM (PRD TR-003)."""
    if arch == "resnet18":
        return model.layer4[-1]
    if arch == "densenet121_xrv":
        features = model.features if hasattr(model, "features") else model.model.features
        return list(features.children())[-1]
    raise ValueError(f"Unknown arch: {arch!r} (use 'resnet18' or 'densenet121_xrv')")


def cam_in_bbox_fraction(cam, bbox=LUNG_BBOX) -> float:
    """Fraction of total CAM energy inside the lung-field bounding box (0..1)."""
    cam = np.asarray(cam, dtype=np.float64)
    h, w = cam.shape
    x0, y0, x1, y1 = bbox
    sub = cam[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    return float(sub.sum() / (cam.sum() + 1e-9))


def compute_lung_zone(cam, bilateral_range=(0.40, 0.60)) -> dict:
    """Energy-weighted centroid -> {laterality, vertical_zone, label, centroid}.

    Laterality note: in a standard AP/PA view the patient's RIGHT lung appears
    on the IMAGE LEFT, so image-left energy means patient-right.
    """
    cam = np.asarray(cam, dtype=np.float64)
    h, w = cam.shape
    ys, xs = np.mgrid[0:h, 0:w]
    total = cam.sum() + 1e-9
    cx = float((cam * xs).sum() / total / w)
    cy = float((cam * ys).sum() / total / h)

    left_energy = float(cam[:, : w // 2].sum() / total)  # image left
    # Standard AP/PA view: patient's RIGHT lung appears on the IMAGE LEFT.
    if left_energy > bilateral_range[1]:
        laterality = "right"
    elif left_energy < bilateral_range[0]:
        laterality = "left"
    else:
        laterality = "bilateral"

    if cy < 1 / 3:
        zone = "upper"
    elif cy < 2 / 3:
        zone = "middle"
    else:
        zone = "lower"

    if laterality == "bilateral":
        label = f"bilateral {zone} lung zones"
    else:
        label = f"{laterality} {zone} lung zone"
    return {
        "centroid": [round(cx, 3), round(cy, 3)],
        "laterality": laterality,
        "vertical_zone": zone,
        "label": label,
    }


def explain_prediction(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,  # (1, C, 224, 224), preprocessed as the model expects
    arch: str,
    target_class: int | None = None,
) -> dict:
    """Run forward + Grad-CAM for one image. Returns CAM and all derived fields."""
    model.eval()
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]
    predicted = int(probs.argmax())
    confidence = float(probs[predicted])
    tc = predicted if target_class is None else int(target_class)

    layer = get_target_layer(model, arch)
    with GradCAM(model=model, target_layers=[layer]) as cam_engine:
        cams = cam_engine(input_tensor=input_tensor, targets=[ClassifierOutputTarget(tc)])
    cam = cams[0]  # (H, W) float in [0, 1]

    frac = cam_in_bbox_fraction(cam)
    return {
        "cam": cam,
        "predicted_class": predicted,
        "confidence": confidence,
        "target_class": tc,
        "lung_zone": compute_lung_zone(cam),
        "lung_bbox_fraction": round(frac, 4),
        "low_confidence_explanation": bool(frac < LUNG_FIELD_MIN_FRAC),
    }


def make_overlay(input_tensor: torch.Tensor, cam, arch: str):
    """Return a uint8 RGB overlay (heatmap on the 224x224 image) for display/saving."""
    t = input_tensor[0].detach().cpu().float()
    if t.shape[0] == 1:  # torchxrayvision grayscale convention: values in [0, 1]
        rgb = t.repeat(3, 1, 1)
    elif arch == "resnet18":  # undo ImageNet normalization for display
        rgb = (t * IMAGENET_STD + IMAGENET_MEAN).clamp(0, 1)
    else:
        rgb = t.clamp(0, 1)
    img = rgb.permute(1, 2, 0).numpy()
    return show_cam_on_image(img, np.asarray(cam, dtype=np.float32), use_rgb=True)
