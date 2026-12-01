"""Checkpoint loading for the API (PRD TR-001: models load ONCE at startup,
never per-request).

Both architectures rebuild the exact training-time model, then load the state
dict from data/checkpoints/*.pt. The DenseNet backbone is built with
`weights=None` so no torchxrayvision download is needed — our checkpoint
already contains every parameter.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

DEFAULT_CHECKPOINT = Path("data/checkpoints/densenet/densenet121_primary.pt")

# NOTE: the PRD's *primary* model is densenet121. Its current checkpoint
# (data/checkpoints/densenet/densenet121_primary.pt) is healthy — epoch 8,
# selected on val AUC among epochs with recall >= 0.90; accuracy 0.936,
# recall 0.995, ROC-AUC 0.985 (see metrics_densenet121.json). The API still
# serves DenseNet by default; set PNEUMONIA_CHECKPOINT to compare another
# checkpoint. Architecture and classes are read from checkpoint metadata.


class DenseNetBinary(nn.Module):
    """xrv DenseNet features -> ReLU -> global avg pool -> 2-class head.

    Mirrors notebooks/densenet121_primary_cells.py. Deliberately bypasses
    backbone.forward, which applies a multi-label sigmoid — wrong for our
    2-class logits head.
    """

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.features = backbone.features
        self.head = backbone.classifier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)
        f = F.relu(f)
        f = F.adaptive_avg_pool2d(f, 1).flatten(1)
        return self.head(f)


def build_model(arch: str) -> nn.Module:
    """Rebuild the training-time architecture (weights are loaded separately)."""
    if arch == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(512, 2)  # same head as notebooks/resnet18_baseline.ipynb
        return m
    if arch == "densenet121_xrv":
        import torchxrayvision as xrv

        backbone = xrv.models.DenseNet(weights=None)  # no download: arch only
        backbone.classifier = nn.Sequential(  # PRD 7.3 head
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2),
        )
        return DenseNetBinary(backbone)
    raise ValueError(f"Unknown arch {arch!r} in checkpoint (use 'resnet18' or 'densenet121_xrv')")


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    """Load a .pt checkpoint -> (eval-mode model, metadata dict).

    Metadata keys come from the checkpoint itself: architecture, classes,
    img_size, epoch, ...
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"checkpoint not found: {path} — download it from the Kaggle "
            "notebook Output tab into data/checkpoints/ "
            "(see HANDOFF / README 'Checkpoints')"
        )
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model_state", "architecture", "classes"):
        if key not in ckpt:
            raise KeyError(f"checkpoint {path} is missing required key {key!r}")
    model = build_model(ckpt["architecture"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    meta = {
        "architecture": ckpt["architecture"],
        "classes": list(ckpt["classes"]),
        "img_size": int(ckpt.get("img_size", 224)),
        "epoch": ckpt.get("epoch"),
        "checkpoint": str(path),
    }
    return model, meta
