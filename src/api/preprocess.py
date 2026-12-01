"""Image intake + preprocessing for the API (PRD 5.1, TEST-04).

Validation rules (PRD 5.1): JPEG or PNG, <= 10 MB, plausible chest-X-ray
dimensions. Anything else -> InvalidImage -> HTTP 400 with a clear message.

Preprocessing MUST match the training notebooks exactly, or accuracy silently
collapses (this bit us before: single-channel JPEGs -> force RGB for the
ResNet path, grayscale [0,1] for the TorchXRayVision path).
"""
from __future__ import annotations

import base64
import io

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

# PRD 5.1: JPEG/PNG <= 10 MB
MAX_BYTES = 10 * 1024 * 1024

# "Plausible chest-X-ray dimensions": the Kermany dataset ranges from a few
# hundred px to ~3000 px per side; anything outside these bounds (or wider than
# 3:1 in any direction) is not a chest radiograph and is rejected (TEST-04).
MIN_SIDE = 64
MAX_SIDE = 4096
MAX_ASPECT = 3.0

JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class InvalidImage(ValueError):
    """User-facing validation failure -> HTTP 400 (TEST-04)."""


def decode_base64(payload: str) -> bytes:
    """Strict base64 decode; accepts an optional data-URL prefix."""
    s = payload.strip()
    if s.startswith("data:"):
        comma = s.find(",")
        if comma == -1 or ";base64" not in s[:comma]:
            raise InvalidImage("image must be base64-encoded (data-URL must contain ';base64')")
        s = s[comma + 1 :]
    try:
        return base64.b64decode(s, validate=True)
    except Exception as exc:  # binascii.Error and friends
        raise InvalidImage("image is not valid base64") from exc


def validate_image_bytes(data: bytes) -> Image.Image:
    """Check size + magic bytes + decodability + plausible dimensions (TEST-04)."""
    if len(data) > MAX_BYTES:
        raise InvalidImage(f"image is {len(data) / 1e6:.1f} MB; the limit is 10 MB")
    if not (data.startswith(JPEG_MAGIC) or data.startswith(PNG_MAGIC)):
        raise InvalidImage("file is not a JPEG or PNG image")
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()  # catches truncated/corrupt files that pass the magic check
        im = Image.open(io.BytesIO(data))
        im.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImage(f"file could not be decoded as an image: {exc}") from exc
    if im.format not in ("JPEG", "PNG"):  # belt and braces; magic bytes already checked
        raise InvalidImage(f"unsupported image format {im.format!r}; only JPEG and PNG are allowed")
    w, h = im.size
    if not (MIN_SIDE <= w <= MAX_SIDE and MIN_SIDE <= h <= MAX_SIDE):
        raise InvalidImage(
            f"implausible chest-X-ray dimensions {w}x{h} "
            f"(expected each side between {MIN_SIDE} and {MAX_SIDE} px)"
        )
    aspect = max(w, h) / max(min(w, h), 1)
    if aspect > MAX_ASPECT:
        raise InvalidImage(f"implausible aspect ratio {aspect:.1f}:1 for a chest X-ray")
    return im


def decode_and_validate(payload: str) -> Image.Image:
    """base64 -> bytes -> validated PIL image. Raises InvalidImage -> 400."""
    return validate_image_bytes(decode_base64(payload))


def build_preprocess(arch: str) -> transforms.Compose:
    """Eval-time transform, mirroring the training notebooks' `eval_tf` exactly."""
    if arch == "resnet18":
        return transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    [0.485, 0.456, 0.406],  # ImageNet mean
                    [0.229, 0.224, 0.225],  # ImageNet std
                ),
            ]
        )
    if arch == "densenet121_xrv":
        return transforms.Compose(
            [
                transforms.Grayscale(num_output_channels=1),
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),  # (1, 224, 224) in [0, 1] — xrv convention
            ]
        )
    raise ValueError(f"Unknown arch {arch!r} (use 'resnet18' or 'densenet121_xrv')")


def preprocess_image(im: Image.Image, arch: str, transform: transforms.Compose) -> torch.Tensor:
    """PIL image -> (1, C, 224, 224) model input.

    The ResNet path forces 3 channels first: some dataset JPEGs are
    single-channel and PIL would otherwise feed a 1-channel tensor into a
    3-channel model (Phase 3 bug, fixed in commit abc454a).
    """
    if arch == "resnet18":
        im = im.convert("RGB")
    return transform(im).unsqueeze(0)
