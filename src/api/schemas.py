"""Pydantic request/response contracts for the FastAPI backend (PRD section 5.1).

IMPORTANT (PRD 5.1): endpoints take JSON with a BASE64-ENCODED image, not
multipart/form-data. File validation (JPEG/PNG, <= 10 MB, plausible chest-X-ray
dimensions) happens after decoding; invalid input -> HTTP 400 (TEST-04).
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class ImageRequest(BaseModel):
    """POST body for /predict and /explain."""

    image: str = Field(
        ...,
        description="Base64-encoded JPEG/PNG image. A data-URL prefix "
        "('data:image/png;base64,...') is accepted and stripped.",
        examples=["<base64 string>"],
    )
    clinic_id: int | None = Field(
        None,
        description="Optional reporting clinic (geocoded CLINICS id). When set, "
        "the prediction is logged to PostGIS geocoded to that clinic and the "
        "response carries the clinic region's outbreak cluster count (Feature 5).",
    )


class LungZone(BaseModel):
    """Lung-zone fields derived from the Grad-CAM centroid (feeds the LLM prompt)."""

    centroid: list[float] = Field(..., description="[cx, cy] in fractional image coords")
    laterality: str = Field(..., description="'left' | 'right' | 'bilateral'")
    vertical_zone: str = Field(..., description="'upper' | 'middle' | 'lower'")
    label: str = Field(..., description="e.g. 'right lower lung zone'")


class PredictResponse(BaseModel):
    """TEST-03 contract: 200 with at least {label, confidence}."""

    label: str = Field(..., description="'NORMAL' or 'PNEUMONIA'")
    confidence: float = Field(..., ge=0.0, le=1.0)
    model: str = Field(..., description="checkpoint filename that produced the prediction")
    latency_ms: float = Field(..., description="server-side inference time in ms")
    cluster_cases: int | None = Field(
        None,
        description="Outbreak-cluster case count for the reporting clinic's "
        "region (null when no clinic selected or PostGIS unavailable).",
    )


class ExplainResponse(PredictResponse):
    """/explain = /predict + Grad-CAM heatmap (base64 PNG) + lung-zone fields."""

    heatmap_png_base64: str = Field(..., description="224x224 RGB overlay PNG, base64")
    lung_zone: LungZone
    lung_bbox_fraction: float = Field(
        ..., ge=0.0, le=1.0, description="fraction of CAM energy inside the lung-field bbox"
    )
    low_confidence_explanation: bool = Field(
        ..., description="True when the CAM falls mostly outside the lung fields (PRD US-02)"
    )


class ReportRequest(BaseModel):
    """POST body for /report: the CNN's structured findings only (PRD: the report
    must be grounded in these fields, never in raw pixels or free text)."""

    label: str = Field(..., description="'NORMAL' or 'PNEUMONIA'")
    confidence: float | None = Field(None, ge=0.0, le=1.0)
    lung_zone: LungZone | None = None


class ReportResponse(BaseModel):
    report: str
    stub: bool = Field(
        False,
        description="True only when the template fallback ran (LLM down or "
        "output rejected by the TEST-08 keyword filter).",
    )
    model: str | None = Field(
        None, description="LLM that produced the text (e.g. 'phi3.5'), else null"
    )
    filtered: bool = Field(
        False, description="True when the TEST-08 filter rejected the LLM draft"
    )
    note: str = ""
