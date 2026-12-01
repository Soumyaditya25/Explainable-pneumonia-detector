"""Feature 4 — grounded LLM radiology report generation (PRD sections 4, 5.1).

The LLM receives ONLY the CNN's structured findings (label, confidence,
lung-zone) — never the raw image — and is instructed to rephrase, not
diagnose. A post-generation keyword filter (TEST-08) rejects any draft that
contains disease-positive vocabulary when the structured label is NORMAL;
one constrained retry is attempted, then a deterministic safe template.

Backends:
  * Ollama (default) at OLLAMA_HOST, model PNEUMONIA_LLM_MODEL (phi3.5 per PRD)
  * deterministic template fallback when Ollama is unreachable (stub=True)

Latency note (PRD 2.3): report generation is explicitly excluded from the
2-second inference budget; it runs as a separate /report call.
"""
from __future__ import annotations

import logging
import os

import httpx

log = logging.getLogger(__name__)

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
LLM_MODEL = os.environ.get("PNEUMONIA_LLM_MODEL", "phi3.5")
GENERATE_TIMEOUT_S = float(os.environ.get("PNEUMONIA_LLM_TIMEOUT", "60"))

# Disease-positive vocabulary that must NEVER appear when label == NORMAL
# (PRD TEST-08). Kept lowercase; matching is done on the lowercased report.
DISEASE_TERMS = (
    "pneumonia", "consolidation", "infiltrate", "infiltrates", "opacity",
    "opacities", "effusion", "pneumothorax", "nodule", "mass", "lesion",
    "atelectasis", "edema", "cavitat", "hilar enlargement", "abnormal",
    "suspicious", "compatible with", "consistent with", "suggestive of",
    "cannot rule out", "concerning for", "cardiomegaly",
)

_SYSTEM = (
    "You are a radiology report assistant. Rephrase the STRUCTURED FINDINGS "
    "given by a CNN model into one short radiology-style paragraph (2-3 "
    "sentences) for a reporting clinician. Rules: (1) Use ONLY the fields "
    "provided — never invent findings, laterality, or observations. "
    "(2) If the label is NORMAL: do not mention any disease, abnormality, "
    "finding, or differential — not even in negated form. FORBIDDEN words/"
    "forms: pneumonia, consolidation, infiltrate, opacity, effusion, "
    "pneumothorax, nodule, mass, lesion, atelectasis, edema, abnormal, "
    "cardiomegaly, cannot rule out, suspicious, compatible with, suggestive "
    "of. Say only that no findings are reported by the model. "
    "(3) If the label is PNEUMONIA, you may name pneumonia and reference "
    "only the given lung zone and confidence. (4) No preamble, no bullet "
    "points, no headings."
)


def build_prompt(label: str, confidence: float | None, zone_label: str | None) -> str:
    """Grounding prompt: the LLM sees exactly these fields, nothing else."""
    lines = [f"Label: {label}"]
    if confidence is not None:
        lines.append(f"Confidence: {confidence:.0%}")
    lines.append(f"Grad-CAM lung zone: {zone_label or 'not localized'}")
    return "\n".join(lines)


def find_disease_terms(text: str) -> list[str]:
    """Return disease-positive terms present in text (TEST-08 filter)."""
    low = text.lower()
    return [t for t in DISEASE_TERMS if t in low]


def keyword_filter(label: str, text: str) -> tuple[bool, list[str]]:
    """TEST-08: NORMAL reports must contain no disease-positive language."""
    if label != "NORMAL":
        return True, []
    hits = find_disease_terms(text)
    return (len(hits) == 0), hits


def _ollama_generate(prompt: str, system: str = _SYSTEM) -> str | None:
    """Single Ollama /api/generate call; None when the backend is down."""
    try:
        resp = httpx.post(
            f"{OLLAMA_HOST.rstrip('/')}/api/generate",
            json={
                "model": LLM_MODEL,
                "system": system,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.2, "num_predict": 220},
            },
            timeout=GENERATE_TIMEOUT_S,
        )
        resp.raise_for_status()
        text = (resp.json().get("response") or "").strip()
        return text or None
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        log.warning("Ollama unavailable (%s) — falling back to template", exc)
        return None


def template_report(label: str, confidence: float | None, zone_label: str | None) -> str:
    """Deterministic grounded fallback (also the guaranteed-safe path)."""
    conf = f" (confidence {confidence:.0%})" if confidence is not None else ""
    if label == "NORMAL":
        return (
            f"The model classifies this chest radiograph as NORMAL{conf}. "
            "No findings requiring further description are reported by the model."
        )
    zone = zone_label or "the lungs"
    return (
        f"The model classifies this chest radiograph as PNEUMONIA{conf}. "
        f"The highest Grad-CAM activation is localised to the {zone}."
    )


def generate_report(
    label: str, confidence: float | None = None, zone_label: str | None = None
) -> dict:
    """Grounded report -> {report, stub, model, note, filtered}.

    Flow: LLM draft -> keyword filter -> (fail) one stricter retry ->
    (fail) safe template. Returns stub=True only for template output.
    """
    prompt = build_prompt(label, confidence, zone_label)
    draft = _ollama_generate(prompt)

    if draft is not None:
        ok, hits = keyword_filter(label, draft)
        if not ok:
            # one constrained retry naming the violation (PRD 4: post-gen filter)
            retry_prompt = (
                f"{prompt}\n\nYour previous draft contained forbidden terms: "
                f"{', '.join(hits)}. Rewrite without them."
            )
            draft2 = _ollama_generate(retry_prompt)
            if draft2 is not None:
                ok2, hits2 = keyword_filter(label, draft2)
                if ok2:
                    draft, hits = draft2, []
                else:
                    log.warning("LLM retry still unsafe (%s) — template fallback", hits2)
                    return {
                        "report": template_report(label, confidence, zone_label),
                        "stub": True,
                        "model": None,
                        "filtered": True,
                        "note": "LLM output rejected by TEST-08 keyword filter after retry.",
                    }
        return {
            "report": draft,
            "stub": False,
            "model": LLM_MODEL,
            "filtered": False,
            "note": "Generated by local LLM from structured CNN findings only.",
        }

    return {
        "report": template_report(label, confidence, zone_label),
        "stub": True,
        "model": None,
        "filtered": False,
        "note": "Template fallback — Ollama unreachable.",
    }


def llm_available() -> bool:
    """Cheap reachability check used by /health and tests."""
    try:
        r = httpx.get(f"{OLLAMA_HOST.rstrip('/')}/api/tags", timeout=3)
        return r.status_code == 200
    except httpx.HTTPError:
        return False
