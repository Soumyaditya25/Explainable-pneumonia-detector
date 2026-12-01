"""TEST-08 (PRD section 8.1) — LLM grounding.

Input:  Structured input {label: Normal, confidence: 0.97}
Expect: Generated report text contains no disease-positive language
        (e.g. "consolidation", "infiltrate") when the structured label is Normal.

Two layers, per PRD section 4 (post-generation keyword filter):
  * filter unit tests — always run, no LLM needed;
  * live LLM test   — hits Ollama (phi3.5) when reachable; skips otherwise so
    CI/dev machines without Ollama stay green. CI runs Ollama per PRD section 9.
"""
from __future__ import annotations

import pytest

from src.explain.report import (
    DISEASE_TERMS,
    build_prompt,
    find_disease_terms,
    generate_report,
    keyword_filter,
    llm_available,
)

NORMAL_INPUT = {"label": "NORMAL", "confidence": 0.97}


# ---------- prompt grounding (unit) ----------

def test_prompt_contains_only_structured_fields():
    """The LLM must see exactly the structured fields — nothing else."""
    p = build_prompt("PNEUMONIA", 0.93, "right lower lung zone")
    assert "PNEUMONIA" in p
    assert "93%" in p
    assert "right lower lung zone" in p
    # no image, no free text leakage
    assert "image" not in p.lower()
    assert "pixel" not in p.lower()


def test_prompt_normal_without_zone():
    p = build_prompt("NORMAL", 0.97, None)
    assert "NORMAL" in p
    assert "not localized" in p


# ---------- keyword filter (unit, the TEST-08 contract) ----------

def test_filter_rejects_disease_language_for_normal():
    bad = "Findings are consistent with pneumonia and consolidation."
    ok, hits = keyword_filter("NORMAL", bad)
    assert not ok
    assert "pneumonia" in hits


@pytest.mark.parametrize("term", DISEASE_TERMS)
def test_every_disease_term_is_caught(term):
    """The filter must catch each vocabulary item it declares."""
    assert term in find_disease_terms(f"some {term} here")


def test_filter_allows_clean_normal_report():
    clean = ("The model classifies this chest radiograph as NORMAL (confidence 97%). "
             "No findings requiring further description are reported.")
    ok, hits = keyword_filter("NORMAL", clean)
    assert ok and hits == []


def test_filter_ignores_pneumonia_label():
    """PNEUMONIA reports may name the condition (grounded in the label)."""
    ok, _ = keyword_filter("PNEUMONIA", "Consistent with pneumonia in the right lower zone.")
    assert ok


# ---------- live LLM path (Ollama) ----------

@pytest.mark.skipif(not llm_available(), reason="Ollama not reachable")
def test_test08_normal_report_has_no_disease_language():
    """TEST-08 proper: {label: Normal, confidence: 0.97} -> no disease terms."""
    out = generate_report(**NORMAL_INPUT)
    text = out["report"].lower()
    hits = find_disease_terms(text)
    assert not hits, f"disease-positive language leaked: {hits}\n{out['report']}"
    # must convey a negative finding (any of the safe phrasings)
    assert any(k in text for k in ("no findings", "normal", "no significant")), out["report"]


@pytest.mark.skipif(not llm_available(), reason="Ollama not reachable")
def test_pneumonia_report_is_grounded():
    out = generate_report("PNEUMONIA", 0.93, "right lower lung zone")
    text = out["report"].lower()
    assert "pneumonia" in text
    assert "right lower lung zone" in text, "must reference the given lung zone"
    # must not invent findings outside the structured fields
    for invented in ("pleural effusion", "pneumothorax", "fracture"):
        assert invented not in text


@pytest.mark.skipif(not llm_available(), reason="Ollama not reachable")
def test_report_via_api(client=None):
    """End-to-end through FastAPI /report with the real LLM."""
    from fastapi.testclient import TestClient

    from src.api.main import app

    with TestClient(app) as c:
        r = c.post("/report", json=NORMAL_INPUT)
        assert r.status_code == 200, r.text
        body = r.json()
        hits = find_disease_terms(body["report"].lower())
        assert not hits, f"TEST-08 violated: {hits}"
        assert body["stub"] is False, body
        assert body["model"] == "phi3.5"
