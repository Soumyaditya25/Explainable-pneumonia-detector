---
title: Explainable Pneumonia Detector
emoji: 🫁
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Explainable Pneumonia Detector

Chest X-ray pneumonia classifier with **Grad-CAM explanations**, a
**grounded plain-language report**, and a **PostGIS outbreak map** — the
PRD Phases 4–8 deliverable, running as a single Docker container.

[![CI](https://github.com/Soumyaditya25/Explainable-pneumonia-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/Soumyaditya25/Explainable-pneumonia-detector/actions/workflows/ci.yml)
[![Space](https://huggingface.co/spaces/Solan25/explainable-pneumonia-detector)](https://huggingface.co/spaces/Solan25/explainable-pneumonia-detector)

## What's inside

| Layer | Tech |
| --- | --- |
| Model | ResNet-18 baseline (served default), DenseNet-121 primary switchable via `PNEUMONIA_CHECKPOINT` |
| Explanation | Grad-CAM heatmap + lung-zone centroid + low-confidence explanation (PRD US-02) |
| Report | FastAPI `/report` — LLM (Ollama/phi3.5) grounded **only** in structured fields, with keyword filter, one constrained retry, and a deterministic safe fallback (TEST-08) |
| Outbreak map | PostGIS `ST_ClusterDBSCAN` clustering, 4 seeded clinics, k-anonymity suppression `< 5` cases (TEST-07) |
| UI | Next.js + React-Leaflet — upload → label/confidence/heatmap → report → clinic selector → map |

Everything is behind **one port (7860)**: Next.js serves the UI and rewrites
`/explain`, `/report`, `/clinics`, `/outbreak-map`, `/health` to the
in-container FastAPI, which talks to the in-container PostGIS.

## API

```bash
# Predict + Grad-CAM (base64 JSON contract, JPEG/PNG ≤ 10 MB)
curl -X POST https://Solan25-explainable-pneumonia-detector.hf.space/explain \
  -H 'Content-Type: application/json' \
  -d "{\"image\": \"$(base64 -w0 chest_xray.png)\"}"

# Grounded report from structured findings only
curl -X POST .../report -H 'Content-Type: application/json' \
  -d '{"label":"NORMAL","confidence":0.97,
       "lung_zone":{"centroid":[0.4,0.6],"laterality":"left",
                    "vertical_zone":"lower","label":"left lower lung zone"}}'

# Clinics + clustered outbreak map
curl .../clinics
curl .../outbreak-map
```

## Repo

Code, training notebooks, tests and the full documentation live in
[GitHub — Explainable-pneumonia-detector](https://github.com/Soumyaditya25/Explainable-pneumonia-detector).

> **Disclaimer:** research/OJT demo — not a medical device, not for clinical use.
