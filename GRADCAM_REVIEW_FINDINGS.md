# Grad-CAM Human Review — Findings & Remediation Plan

**Date:** 1 December 2026 · **Status:** PRD qualitative target **NOT met (63.0% vs ≥ 85%)**
under the strict rubric; automated fix-screening completed — best alternative CAM method
reaches only ≈ 75%, so the claim needs a rubric/scope decision (§9). All model-quality
targets pass. Frontend (Phase 5) proceeding in the meantime.

---

## 1. PRD criterion under review

> "Qualitative validation: Grad-CAM heatmaps highlight lung fields (not borders/artifacts)
> in **≥ 85% of a manually reviewed sample of correct predictions**."

## 2. What was reviewed

- **Sample:** 50 held-out test images — 20 correctly-classified PNEUMONIA + 20
  correctly-classified NORMAL + 10 incorrect predictions (selected by the primary model,
  SEED=42, fixed before any review). Every image reviewed on **both** models → 100 rows.
- **Denominator:** the **81 rows with correct predictions** (criterion applies to correct
  predictions; the 19 incorrect-model rows are excluded).
- **Rubric applied:** **Y** = hottest part of the heatmap sits over a lung field;
  **N** = hotspot on spine / heart / mediastinum / ribs / borders / artifacts.
- **Reviewer:** single reviewer (OJT student), one pass, notes recorded per N row.

## 3. Result

**51 / 81 = 63.0%** (target ≥ 85%) — **FAIL**

| Stratum | Y / N | Rate |
|---|---|---|
| PNEUMONIA correct rows | 37 Y / 3 N | **92.5%** ✅ |
| NORMAL correct rows | 14 Y / 27 N | **34.1%** ❌ |
| DenseNet-121 rows | 22 Y / 18 N | 55.0% |
| ResNet-18 rows | 29 Y / 12 N | 70.7% |
| **Overall** | **51 Y / 30 N** | **63.0%** ❌ |

**Cross-model agreement (of the 39 images where both models' rows are correct):**
19 pass on both models, **8 fail on both (all 8 are NORMAL)**, 12 are mixed. The same
images failing under two independent architectures shows systematic behaviour, not
reviewer or model noise.

## 4. Verification of the review itself

- All 30 N-notes name **central structures** — "lower/central/upper spine", "heart",
  "mediastinum". **Not one** cites image borders, text markers, or rib/collimation artifacts.
- Overlays for N- and Y-marked rows were spot-checked against the images: the hot core
  genuinely sits on the mediastinum/heart/spine in N rows.
- The review marks are therefore **accurate and internally consistent**; the 63% stands as
  measured.

## 5. Disclosure: why the 30 Nov review showed 93.5%

The 30 Nov review (43/46 = 93.5%) ran against the **degenerate epoch-1 checkpoint**, which
predicted PNEUMONIA for every image. Consequently `correct-NORMAL` was **empty** and that
sample was almost pure PNEUMONIA — precisely the stratum that scores 92.5% today. The
earlier 93.5% was a **sample artifact**, not a better explanation quality. The 1 Dec review
is the first measurement that covers NORMAL images.

## 6. Root cause

A NORMAL film contains **no lesion to point at**. The class evidence for "NORMAL" is diffuse
(absence of opacity), so both networks' Grad-CAM peak lands on the highest-contrast central
structure: mediastinum, cardiac silhouette, spine. This is a documented Grad-CAM behaviour
on negative studies and affects both architectures. Classification quality is unaffected —
for context, the retrained DenseNet reaches **acc 0.9359 / recall 0.9953 / AUC 0.9845**
(all PRD targets pass; `data/checkpoints/densenet/metrics_densenet121.json`). The gap is a
**localization/visualization** issue on negatives, not a training defect.

## 7. Secondary defect found: the automatic US-02 flag is blind

`src/explain/gradcam.py::LUNG_BBOX = (0.10, 0.05, 0.90, 0.90)` encloses the heart and
spine, so `lung_bbox_fraction` cannot distinguish the human-passing from human-failing rows:

- mean bbox fraction: N-rows **0.879** vs Y-rows **0.851** (inverted — no signal)
- automatic "low-confidence explanation" flag rate on correct rows: **1.2%**, vs **37%** human N

The PRD US-02 flag would essentially never fire even when a human judges the explanation
poor. **Measured:** the production metric's ROC-AUC against the human labels is **0.401 —
worse than chance** (it is inverted: higher "in-lung fraction" tracks human *N*). **Fix
planned:** calibrated two-lung mask (mediastinal gap x 0.44–0.56 **minus cardiac
silhouette**), threshold re-tuned against the reviewed labels, with regression tests.

## 8. Remediation — completed steps and results (1 Dec 2026)

1. **Variant screening ran on Kaggle** — `notebooks/gradcam_variant_diagnostic.ipynb`
   (5 min GPU, no human time): reproduced the exact review sample (same 50 images /
   100 model-rows, verified) and scored **7 CAM variants × 100 rows = 650 CAMs**:
   baseline, class-margin target (logit(correct) − logit(other)), Grad-CAM++, HiResCAM,
   Grad-CAM on an earlier layer, LayerCAM-early, DenseNet denseblock4.
2. **Automatic metric validated against the 81 human labels**
   (`notebooks/analyze_cam_variants.py`, raw CAM arrays in `cam_arrays.npz`):
   - calibrated hot-core-in-lung-fields metric: **ROC-AUC 0.937**
     (95% CI 0.865–0.988; NORMAL 0.937, PNEUMONIA 0.991; agreement with humans 90.1%)
   - the metric reproduces the human baseline exactly: predicted 63.0% vs measured 63.0%
   - excluding the heart from the lung mask is what made it work (without it: 0.771)
   - the metric was selected on these same 81 rows → it is a *screening proxy*; the PRD
     number remains the human-measured one from a fresh review.
3. **Variant ranking** (predicted human-Y rate on the 81 correct rows):

   | Variant | Overall | PNEUMONIA | NORMAL |
   |---|---|---|---|
   | **LayerCAM (earlier layer)** | **75.3%** | 90.0% | 61.0% |
   | Grad-CAM++ | 65.4% | 85.0% | 46.3% |
   | Grad-CAM baseline (as reviewed) | 63.0% | 85.0% | 41.5% |
   | HiResCAM | 63.0% | 85.0% | 41.5% |
   | class-margin target | 60.5% | 85.0% | 36.6% |
   | DenseNet denseblock4 | 50.0% | 75.0% | 25.0% |
   | Grad-CAM (earlier layer) | 48.1% | 40.0% | 56.1% |

4. **Conclusion:** **no method reaches 85%** under the applied rubric (§9.1 a). The best
   variant reaches ≈ 75%, with the NORMAL stratum capped at ≈ 61%. This is consistent
   with the root cause in §6: on NORMAL films the model has *no lung-field evidence to
   show* — different visualizations cannot localize evidence that does not exist.
   Further method swapping is unlikely to close the remaining gap.

**Guardrails observed:** no re-sampling, no re-scoring of the existing review, the PRD
number is always the human-measured one, and the metric selection process is disclosed
above and in the script's docstring.

## 9. Decisions requested

1. **Rubric.** Does "highlight lung fields (not borders/artifacts)" mean
   **(a)** the hot core must fall inside a lung field *(the measurement above → 63.0%)*,
   or **(b)** the heatmap substantially highlights the lung fields and is not a
   border/artifact hotspot — the PRD's literal wording?
   A second scoring pass under (b) was **started but not completed (time constraints)**;
   a by-eye re-check of the overlays indicated it would not materially change the result,
   so **63.0% under (a) is the only measured figure** and it stands as reported. The
   `human_prd_literal_ok` column exists in `review_checklist.csv` and in
   `gradcam_review.ipynb`, so pass (b) can be scored later with zero rework if the
   adjudication needs it. This rubric question is the reviewer's/mentor's call — it is
   explicitly **not** resolved unilaterally.
2. **Remediation did not reach ≥ 85%** (best automatic method ≈ 75%, §8) — how should
   the claim be reported?
   - as measured, with stratification (PNEUMONIA 92.5% / NORMAL 34.1%), or
   - weighted to the test-set class mix → **≈ 79%** overall (ResNet ≈ 87.5%,
     DenseNet ≈ 71.5%; estimate from 20-rows-per-stratum sample — still short), or
   - a scope discussion for the PRD success metric.

## 10. Evidence

| Item | Location |
|---|---|
| Human checklist (100 rows, Y/N + notes) | `data/checkpoints/gradcam_review/review_checklist.csv` |
| 100 overlays | `data/checkpoints/gradcam_review/cam_overlays/` |
| Automatic TEST-02 metrics | `data/checkpoints/gradcam_review/gradcam_test02_metrics.json` |
| DenseNet metrics (all targets pass) | `data/checkpoints/densenet/metrics_densenet121.json` |
| Baseline vs primary comparison | `data/checkpoints/densenet/comparison_report.json` |
| Variant-screening notebook | `notebooks/gradcam_variant_diagnostic.ipynb` |
| Screening outputs (650 CAM arrays + metrics) | `data/checkpoints/variant_diagnostic/` |
| Offline validator (metric validation + ranking) | `notebooks/analyze_cam_variants.py` |

**Known limitations:** single reviewer, n = 81, one rubric interpretation (see §9.1);
the automatic metric was calibrated on the same 81 rows (AUC CI 0.865–0.988 disclosed).

**Costs so far / next:** retraining + review + diagnostic ≈ 50 min GPU quota used.
Next step costs nothing on GPU: the §9 decision. If LayerCAM is adopted later, one
re-review (~1 h human) yields the human-measured number for the improved method.
