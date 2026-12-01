"""Validate automatic CAM metrics against the human review, then rank variants.

Run AFTER downloading the diagnostic notebook outputs:

    .venv/bin/python notebooks/analyze_cam_variants.py <downloaded_output_dir>

Inputs
------
<dir>/variant_metrics.csv, <dir>/cam_arrays.npz
    from gradcam_variant_diagnostic.ipynb
data/checkpoints/gradcam_review/review_checklist.csv
    the human Y/N labels from the 1 Dec 2026 review (the ground truth the automatic
    metric is validated against — the human review remains the final gate).

Method
------
1. Sanity: the diagnostic must have scored the SAME 50 images / 100 model-rows as
   the review (same SEED + checkpoints -> same sample).
2. **Calibrated metric** (`core_frac_calibrated`): fraction of the hot core
   (CAM >= 0.7 * max, what the reviewer sees as red) that falls inside true lung
   fields = two boxes with a mediastinal gap (x 0.44-0.56) MINUS the cardiac
   silhouette (0.44-0.72, y 0.44-0.86). The heart exclusion is what makes this
   metric work: peaks at x~0.64 sit on the heart and are judged N by humans, and
   boxes without the exclusion scored only AUC 0.77-0.84 vs 0.93+ with it.
   Calibrated against the 81 reviewed rows (2026-12-01); the human re-review of
   the winning method remains the final gate, and the PRD number is always the
   human-measured one.
3. Validation gate: AUC >= 0.80 on the BASELINE variant (gradcam_final = exactly
   what the reviewers looked at), overall and within each stratum. A bootstrap
   95% CI is printed because the metric was selected on these same 81 rows.
4. Fit a threshold on the baseline labels (best balanced accuracy), apply it to
   every variant: predicted human-Y rate on correct rows, stratified.
5. Recommend the best overall variant that keeps PNEUMONIA >= 90% (must not
   regress the stratum that already passes).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BASELINE = "gradcam_final"
PRD_TARGET = 85.0  # % of correct predictions judged "hot spot in lung fields"
GATE = 0.80        # minimum AUC for the metric to be trusted for ranking
REVIEW_CSV = Path("data/checkpoints/gradcam_review/review_checklist.csv")
IMG_SIZE = 224

# Mediastinal gap = spine column; heart = cardiac silhouette (both NOT lung fields)
GAP = (0.44, 0.56)
HEART = (0.44, 0.44, 0.72, 0.86)
LUNG_BOXES = [(0.06, 0.10, GAP[0], 0.86), (GAP[1], 0.10, 0.94, 0.86)]
CORE_REL = 0.7  # hot core = CAM >= 70% of that image's max (the visible red)


def calibrated_mask(size: int = IMG_SIZE) -> np.ndarray:
    m = np.zeros((size, size))
    for x0, y0, x1, y1 in LUNG_BOXES:
        m[int(y0 * size):int(y1 * size), int(x0 * size):int(x1 * size)] = 1.0
    hx0, hy0, hx1, hy1 = HEART
    m[int(hy0 * size):int(hy1 * size), int(hx0 * size):int(hx1 * size)] = 0.0
    return m > 0


def core_frac(cam: np.ndarray, mask: np.ndarray) -> float:
    """Fraction of the hot core inside lung fields."""
    core = cam >= CORE_REL * cam.max()
    return float(cam[core & mask].sum() / (cam[core].sum() + 1e-9))


def bootstrap_auc(y: np.ndarray, s: np.ndarray, n: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        aucs.append(roc_auc_score(y[i], s[i]))
    return tuple(np.percentile(aucs, [2.5, 97.5]).round(3))


def main(out_dir: Path) -> int:
    variants = pd.read_csv(out_dir / "variant_metrics.csv")
    review = pd.read_csv(REVIEW_CSV)
    npz_path = out_dir / "cam_arrays.npz"
    if not npz_path.exists():
        print(f"!! {npz_path} missing — download it too; the calibrated metric needs the raw CAMs")
        return 66

    # ---- 1. sample identity ----
    print(f"variant rows: {len(variants)} | variants: {sorted(variants['variant'].unique())}")
    v_pairs = set(zip(variants["image"], variants["model"]))
    r_pairs = set(zip(review["image"], review["model"]))
    if v_pairs != r_pairs:
        print(f"!! SAMPLE MISMATCH: only-diagnostic={len(v_pairs - r_pairs)}, "
              f"only-review={len(r_pairs - v_pairs)}")
        return 1
    print(f"samples match: {len(v_pairs)} image-model pairs, {variants['image'].nunique()} images")

    # ---- calibrated metric from raw CAM arrays ----
    npz = np.load(npz_path)
    variants["key"] = [
        f"{v}__{int(n):03d}__{m}"
        for v, n, m in zip(variants["variant"], variants["sample_n"], variants["model"])
    ]
    missing = [k for k in variants["key"] if k not in npz.files]
    if missing:
        print(f"!! {len(missing)} CAM arrays missing (first: {missing[0]})")
        return 65
    mask = calibrated_mask()
    variants["core_frac"] = [core_frac(npz[k].astype(np.float64) / 255.0, mask) for k in variants["key"]]

    # human labels joined onto every variant row (review CSV owns `correct`)
    lab = review[["image", "model", "correct", "human_lung_field_ok"]].copy()
    lab["human_y"] = lab["human_lung_field_ok"].astype(str).str.upper().eq("Y")
    df = variants.drop(columns=["correct"], errors="ignore").merge(
        lab, on=["image", "model"], how="left", validate="m:1"
    )
    correct = df[df["correct"]].copy()
    base = correct[correct["variant"] == BASELINE].reset_index(drop=True)
    print(f"correct rows: {len(base)} per full variant (gradcam_block4 is DenseNet-only)")

    # ---- 2. validation on what the reviewers actually saw ----
    y = base["human_y"].astype(int).values
    auc_core = roc_auc_score(y, base["core_frac"])
    lo, hi = bootstrap_auc(y, base["core_frac"].values)
    auc_lenient = roc_auc_score(y, base["lenient_frac"])
    auc_strict = roc_auc_score(y, base["strict_frac"])
    is_norm = (base["true_label"] == "NORMAL").values
    auc_core_n = roc_auc_score(y[is_norm], base["core_frac"].values[is_norm])
    auc_core_p = roc_auc_score(y[~is_norm], base["core_frac"].values[~is_norm])
    pred_core = (base["core_frac"] >= 0.5).astype(int)
    agree = (pred_core == y).mean() * 100

    print(f"\n--- metric validation vs human labels (baseline {BASELINE}, n={len(base)}) ---")
    print(f"core_frac_calibrated  AUC = {auc_core:.3f}  [95% CI {lo}-{hi}]"
          f" | NORMAL {auc_core_n:.3f} | PNEUMONIA {auc_core_p:.3f}   (gate: {GATE})")
    print(f"strict_frac (no heart exclusion) AUC = {auc_strict:.3f}")
    print(f"lenient_frac (production LUNG_BBOX) AUC = {auc_lenient:.3f}  (~0.5 = blind)")
    print(f"core_frac agreement with human Y/N at 0.5 = {agree:.1f}%")
    if min(auc_core, auc_core_n, auc_core_p) < GATE:
        print(f"!! calibrated metric below gate ({GATE}) in some stratum — do NOT rank with it.")
        return 2
    print("validated: metric separates human Y from N in BOTH strata -> safe to rank variants.")

    y_rate = base["human_y"].mean() * 100
    print(f"\nhuman baseline (gradcam_final): {y_rate:.1f}% Y (target >= {PRD_TARGET}%)")

    # ---- 3. threshold fit on baseline, applied to all variants ----
    ys = y
    scores = base["core_frac"].values
    best_thr, best_ba = 0.5, -1.0
    for thr in sorted(set(scores)):
        pred = (scores >= thr).astype(int)
        tpr = pred[ys == 1].mean() if (ys == 1).any() else 0.0
        tnr = 1 - pred[ys == 0].mean() if (ys == 0).any() else 0.0
        ba = (tpr + tnr) / 2
        if ba > best_ba:
            best_thr, best_ba = thr, ba
    print(f"threshold: core_frac >= {best_thr:.3f} (balanced accuracy {best_ba:.2f} on baseline)")

    correct["predicted_y"] = correct["core_frac"] >= best_thr
    tbl = (
        correct.groupby("variant")["predicted_y"]
        .mean().mul(100).round(1).rename("overall_pct").to_frame()
    )
    for lab_ in ("PNEUMONIA", "NORMAL"):
        s = correct[correct["true_label"] == lab_]
        tbl[f"{lab_}_pct"] = s.groupby("variant")["predicted_y"].mean().mul(100).round(1)
    tbl["mean_core_frac"] = correct.groupby("variant")["core_frac"].mean().round(3)
    tbl = tbl.sort_values("overall_pct", ascending=False)
    print(f"\n--- predicted human-Y rate on correct rows (threshold {best_thr:.3f}) ---")
    print(tbl.to_string())

    # ---- 4. recommendation ----
    eligible = tbl[tbl["PNEUMONIA_pct"] >= 90.0]
    pool = eligible if len(eligible) else tbl
    winner = pool["overall_pct"].idxmax()
    w, b = tbl.loc[winner], tbl.loc[BASELINE]
    print("\n--- recommendation ---")
    print(f"winner: {winner}  overall {w['overall_pct']}% "
          f"(PNEUMONIA {w['PNEUMONIA_pct']}%, NORMAL {w['NORMAL_pct']}%)")
    print(f"baseline proxy: {b['overall_pct']}% vs human-measured {y_rate:.1f}% "
          f"({'proxy is fair' if abs(b['overall_pct'] - y_rate) <= 5 else 'proxy off by >5pt — treat ranking as indicative'})")
    reach = w["overall_pct"] >= PRD_TARGET
    print(f"reaches PRD {PRD_TARGET}%? "
          + ("YES -> wire this method into gradcam_review, re-run, re-review."
             if reach else
             "NO -> report stratified result to mentor (see GRADCAM_REVIEW_FINDINGS.md §9)."))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(64)
    sys.exit(main(Path(sys.argv[1])))
