"""Regression tests for the Phase 2 checkpoint-selection criterion.

The bug: the original notebook saved the checkpoint on "best val recall". On
this 3:1-imbalanced dataset an all-PNEUMONIA predictor trivially has recall
1.0, so epoch 1 was saved and never replaced — the downloaded
`densenet121_primary.pt` therefore predicted PNEUMONIA for every image
(acc 0.73, AUC 0.63 vs PRD targets 0.88 / 0.93).

The code under test is AST-extracted from `notebooks/densenet121_primary.ipynb`
ITSELF, so these tests guard the exact artifact that runs on Kaggle — not a
local copy that could drift.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

NOTEBOOK = Path("notebooks/densenet121_primary.ipynb")


def _cell_containing(needle: str) -> str:
    nb = json.loads(NOTEBOOK.read_text())
    for cell in nb["cells"]:
        src = cell.get("source", "")
        if isinstance(src, list):  # nbformat allows str or list[str]
            src = "".join(src)
        if needle in src:
            return src
    raise AssertionError(f"no notebook cell contains {needle!r}")


@pytest.fixture(scope="module")
def selection_score():
    """(selection_score, RECALL_TARGET) extracted from the notebook source."""
    src = _cell_containing("def selection_score")
    tree = ast.parse(src)
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "selection_score":
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "RECALL_TARGET" for t in node.targets
        ):
            keep.append(node)
    assert keep, "RECALL_TARGET / selection_score missing from the notebook"
    ns: dict = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "<notebook-cell>", "exec"), ns)
    return ns["selection_score"], ns["RECALL_TARGET"]


# ---- criterion behaviour ----

def test_degenerate_epoch1_no_longer_wins(selection_score):
    """The exact historical failure: epoch 1 with recall=1.0 but AUC=0.63
    (what the broken run recorded) must lose to a healthy later epoch."""
    score, _ = selection_score
    epoch1 = score(val_auc=0.6262, val_recall=1.0)   # degenerate all-PNEUMONIA model
    epoch8 = score(val_auc=0.90, val_recall=0.9937)  # healthy epoch-8 values
    assert epoch8 > epoch1, "epoch 1 (recall 1.0, low AUC) must not win"


def test_recall_target_has_priority_over_auc(selection_score):
    """PRD 2.3 needs BOTH recall >= 0.90 and AUC >= 0.93: an epoch failing the
    recall target loses even with a great AUC."""
    score, _ = selection_score
    ineligible = score(val_auc=0.99, val_recall=0.85)
    eligible = score(val_auc=0.90, val_recall=0.95)
    assert eligible > ineligible


def test_all_ineligible_epochs_still_select_max_auc(selection_score):
    """No epoch meets the recall target -> the highest AUC wins (no crash,
    a checkpoint is always produced)."""
    score, _ = selection_score
    epochs = [score(auc, rec) for auc, rec in [(0.70, 0.50), (0.80, 0.60), (0.90, 0.85)]]
    best, best_i = (-1.0, -1.0), -1
    for i, s in enumerate(epochs):
        if s > best:  # same comparison the notebook loop uses
            best, best_i = s, i
    assert best_i == 2
    assert best[0] == 0.0  # group of epochs that MISSED the target


def test_first_epoch_always_saves(selection_score):
    """best_score starts at (-1, -1), so the first epoch always saves once."""
    score, _ = selection_score
    assert score(0.5, 1.0) > (-1.0, -1.0)


def test_recall_target_is_prd_value(selection_score):
    _, target = selection_score
    assert target == 0.90  # PRD 2.3


# ---- notebook wiring ----

def test_training_cell_records_val_auc():
    src = _cell_containing("def selection_score")
    # float() cast is REQUIRED: numpy.float64 in the checkpoint breaks
    # torch.load(weights_only=True) at the final-eval cell (PyTorch >= 2.6)
    # — this exact crash happened on Kaggle on 1 Dec 2026.
    assert "va_auc = float(roc_auc_score(va_y, va_prob))" in src
    assert '"val_roc_auc": va_auc' in src  # history feeds metrics JSON
    assert '"selection": "max_val_auc_among_recall_ge_0.90"' in src


def test_eval_loads_trusted_checkpoint_explicitly():
    """Final eval must pass weights_only=False (self-written checkpoint), so no
    non-primitive can ever crash the run after training has burned quota."""
    src = _cell_containing("FINAL evaluation")
    assert 'torch.load(CKPT, map_location=DEVICE, weights_only=False)' in src


def test_run_epoch_returns_probabilities():
    src = _cell_containing("def run_epoch")
    assert "all_probs_pos" in src
    assert (
        "return loss_sum / total, correct / total, all_labels, all_preds, all_probs_pos"
        in src
    )


def test_final_eval_unpacks_probabilities():
    src = _cell_containing("FINAL evaluation")
    assert "te_loss, te_acc, y_true, y_pred, probs_pos = run_epoch(test_dl" in src
    assert "roc_auc_score(y_true, probs_pos)" in src


def test_metrics_json_records_best_epoch():
    src = _cell_containing('"best_epoch": best_epoch')
    assert '"checkpoint_selection"' in src
