# %% [markdown]
# # Phase 2 — DenseNet-121 (TorchXRayVision) Fine-Tune | Explainable Pneumonia Detector
#
# **What this notebook does:**
# 1. Loads the SAME stratified split as Phase 1 (`splits.csv`, uploaded as a Kaggle Dataset input).
# 2. Fine-tunes DenseNet-121 with TorchXRayVision chest-X-ray-pretrained weights
#    (PRD TR-002): input is 1-channel grayscale, values in [0,1] (torchxrayvision convention).
#    Classification head = PRD section 7.3: Linear(1024,256) -> ReLU -> Dropout(0.3) -> Linear(256,2).
#    Early feature blocks are frozen; AdamW lr=1e-4, wd=1e-2, class-weighted CE.
# 3. Evaluates on the untouched test split and produces the BASELINE vs PRIMARY comparison
#    (accuracy, recall, ROC-AUC, confusion matrices) -> `comparison_report.json` + plot.
# 4. Checkpoint selection = best val ROC-AUC among epochs that meet the PRD recall
#    target (>= 0.90). A plain "best val recall" rule is DEGENERATE on this
#    3:1-imbalanced dataset (an all-PNEUMONIA predictor trivially has recall 1.0):
#    the first run saved the epoch-1 model and then predicted PNEUMONIA for every
#    test image (accuracy 0.73, AUC 0.63). Do not revert to recall-only selection.
#
# **Kaggle settings required:**
# - Accelerator = GPU (T4 x2 or P100)
# - Internet = **ON** (needed: `pip install torchxrayvision` + pretrained weight download)
# - Inputs: the pneumonia dataset (as in Phase 1) + your uploaded `splits.csv`
#   (+ `metrics_resnet18.json` if you want the comparison table filled automatically)

# %%
import hashlib
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224
BATCH_SIZE = 64
EPOCHS = 8
LR = 1e-4
WEIGHT_DECAY = 1e-2
CLASSES = ["NORMAL", "PNEUMONIA"]  # 0 = Normal, 1 = Pneumonia

OUT = Path("/kaggle/working")
print(f"PyTorch {torch.__version__} | device: {DEVICE}")

# %%
# ---- 1. Recover the EXACT Phase 1 split (splits.csv uploaded as a Dataset input) ----
splits_files = list(Path("/kaggle/input").rglob("splits.csv"))
if splits_files:
    split_df = pd.read_csv(splits_files[0])
    print(f"Loaded splits.csv from {splits_files[0].parent}")
else:
    # FALLBACK: regenerate identically (same SEED + same code as Phase 1).
    # Verify the printed test counts match Phase 1 before trusting results!
    print("WARNING: splits.csv not found — regenerating with SEED=42 (verify counts!)")
    INPUT_ROOT = next(Path("/kaggle/input").glob("chest-xray-pneumonia"))
    rows = []
    for p in INPUT_ROOT.rglob("*"):
        if p.suffix.lower() not in {".jpeg", ".jpg", ".png"}:
            continue
        cls = p.parent.name.upper()
        if cls in CLASSES:
            rows.append({"filepath": str(p), "label": cls})
    df_all = pd.DataFrame(rows)

    def file_md5(path):
        h = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    df_all["md5"] = df_all["filepath"].map(file_md5)
    df_all = df_all.drop_duplicates(subset="md5").reset_index(drop=True)
    from sklearn.model_selection import train_test_split

    tr, temp = train_test_split(df_all, test_size=0.30, stratify=df_all["label"], random_state=SEED)
    va, te = train_test_split(temp, test_size=0.5, stratify=temp["label"], random_state=SEED)
    tr, va, te = tr.assign(split="train"), va.assign(split="val"), te.assign(split="test")
    split_df = pd.concat([tr, va, te])[["filepath", "label", "split"]]

train_df = split_df[split_df["split"] == "train"]
val_df = split_df[split_df["split"] == "val"]
test_df = split_df[split_df["split"] == "test"]
for name, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
    print(f"{name:5s}: {len(d):4d} images | {dict(d['label'].value_counts())}")

# %%
# ---- 2. Datasets: torchxrayvision preprocessing convention ----
# xrv models expect GRAYSCALE 224x224 with pixel values in [0,1] (no ImageNet
# mean/std subtraction). Docs: https://github.com/mlmed/torchxrayvision
# Augmentation identical to Phase 1: rotation +-10, zoom/crop, brightness — NO flips.

train_tf = transforms.Compose(
    [
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize(256),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0)),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),  # (1, H, W) in [0,1]
    ]
)
eval_tf = transforms.Compose(
    [
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
    ]
)


class CxrDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        img = Image.open(row["filepath"])
        return self.transform(img), CLASSES.index(row["label"])


train_ds = CxrDataset(train_df, train_tf)
val_ds = CxrDataset(val_df, eval_tf)
test_ds = CxrDataset(test_df, eval_tf)

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

counts = train_df["label"].value_counts()
weights = torch.tensor(
    [len(train_df) / (2.0 * counts[c]) for c in CLASSES], dtype=torch.float32
).to(DEVICE)
print(f"Class weights (NORMAL, PNEUMONIA): {weights.tolist()}")

# %%
# ---- 3. Model: TorchXRayVision DenseNet-121 + PRD head ----
# `pip install torchxrayvision` must have run; weights download on first use.
import torchxrayvision as xrv

XRV_WEIGHTS = "densenet121-res224-all"  # trained on several CXR cohorts
backbone = xrv.models.DenseNet(weights=XRV_WEIGHTS)

# PRD 7.3 head: DenseNet features output 1024 channels
backbone.classifier = nn.Sequential(
    nn.Linear(1024, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 2),
)

# Freeze EARLY blocks of the feature extractor (PRD 7.3). We freeze by child
# index (stem + first dense block + first transition) so this works regardless
# of internal attribute names.
children = list(backbone.features.children())
n_freeze = min(6, len(children) - 1)
for child in children[:n_freeze]:
    for p in child.parameters():
        p.requires_grad = False
n_frozen = sum(p.numel() for p in backbone.features.parameters() if not p.requires_grad)
n_total = sum(p.numel() for p in backbone.features.parameters())
print(f"Froze {n_freeze}/{len(children)} early feature blocks ({n_frozen/1e6:.1f}M of {n_total/1e6:.1f}M params)")


class DenseNetBinary(nn.Module):
    """Wraps the xrv DenseNet so OUR head returns raw logits.

    Replicates the standard DenseNet forward (features -> ReLU -> global avg
    pool -> classifier) and deliberately does NOT go through
    `backbone.forward`, which applies a multi-label sigmoid — wrong for our
    2-class head. Verify against the current source if the library updates:
    https://github.com/mlmed/torchxrayvision/blob/master/torchxrayvision/models.py
    """

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.features = backbone.features
        self.head = backbone.classifier

    def forward(self, x):
        f = self.features(x)
        f = F.relu(f)
        f = F.adaptive_avg_pool2d(f, 1).flatten(1)
        return self.head(f)


model = DenseNetBinary(backbone).to(DEVICE)

# ---- TEST-01 sanity check (1-channel variant for this model) ----
model.eval()
with torch.no_grad():
    dummy = torch.randn(1, 1, IMG_SIZE, IMG_SIZE, device=DEVICE)
    out = model(dummy)
    probs = torch.softmax(out, dim=1)
assert out.shape == (1, 2), f"TEST-01 FAIL: output shape {tuple(out.shape)}"
assert abs(probs.sum().item() - 1.0) < 1e-5, "TEST-01 FAIL: probabilities do not sum to 1"
print("TEST-01 PASS: output shape (1, 2), softmax sums to 1.0")

# %%
# ---- 4. Training loop (same recipe as Phase 1 for a fair comparison) ----
criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WEIGHT_DECAY
)


def run_epoch(loader, training: bool):
    """Returns (loss, acc, labels, hard_preds, PNEUMONIA probabilities).

    The probabilities are required for val ROC-AUC, which drives checkpoint
    selection (see selection_score below).
    """
    model.train() if training else model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    all_preds, all_labels, all_probs_pos = [], [], []
    with torch.set_grad_enabled(training):
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * imgs.size(0)
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(1)
            correct += (preds == labels).sum().item()
            total += imgs.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_probs_pos.extend(probs[:, 1].cpu().tolist())
    return loss_sum / total, correct / total, all_labels, all_preds, all_probs_pos


RECALL_TARGET = 0.90  # PRD 2.3


def selection_score(val_auc: float, val_recall: float) -> tuple[float, float]:
    """Checkpoint-selection score (PRD 2.3: recall >= 0.90 AND ROC-AUC >= 0.93).

    Lexicographic: an epoch that meets the recall target always beats one that
    does not; within a group the higher val ROC-AUC wins. A plain "best val
    recall" rule is degenerate here — an all-PNEUMONIA predictor has recall 1.0,
    so epoch 1 used to be saved and never replaced (that is exactly why the
    downloaded checkpoint labelled every test image PNEUMONIA: acc 0.73, AUC 0.63).
    AUC is threshold-free and directly targets the PRD metric.
    """
    return (1.0 if val_recall >= RECALL_TARGET else 0.0, val_auc)


best_score = (-1.0, -1.0)  # any real epoch beats this -> epoch 1 always saves once
best_epoch = 0
CKPT = OUT / "densenet121_primary.pt"
history = []

for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc, _, _, _ = run_epoch(train_dl, training=True)
    va_loss, va_acc, va_y, va_p, va_prob = run_epoch(val_dl, training=False)
    tp = sum(1 for y, p in zip(va_y, va_p) if y == 1 and p == 1)
    fn = sum(1 for y, p in zip(va_y, va_p) if y == 1 and p == 0)
    va_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    # float() cast: roc_auc_score returns numpy.float64, and PyTorch >= 2.6
    # torch.load(weights_only=True) refuses numpy globals -> UnpicklingError
    # at the final-eval cell (after all training). Keep checkpoint values plain.
    va_auc = float(roc_auc_score(va_y, va_prob))  # stratified val split has both classes
    history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                    "val_loss": va_loss, "val_acc": va_acc,
                    "val_recall_pneumonia": va_recall, "val_roc_auc": va_auc})
    print(f"Epoch {epoch}/{EPOCHS} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
          f"val loss {va_loss:.4f} acc {va_acc:.4f} recall(PNEU) {va_recall:.4f} AUC {va_auc:.4f}")

    score = selection_score(va_auc, va_recall)
    if score > best_score:
        best_score = score
        best_epoch = epoch
        torch.save(
            {
                "model_state": model.state_dict(),
                "classes": CLASSES,
                "img_size": IMG_SIZE,
                "architecture": "densenet121_xrv",
                "xrv_weights": XRV_WEIGHTS,
                "val_recall_pneumonia": va_recall,
                "val_roc_auc": va_auc,
                "selection": "max_val_auc_among_recall_ge_0.90",
                "epoch": epoch,
            },
            CKPT,
        )
        print(f"  -> saved new best checkpoint (epoch {epoch}: recall {va_recall:.4f}, AUC {va_auc:.4f})")

print(f"\nSelected checkpoint: epoch {best_epoch} | val AUC {best_score[1]:.4f} | "
      f"{'meets' if best_score[0] else 'MISSES'} the recall target {RECALL_TARGET:.2f}")
if best_score[0] < 1.0:
    print("WARNING: no epoch reached val recall >= 0.90 — the saved checkpoint may fail TEST-06!")

# %%
# ---- 5. FINAL evaluation on the untouched test split ----
# weights_only=False: this checkpoint was written by this notebook minutes ago
# (trusted). The default weights_only=True (PyTorch >= 2.6) rejects any
# non-primitive value that sneaks into the dict, e.g. a numpy scalar.
model.load_state_dict(torch.load(CKPT, map_location=DEVICE, weights_only=False)["model_state"])
model.eval()

te_loss, te_acc, y_true, y_pred, probs_pos = run_epoch(test_dl, training=False)

auc = roc_auc_score(y_true, probs_pos)
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
report = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True)

print(f"\n===== TEST RESULTS (DenseNet-121 primary) =====")
print(f"Accuracy:            {te_acc:.4f}")
print(f"Recall (PNEUMONIA):  {report['PNEUMONIA']['recall']:.4f}   (target >= 0.90)")
print(f"ROC-AUC:             {auc:.4f}   (target >= 0.93)")
print(f"Confusion matrix:\n{cm}")

metrics = {
    "model": "densenet121_primary",
    "xrv_weights": XRV_WEIGHTS,
    "test_accuracy": round(te_acc, 4),
    "test_recall_pneumonia": round(report["PNEUMONIA"]["recall"], 4),
    "test_precision_pneumonia": round(report["PNEUMONIA"]["precision"], 4),
    "test_f1_pneumonia": round(report["PNEUMONIA"]["f1-score"], 4),
    "test_roc_auc": round(auc, 4),
    "confusion_matrix": cm.tolist(),
    "n_test": int(cm.sum()),
    "targets": {"recall_pneumonia": 0.90, "roc_auc": 0.93, "accuracy": 0.88},
    "best_epoch": best_epoch,
    "checkpoint_selection": "max val ROC-AUC among epochs with val recall >= 0.90",
    "training_history": history,
}
(OUT / "metrics_densenet121.json").write_text(json.dumps(metrics, indent=2))

fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, colorbar=False)
ax.set_title("DenseNet-121 primary — test confusion matrix")
fig.tight_layout()
fig.savefig(OUT / "confusion_matrix_densenet121.png", dpi=150)
plt.close(fig)

fpr, tpr, _ = roc_curve(y_true, probs_pos)
fig, ax = plt.subplots(figsize=(4.5, 4))
ax.plot(fpr, tpr, label=f"DenseNet-121 (AUC={auc:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=0.8)
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC curve — test split")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "roc_densenet121.png", dpi=150)
plt.close(fig)

# %%
# ---- 6. Baseline vs Primary comparison report (PRD US-03 / TEST-06) ----
# If metrics_resnet18.json was uploaded with splits.csv, the table fills in
# automatically; otherwise fill the baseline row by editing FALLBACK below.

baseline = {"model": "resnet18_baseline"}
resnet_files = list(Path("/kaggle/input").rglob("metrics_resnet18.json"))
if resnet_files:
    baseline.update(json.loads(resnet_files[0].read_text()))
    print(f"Loaded baseline metrics from {resnet_files[0].parent}")
else:
    FALLBACK = {"test_accuracy": 0.9291, "test_recall_pneumonia": 0.9953, "test_roc_auc": 0.9761}
    baseline.update(FALLBACK)
    print("metrics_resnet18.json not found — using hardcoded Phase 1 values")

comparison = {
    "test_set_n": int(cm.sum()),
    "baseline": {
        "model": baseline["model"],
        "accuracy": baseline["test_accuracy"],
        "recall_pneumonia": baseline["test_recall_pneumonia"],
        "roc_auc": baseline["test_roc_auc"],
    },
    "primary": {
        "model": metrics["model"],
        "accuracy": metrics["test_accuracy"],
        "recall_pneumonia": metrics["test_recall_pneumonia"],
        "roc_auc": metrics["test_roc_auc"],
    },
    "targets": metrics["targets"],
}
(OUT / "comparison_report.json").write_text(json.dumps(comparison, indent=2))

rows_t = [
    ["Accuracy", comparison["baseline"]["accuracy"], comparison["primary"]["accuracy"], 0.88],
    ["Recall (PNEUMONIA)", comparison["baseline"]["recall_pneumonia"], comparison["primary"]["recall_pneumonia"], 0.90],
    ["ROC-AUC", comparison["baseline"]["roc_auc"], comparison["primary"]["roc_auc"], 0.93],
]
print(f"\n{'Metric':22s}{'ResNet-18':>12s}{'DenseNet-121':>15s}{'Target':>10s}")
for r in rows_t:
    print(f"{r[0]:22s}{r[1]:>12.4f}{r[2]:>15.4f}{r[3]:>10.2f}")

x = np.arange(3)
width = 0.35
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(x - width / 2, [r[1] for r in rows_t], width, label="ResNet-18 (baseline)")
ax.bar(x + width / 2, [r[2] for r in rows_t], width, label="DenseNet-121 (primary)")
for i, r in enumerate(rows_t):
    ax.axhline(r[3], color="gray", ls="--", lw=0.6) if i == 0 else None
ax.set_xticks(x, [r[0] for r in rows_t])
ax.set_ylim(0.8, 1.01)
ax.set_title("Test-set performance: baseline vs primary")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "comparison_baseline_vs_primary.png", dpi=150)
plt.close(fig)

print("\nSaved to /kaggle/working:")
for f in sorted(OUT.iterdir()):
    print("  ", f.name)
