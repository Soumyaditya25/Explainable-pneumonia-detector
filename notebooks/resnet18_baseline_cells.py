# %% [markdown]
# # Phase 1 — ResNet-18 Baseline | Explainable Pneumonia Detector
#
# **What this notebook does (in order):**
# 1. Loads the Kaggle "Chest X-Ray Images (Pneumonia)" dataset (added as notebook Input).
# 2. Validates every file (corrupt check) and removes exact duplicates (MD5).
# 3. Creates a **stratified 70/15/15 train/val/test split** from ALL the data
#    (the original val folder has only 16 images, so it is ignored — see PRD deviation note).
#    The test split is evaluated exactly once, at the end.
# 4. Trains a ResNet-18 (ImageNet-pretrained) baseline with **class-weighted cross-entropy**
#    for the ~3:1 imbalance, and **no horizontal flips** (lung laterality matters).
# 5. Evaluates on the test split: accuracy, recall (pneumonia), precision, F1, ROC-AUC,
#    confusion matrix, ROC curve.
# 6. Saves to `/kaggle/working`: best checkpoint `.pt`, `metrics_resnet18.json`,
#    `splits.csv`, and the two plots.
#
# **Kaggle settings required:** Accelerator = GPU (T4 x2 or P100), Internet = ON (only needed
# if you add extra pip installs; this notebook needs none).

# %%
import hashlib
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save plots to files, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224
BATCH_SIZE = 64
EPOCHS = 8
LR = 1e-4          # PRD training recipe
WEIGHT_DECAY = 1e-2
VAL_FRAC = 0.15
TEST_FRAC = 0.15
CLASSES = ["NORMAL", "PNEUMONIA"]  # 0 = Normal, 1 = Pneumonia

OUT = Path("/kaggle/working")
OUT.mkdir(exist_ok=True)
print(f"PyTorch {torch.__version__} | device: {DEVICE}")

# %%
# ---- 1. Locate every image in the Kaggle input ----
# The dataset has train/val/test x NORMAL/PNEUMONIA folders. We glob everything
# and record the ORIGINAL split too, so the re-split is traceable in the report.

INPUT_ROOT = Path("/kaggle/input/chest-xray-pneumonia")
if not INPUT_ROOT.exists():
    # Fallback for local testing: point directly at a folder with train/val/test inside
    INPUT_ROOT = Path("/kaggle/input")

rows = []
for p in INPUT_ROOT.rglob("*"):
    if p.suffix.lower() not in {".jpeg", ".jpg", ".png"}:
        continue
    cls = p.parent.name.upper()          # NORMAL / PNEUMONIA
    orig_split = p.parent.parent.name.lower()  # train / val / test
    if cls in CLASSES:
        rows.append({"filepath": str(p), "label": cls, "orig_split": orig_split})

df = pd.DataFrame(rows)
assert len(df) > 0, f"No images found under {INPUT_ROOT} — check the dataset was added as Input"
print(df.groupby(["orig_split", "label"]).size())
print(f"\nTotal images found: {len(df)}")

# %%
# ---- 2. Validation: drop corrupt files and exact duplicates ----
# PRD section 6: "Handle missing/corrupted files and duplicate images (a known
# issue in the raw Kaggle release) via a validation script run once during ingestion."

def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def is_loadable(path: str) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()  # checks header integrity
        with Image.open(path) as im:  # and a full decode
            im.load()
        return True
    except Exception:
        return False

df["md5"] = df["filepath"].map(file_md5)
n_before = len(df)
df = df.drop_duplicates(subset="md5").reset_index(drop=True)
n_dupes = n_before - len(df)

df["ok"] = df["filepath"].map(is_loadable)
n_corrupt = int((~df["ok"]).sum())
df = df[df["ok"]].drop(columns="ok").reset_index(drop=True)

print(f"Dropped {n_dupes} exact duplicates and {n_corrupt} corrupt/unreadable files.")
print(f"Clean dataset size: {len(df)}")
print(df["label"].value_counts())

# %%
# ---- 3. Stratified 70/15/15 split (test stays untouched until final eval) ----
train_df, temp_df = train_test_split(
    df, test_size=VAL_FRAC + TEST_FRAC, stratify=df["label"], random_state=SEED
)
# Split temp into val/test: test fraction relative to temp size
test_rel = TEST_FRAC / (VAL_FRAC + TEST_FRAC)
val_df, test_df = train_test_split(
    temp_df, test_size=test_rel, stratify=temp_df["label"], random_state=SEED
)

for name, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
    print(f"{name:5s}: {len(d):4d} images | {dict(d['label'].value_counts())}")

# Persist the split so later phases (DenseNet, Grad-CAM) reuse the SAME split
split_out = pd.concat(
    [
        train_df.assign(split="train"),
        val_df.assign(split="val"),
        test_df.assign(split="test"),
    ]
)[["filepath", "label", "orig_split", "split"]]
split_out.to_csv(OUT / "splits.csv", index=False)
print(f"\nSaved splits.csv ({len(split_out)} rows) — REQUIRED by later phases")

# %%
# ---- 4. Datasets and loaders ----
# Augmentation (train ONLY): rotation +-10 deg, zoom/crop, brightness/contrast jitter.
# NO horizontal flips — lung laterality (left/right) is diagnostically meaningful (PRD 6).

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_tf = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0)),  # slight zoom/crop
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)
eval_tf = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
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
        img = Image.open(row["filepath"]).convert("RGB")  # grayscale -> 3 channels
        return self.transform(img), CLASSES.index(row["label"])


train_ds = CxrDataset(train_df, train_tf)
val_ds = CxrDataset(val_df, eval_tf)
test_ds = CxrDataset(test_df, eval_tf)

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

# Class weights from the TRAIN split only (inverse frequency)
counts = train_df["label"].value_counts()
weights = torch.tensor(
    [len(train_df) / (2.0 * counts[c]) for c in CLASSES], dtype=torch.float32
).to(DEVICE)
print(f"Class weights (NORMAL, PNEUMONIA): {weights.tolist()}")

# %%
# ---- 5. Model: ResNet-18 baseline (ImageNet-pretrained) ----
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(512, len(CLASSES))
model = model.to(DEVICE)

# ---- TEST-01 sanity check: (1,3,224,224) -> (1,2), softmax sums to 1 ----
model.eval()
with torch.no_grad():
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)
    out = model(dummy)
    probs = torch.softmax(out, dim=1)
assert out.shape == (1, 2), f"TEST-01 FAIL: output shape {tuple(out.shape)}"
assert abs(probs.sum().item() - 1.0) < 1e-5, "TEST-01 FAIL: probabilities do not sum to 1"
print("TEST-01 PASS: output shape (1, 2), softmax sums to 1.0")

# %%
# ---- 6. Training loop (class-weighted cross-entropy, AdamW per PRD) ----
criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

def run_epoch(loader, training: bool):
    model.train() if training else model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    all_preds, all_labels = [], []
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
            preds = outputs.argmax(1)
            correct += (preds == labels).sum().item()
            total += imgs.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
    return loss_sum / total, correct / total, all_labels, all_preds

best_val_recall = 0.0
CKPT = OUT / "resnet18_baseline.pt"
history = []

for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc, _, _ = run_epoch(train_dl, training=True)
    va_loss, va_acc, va_y, va_p = run_epoch(val_dl, training=False)
    # Recall on PNEUMONIA (positive class = 1)
    tp = sum(1 for y, p in zip(va_y, va_p) if y == 1 and p == 1)
    fn = sum(1 for y, p in zip(va_y, va_p) if y == 1 and p == 0)
    va_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                    "val_loss": va_loss, "val_acc": va_acc, "val_recall_pneumonia": va_recall})
    print(f"Epoch {epoch}/{EPOCHS} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
          f"val loss {va_loss:.4f} acc {va_acc:.4f} recall(PNEU) {va_recall:.4f}")

    if va_recall > best_val_recall:  # checkpoint on best pneumonia recall (PRD priority metric)
        best_val_recall = va_recall
        torch.save(
            {
                "model_state": model.state_dict(),
                "classes": CLASSES,
                "img_size": IMG_SIZE,
                "architecture": "resnet18",
                "val_recall_pneumonia": va_recall,
                "epoch": epoch,
            },
            CKPT,
        )
        print(f"  -> saved new best checkpoint (val recall {va_recall:.4f})")

print(f"\nBest val recall (PNEUMONIA): {best_val_recall:.4f}")

# %%
# ---- 7. FINAL evaluation on the untouched test split (runs once) ----
model.load_state_dict(torch.load(CKPT, map_location=DEVICE)["model_state"])
model.eval()

te_loss, te_acc, y_true, y_pred = run_epoch(test_dl, training=False)
probs_pos = []
with torch.no_grad():
    for imgs, _ in test_dl:
        p = torch.softmax(model(imgs.to(DEVICE)), dim=1)[:, 1]
        probs_pos.extend(p.cpu().tolist())

auc = roc_auc_score(y_true, probs_pos)
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
report = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True)

print(f"\n===== TEST RESULTS (ResNet-18 baseline) =====")
print(f"Accuracy:            {te_acc:.4f}")
print(f"Recall (PNEUMONIA):  {report['PNEUMONIA']['recall']:.4f}   (target >= 0.90)")
print(f"ROC-AUC:             {auc:.4f}   (target >= 0.93)")
print(f"Confusion matrix:\n{cm}")

metrics = {
    "model": "resnet18_baseline",
    "test_accuracy": round(te_acc, 4),
    "test_recall_pneumonia": round(report["PNEUMONIA"]["recall"], 4),
    "test_precision_pneumonia": round(report["PNEUMONIA"]["precision"], 4),
    "test_f1_pneumonia": round(report["PNEUMONIA"]["f1-score"], 4),
    "test_roc_auc": round(auc, 4),
    "confusion_matrix": cm.tolist(),
    "n_test": int(cm.sum()),
    "targets": {"recall_pneumonia": 0.90, "roc_auc": 0.93, "accuracy": 0.88},
    "training_history": history,
}
(OUT / "metrics_resnet18.json").write_text(json.dumps(metrics, indent=2))

# Plot 1: confusion matrix
fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, colorbar=False)
ax.set_title("ResNet-18 baseline — test confusion matrix")
fig.tight_layout()
fig.savefig(OUT / "confusion_matrix_resnet18.png", dpi=150)
plt.close(fig)

# Plot 2: ROC curve
fpr, tpr, _ = roc_curve(y_true, probs_pos)
fig, ax = plt.subplots(figsize=(4.5, 4))
ax.plot(fpr, tpr, label=f"ResNet-18 (AUC={auc:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=0.8)
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC curve — test split")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "roc_resnet18.png", dpi=150)
plt.close(fig)

print("\nSaved to /kaggle/working:")
for f in sorted(OUT.iterdir()):
    print("  ", f.name, f"({f.stat().st_size/1e6:.1f} MB)" if f.suffix == ".pt" else "")
