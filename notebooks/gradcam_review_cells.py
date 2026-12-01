# %% [markdown]
# # Phase 3 — Grad-CAM Review Notebook | Explainable Pneumonia Detector
#
# **What this notebook does:**
# 1. Loads BOTH trained models (ResNet-18 baseline + DenseNet-121 primary) from the
#    checkpoints you upload as a Kaggle Dataset.
# 2. Runs inference on the test split, then picks a fixed review sample:
#    20 correctly-classified PNEUMONIA + 20 correctly-classified NORMAL + up to 10
#    incorrect predictions (selected by the PRIMARY model, reviewed on both models).
# 3. Generates Grad-CAM overlays + lung-zone centroid + lung-field bbox fraction
#    for every sampled image (TEST-02 + PRD US-02/US-03).
# 4. Saves: overlay PNGs, `review_checklist.csv` (you fill the human columns),
#    and `gradcam_test02_metrics.json` with the automatic TEST-02 statistics.
#
# **Kaggle settings:** GPU on, Internet = ON (pip + xrv weights), inputs:
# pneumonia dataset + `pneumonia-splits` + `pneumonia-checkpoints` (see instructions).

# %%
# NOTE: in the notebook this cell is `!pip install -q torchxrayvision grad-cam`
# (kept as a comment here so this .py stays valid Python for review)
raise RuntimeError("Run notebooks/gradcam_review.ipynb, not this .py")

# %%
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
from torchvision import models, transforms

import torchxrayvision as xrv

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224
CLASSES = ["NORMAL", "PNEUMONIA"]
N_CORRECT_PNEU = 20
N_CORRECT_NORM = 20
N_INCORRECT = 10
OUT = Path("/kaggle/working")
CAM_DIR = OUT / "cam_overlays"
CAM_DIR.mkdir(exist_ok=True)
print(f"device: {DEVICE}")

# %%
# ---- 1. Find inputs: splits + checkpoints ----
splits_file = next(Path("/kaggle/input").rglob("splits.csv"))
split_df = pd.read_csv(splits_file)
test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
print(f"Test split: {len(test_df)} images | {dict(test_df['label'].value_counts())}")

ckpt_files = {p.name: p for p in Path("/kaggle/input").rglob("*.pt")}
print("Checkpoints found:", list(ckpt_files))
resnet_ckpt = next(p for n, p in ckpt_files.items() if "resnet18" in n)
densenet_ckpt = next(p for n, p in ckpt_files.items() if "densenet121" in n)

# %%
# ---- 2. Build both models exactly as trained ----
def load_resnet18(path):
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(512, 2)
    m.load_state_dict(torch.load(path, map_location="cpu")["model_state"])
    return m.eval().to(DEVICE)


class DenseNetBinary(nn.Module):
    """Same architecture as the Phase 2 training notebook (features + PRD head)."""

    def __init__(self, ckpt_path):
        super().__init__()
        backbone = xrv.models.DenseNet(weights="densenet121-res224-all")
        backbone.classifier = nn.Sequential(
            nn.Linear(1024, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 2)
        )
        self.features = backbone.features
        self.head = backbone.classifier
        self.load_state_dict(torch.load(ckpt_path, map_location="cpu")["model_state"])

    def forward(self, x):
        f = self.features(x)
        f = F.relu(f)
        f = F.adaptive_avg_pool2d(f, 1).flatten(1)
        return self.head(f)


def load_densenet121(path):
    return DenseNetBinary(path).eval().to(DEVICE)


# gradcam_utils.py (written by the next cell) needs get_target_layer to find
# model.features / model.layer4 — the classes above satisfy that.

resnet_model = load_resnet18(resnet_ckpt)
densenet_model = load_densenet121(densenet_ckpt)
print("Both models loaded.")

# %%
# ---- 3. Reusable explain module (identical to src/explain/gradcam.py in the repo) ----
# <<<GRADCAM_UTILS>>>

from gradcam_utils import explain_prediction, make_overlay  # noqa: E402

# %%
# ---- 4. Preprocess and predict on the test split ----
# DenseNet: grayscale [0,1] | ResNet: RGB ImageNet-normalized (as trained)
eval_tf_gray = transforms.Compose(
    [transforms.Grayscale(1), transforms.Resize(256), transforms.CenterCrop(IMG_SIZE),
     transforms.ToTensor()]
)
eval_tf_rgb = transforms.Compose(
    [transforms.Grayscale(num_output_channels=3),  # some dataset JPEGs are single-channel
     transforms.Resize(256), transforms.CenterCrop(IMG_SIZE),
     transforms.ToTensor(),
     transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
)


@torch.no_grad()
def predict_all(model, tf, batch=64):
    preds, confs = [], []
    for i in range(0, len(test_df), batch):
        rows = test_df.iloc[i:i + batch]
        imgs = torch.stack([tf(Image.open(p)) for p in rows["filepath"]]).to(DEVICE)
        probs = torch.softmax(model(imgs), dim=1)
        preds.extend(probs.argmax(1).cpu().tolist())
        confs.extend(probs.max(1).values.cpu().tolist())
    return preds, confs


y_true = [CLASSES.index(l) for l in test_df["label"]]
resnet_pred, resnet_conf = predict_all(resnet_model, eval_tf_rgb)
densenet_pred, densenet_conf = predict_all(densenet_model, eval_tf_gray)
print(f"ResNet-18 test acc:  {np.mean(np.array(resnet_pred) == np.array(y_true)):.4f}")
print(f"DenseNet-121 test acc: {np.mean(np.array(densenet_pred) == np.array(y_true)):.4f}")

# Review sample selected on the PRIMARY model's errors (US-03 wants its failure modes)
prim_correct_pneu = [i for i in range(len(y_true)) if y_true[i] == densenet_pred[i] == 1]
prim_correct_norm = [i for i in range(len(y_true)) if y_true[i] == densenet_pred[i] == 0]
incorrect = [i for i in range(len(y_true)) if y_true[i] != densenet_pred[i]]

random.shuffle(prim_correct_pneu)
random.shuffle(prim_correct_norm)
sample_idx = (
    prim_correct_pneu[:N_CORRECT_PNEU]
    + prim_correct_norm[:N_CORRECT_NORM]
    + incorrect[:N_INCORRECT]
)
print(f"Review sample: {len(sample_idx)} images "
      f"({len(prim_correct_pneu[:N_CORRECT_PNEU])} correct-PNEU, "
      f"{len(prim_correct_norm[:N_CORRECT_NORM])} correct-NORMAL, "
      f"{len(incorrect[:N_INCORRECT])} incorrect)")

# %%
# ---- 5. Explain every sampled image with BOTH models ----
records = []
test02_fracs = []  # correct PNEUMONIA predictions, primary model (TEST-02)

for n, i in enumerate(sample_idx):
    row = test_df.iloc[i]
    true_label = y_true[i]
    for model, arch, tag, pred, conf, tf in [
        (resnet_model, "resnet18", "resnet18", resnet_pred[i], resnet_conf[i], eval_tf_rgb),
        (densenet_model, "densenet121_xrv", "densenet121", densenet_pred[i], densenet_conf[i], eval_tf_gray),
    ]:
        x = tf(Image.open(row["filepath"])).unsqueeze(0).to(DEVICE)
        out = explain_prediction(model, x, arch=arch)
        overlay = make_overlay(x, out["cam"], arch=arch)

        fname = f"cam_{n:03d}_{tag}_{row['label'].lower()}_pred-{CLASSES[out['predicted_class']].lower()}.png"
        Image.fromarray(overlay).save(CAM_DIR / fname)

        correct = pred == true_label
        rec = {
            "image": Path(row["filepath"]).name,
            "model": tag,
            "true_label": CLASSES[true_label],
            "predicted_label": CLASSES[pred],
            "correct": correct,
            "confidence": round(conf, 4),
            "lung_zone_label": out["lung_zone"]["label"],
            "lung_bbox_fraction": out["lung_bbox_fraction"],
            "auto_low_conf_flag": out["low_confidence_explanation"],
            "human_lung_field_ok": "",      # YOU fill (rubric A: hot core in lung field): Y / N
            "human_prd_literal_ok": "",     # YOU fill (rubric B, PRD wording): Y / N
            "notes": "",                # YOU fill (optional)
        }
        if correct and true_label == 1 and tag == "densenet121":
            test02_fracs.append(out["lung_bbox_fraction"])
        records.append(rec)

    if (n + 1) % 10 == 0:
        print(f"{n + 1}/{len(sample_idx)} images explained")

review_df = pd.DataFrame(records)
review_df.to_csv(OUT / "review_checklist.csv", index=False)

# %%
# ---- 6. TEST-02 aggregate + PRD US-02 flag rate ----
correct_mask = review_df["correct"]
test02 = {
    "n_correct_pneumonia_primary": len(test02_fracs),
    "mean_lung_bbox_fraction": round(float(np.mean(test02_fracs)), 4) if test02_fracs else None,
    "pct_fraction_ge_0.8": round(float(np.mean([f >= 0.8 for f in test02_fracs]) * 100), 1) if test02_fracs else None,
    "auto_flag_rate_all": round(float(review_df["auto_low_conf_flag"].mean() * 100), 1),
    "auto_flag_rate_correct": round(float(review_df[correct_mask]["auto_low_conf_flag"].mean() * 100), 1),
}
(OUT / "gradcam_test02_metrics.json").write_text(json.dumps(test02, indent=2))
print(json.dumps(test02, indent=2))

# Show 6 example overlays inline for a quick look
fig, axes = plt.subplots(2, 3, figsize=(12, 8))
for ax, fname in zip(axes.flat, sorted(CAM_DIR.iterdir())[:6]):
    ax.imshow(Image.open(fname))
    ax.set_title(fname.stem[:40], fontsize=8)
    ax.axis("off")
fig.tight_layout()
fig.savefig(OUT / "gradcam_examples.png", dpi=120)
print("\nSaved: review_checklist.csv, gradcam_test02_metrics.json, gradcam_examples.png,")
print(f"and {len(records)} overlay PNGs in cam_overlays/")
