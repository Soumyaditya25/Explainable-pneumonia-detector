# %% [markdown]
# # Phase 3 diagnostic — Grad-CAM variant screening | Explainable Pneumonia Detector
#
# **Why this exists:** the human review of 1 Dec 2026 scored **63.0% (51/81)** of correct
# predictions as "hot spot in lung fields" vs the PRD target of >= 85%. The failures are
# concentrated in NORMAL images (34.1% Y): on films with no lesion, BOTH models' Grad-CAM
# peak lands on the mediastinum / heart / spine.
#
# **What this notebook does (NO human review required):**
# 1. Reproduces the EXACT review sample from `gradcam_review.ipynb` (SEED=42, same
#    checkpoints, same selection code) -> the same 50 images / 100 model-rows.
# 2. For every sampled image and BOTH models, computes 7 CAM variants:
#    - `gradcam_final`           current production method (baseline, must reproduce)
#    - `gradcam_final_classdiff` target = logit(correct) - logit(other) [binary margin:
#      "evidence FOR this class vs the alternative"] — hypothesis: fixes NORMAL films
#    - `gradcampp_final`        Grad-CAM++ (better on weak/diffuse evidence)
#    - `hirescam_final`         HiResCAM (element-wise, no gradient-averaging blur)
#    - `gradcam_early`          Grad-CAM on an earlier, higher-resolution layer
#    - `layercam_early`         LayerCAM on the earlier layer
#    - `gradcam_block4`         DenseNet only: denseblock4 instead of norm5
# 3. Scores every CAM with automatic localization metrics (strict two-lung mask that
#    EXCLUDES the mediastinum, peak location, spread/flatness stats).
# 4. Saves `variant_metrics.csv` + `cam_arrays.npz` for OFFLINE validation: the strict
#    metric is first validated against the 81 human Y/N labels from the review
#    (`notebooks/analyze_cam_variants.py`); only a metric that separates Y from N is
#    trusted to pick the winning variant. The human review remains the final gate.
#
# **Kaggle settings:** GPU T4, Internet ON (pip + xrv weights),
# inputs = chest-xray-pneumonia + pneumonia-splits + pneumonia-checkpoints (latest).
# **Runtime:** ~5-10 minutes.
# **Outputs to download:** variant_metrics.csv, cam_arrays.npz, sample_map.csv

# %%
# NOTE: in the notebook this cell is `!pip install -q torchxrayvision grad-cam`
# (kept as a comment here so this .py stays valid Python for review)
raise RuntimeError("Run notebooks/gradcam_variant_diagnostic.ipynb, not this .py")

# %%
import random
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

import torchxrayvision as xrv
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, HiResCAM, LayerCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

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
print(f"device: {DEVICE}")

# %%
# ---- 1. Find inputs: splits + checkpoints (same as gradcam_review) ----
splits_file = next(Path("/kaggle/input").rglob("splits.csv"))
split_df = pd.read_csv(splits_file)
test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
print(f"Test split: {len(test_df)} images | {dict(test_df['label'].value_counts())}")

ckpt_files = {p.name: p for p in Path("/kaggle/input").rglob("*.pt")}
print("Checkpoints found:", list(ckpt_files))
resnet_ckpt = next(p for n, p in ckpt_files.items() if "resnet18" in n)
densenet_ckpt = next(p for n, p in ckpt_files.items() if "densenet121" in n)

# %%
# ---- 2. Build both models exactly as trained (same as gradcam_review) ----
def load_resnet18(path):
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(512, 2)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model_state"])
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
        self.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True)["model_state"])

    def forward(self, x):
        f = self.features(x)
        f = F.relu(f)
        f = F.adaptive_avg_pool2d(f, 1).flatten(1)
        return self.head(f)


resnet_model = load_resnet18(resnet_ckpt)
densenet_model = DenseNetBinary(densenet_ckpt).eval().to(DEVICE)

# Sanity: verify the ATTACHED densenet checkpoint is the fixed run (not the degenerate one)
_ck = torch.load(densenet_ckpt, map_location="cpu", weights_only=True)
print("densenet checkpoint:", {k: _ck[k] for k in ("best_epoch", "checkpoint_selection") if k in _ck})
print("Both models loaded.")

# %%
# ---- 3. Preprocess + predict + reproduce the EXACT review sample ----
eval_tf_gray = transforms.Compose(
    [transforms.Grayscale(1), transforms.Resize(256), transforms.CenterCrop(IMG_SIZE),
     transforms.ToTensor()]
)
eval_tf_rgb = transforms.Compose(
    [transforms.Grayscale(num_output_channels=3),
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
resnet_pred, _ = predict_all(resnet_model, eval_tf_rgb)
densenet_pred, _ = predict_all(densenet_model, eval_tf_gray)
print(f"ResNet-18 test acc:  {np.mean(np.array(resnet_pred) == np.array(y_true)):.4f}")
print(f"DenseNet-121 test acc: {np.mean(np.array(densenet_pred) == np.array(y_true)):.4f}")

# IDENTICAL sample-selection code as gradcam_review.ipynb (SEED=42, same order)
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
assert len(sample_idx) == 50, f"expected the 50-image review sample, got {len(sample_idx)}"
print(f"Review sample: {len(sample_idx)} images "
      f"({len(prim_correct_pneu[:N_CORRECT_PNEU])} correct-PNEU, "
      f"{len(prim_correct_norm[:N_CORRECT_NORM])} correct-NORMAL, "
      f"{len(incorrect[:N_INCORRECT])} incorrect)")
print("first 3:", [Path(test_df.iloc[i]["filepath"]).name for i in sample_idx[:3]])

BOTH = [
    (resnet_model, "resnet18", "resnet18", resnet_pred, eval_tf_rgb),
    (densenet_model, "densenet121_xrv", "densenet121", densenet_pred, eval_tf_gray),
]

# %%
# ---- 4. Localization masks + CAM variant engines ----
def box_mask(boxes, size=IMG_SIZE):
    m = np.zeros((size, size), dtype=np.float64)
    for x0, y0, x1, y1 in boxes:
        m[int(y0 * size):int(y1 * size), int(x0 * size):int(x1 * size)] = 1.0
    return m


# STRICT two-lung mask: excludes the mediastinum + cardiac silhouette (x 0.42-0.62).
# Image-left lung = patient's right (standard AP/PA view).
STRICT = box_mask([(0.06, 0.10, 0.42, 0.86), (0.62, 0.10, 0.94, 0.86)])
# LENIENT = current src/explain/gradcam.py LUNG_BBOX (known to include heart/spine)
LENIENT = box_mask([(0.10, 0.05, 0.90, 0.90)])


def energy_frac(cam, mask):
    cam = cam.astype(np.float64)
    return float(cam[mask > 0].sum() / (cam.sum() + 1e-9))


class ClassDiffTarget:
    """Binary margin target: logit(class) - logit(other).

    Standard GradCAM targets the raw class score; on a NORMAL film that score has no
    lesion to point at. The margin instead asks "what pushes the decision TOWARDS this
    class rather than the alternative", which for NORMAL = evidence of clear lung fields.
    """

    def __init__(self, cls):
        self.cls = int(cls)

    def __call__(self, model_output):
        if model_output.dim() == 1:
            return model_output[self.cls] - model_output[1 - self.cls]
        return model_output[:, self.cls] - model_output[:, 1 - self.cls]


def get_layer(model, arch, kind):
    """kind: 'final' (production), 'early' (higher resolution), 'block4' (DenseNet only)."""
    if arch == "resnet18":
        if kind == "final":
            return model.layer4[-1]
        if kind == "early":
            return model.layer3[-1]
        return None  # 'block4' == final layer for ResNet-18 -> skip
    feats = list(model.features.children())  # densenet121_xrv: 12 children
    if kind == "final":
        return feats[-1]   # norm5 — what production uses today
    if kind == "early":
        return feats[8]    # denseblock3 (14x14 spatial resolution)
    if kind == "block4":
        return feats[-2]   # denseblock4 (pre-norm, ReLU outputs)
    raise ValueError(kind)


VARIANTS = [
    # (name, engine, layer_kind, target_kind)
    ("gradcam_final", GradCAM, "final", "plain"),                 # baseline
    ("gradcam_final_classdiff", GradCAM, "final", "classdiff"),
    ("gradcampp_final", GradCAMPlusPlus, "final", "plain"),
    ("hirescam_final", HiResCAM, "final", "plain"),
    ("gradcam_early", GradCAM, "early", "plain"),
    ("layercam_early", LayerCAM, "early", "plain"),
    ("gradcam_block4", GradCAM, "block4", "plain"),               # densenet only
]

# %%
# ---- 5. Score every variant x image x model ----
records = []
cam_store = {}  # key: f"{variant}__{sample_n:03d}__{model}" -> uint8 224x224
t0 = time.time()

with ExitStack() as engine_stack:
    engines = {}
    for vname, engine_cls, kind, _tkind in VARIANTS:
        for arch, model in (("resnet18", resnet_model), ("densenet121_xrv", densenet_model)):
            if kind == "block4" and arch == "resnet18":
                continue
            layer = get_layer(model, arch, kind)
            engines[(vname, arch)] = engine_stack.enter_context(
                engine_cls(model=model, target_layers=[layer])
            )
    print(f"{len(engines)} CAM engines ready")

    for n, i in enumerate(sample_idx):
        row = test_df.iloc[i]
        true_label = y_true[i]
        for model, arch, tag, preds, tf in BOTH:
            pred = preds[i]
            x = tf(Image.open(row["filepath"])).unsqueeze(0).to(DEVICE)
            for vname, _engine_cls, _kind, tkind in VARIANTS:
                if (vname, arch) not in engines:
                    continue
                targets = (
                    [ClassifierOutputTarget(pred)]
                    if tkind == "plain"
                    else [ClassDiffTarget(pred)]
                )
                cam = engines[(vname, arch)](input_tensor=x, targets=targets)[0]
                cam = np.clip(np.asarray(cam, dtype=np.float64), 0.0, 1.0)

                peak = np.unravel_index(int(np.argmax(cam)), cam.shape)
                records.append({
                    "variant": vname,
                    "sample_n": n,
                    "image": Path(row["filepath"]).name,
                    "model": tag,
                    "true_label": CLASSES[true_label],
                    "predicted_label": CLASSES[pred],
                    "correct": bool(pred == true_label),
                    "strict_frac": round(energy_frac(cam, STRICT), 4),
                    "lenient_frac": round(energy_frac(cam, LENIENT), 4),
                    "peak_x": round(float(peak[1] / cam.shape[1]), 3),
                    "peak_y": round(float(peak[0] / cam.shape[0]), 3),
                    "peak_in_strict": bool(STRICT[peak] > 0),
                    "cam_std": round(float(cam.std()), 4),
                    "frac_ge_05": round(float((cam >= 0.5).mean()), 4),
                    "frac_ge_08": round(float((cam >= 0.8).mean()), 4),
                })
                cam_store[f"{vname}__{n:03d}__{tag}"] = (
                    (cam * 255).astype(np.uint8)
                )
        if (n + 1) % 10 == 0:
            print(f"{n + 1}/{len(sample_idx)} images x {len(VARIANTS)} variants")

# %%
# ---- 6. Save + summary ----
df = pd.DataFrame(records)
df.to_csv(OUT / "variant_metrics.csv", index=False)
np.savez_compressed(OUT / "cam_arrays.npz", **cam_store)

sample_map = pd.DataFrame([
    {
        "sample_n": n,
        "image": Path(test_df.iloc[i]["filepath"]).name,
        "true_label": CLASSES[y_true[i]],
        "resnet18_pred": CLASSES[resnet_pred[i]],
        "densenet121_pred": CLASSES[densenet_pred[i]],
    }
    for n, i in enumerate(sample_idx)
])
sample_map.to_csv(OUT / "sample_map.csv", index=False)

print(f"\nscored {len(df)} rows / {len(cam_store)} CAMs in {time.time() - t0:.0f}s")

print("\n=== mean STRICT lung-field fraction (higher = more energy in lung fields) ===")
print(df.pivot_table(index="variant", columns=["model", "true_label"],
                     values="strict_frac", aggfunc="mean").round(3))

print("\n=== % of CAMs whose PEAK sits inside a strict lung field ===")
print(df.pivot_table(index="variant", columns=["model", "true_label"],
                     values="peak_in_strict", aggfunc="mean").mul(100).round(1))

corr = df[df["correct"]]
print(f"\n=== CORRECT rows only (the PRD denominator, n={len(corr)} per variant) ===")
print(
    corr.groupby("variant")["peak_in_strict"]
    .agg(peak_in_lung_pct=lambda s: round(s.mean() * 100, 1),
         n="size")
    .sort_values("peak_in_lung_pct", ascending=False)
)

print("\n=== NORMAL rows only (the failing stratum) ===")
norm = df[(df["true_label"] == "NORMAL") & df["correct"]]
print(
    norm.groupby("variant")["peak_in_strict"]
    .mean()
    .mul(100)
    .round(1)
    .rename("peak_in_lung_pct")
    .sort_values(ascending=False)
    .to_frame()
)

print("\nDownload from Output: variant_metrics.csv, cam_arrays.npz, sample_map.csv")
print("Then run locally: notebooks/analyze_cam_variants.py")
