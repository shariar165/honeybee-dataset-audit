"""
==========================================================================
FINAL EXPERIMENTS — honey bee paper (paper-ready numbers)
==========================================================================
What this script does:

  1. Pre-augmentation leakage fix
     Drops every `aug_*` file. The dataset already contained augmented copies
     of the same originals (abnormal abdomen 328/368, discolored 404/453,
     deformed wing 1326/1495). Copies of one original in train AND test is
     leakage. Training augmentation is done on-the-fly instead.

  2. Group-aware 5-fold CV (out-of-fold, every image is tested exactly once)
     - structured filenames (date prefix `2017-09-20...`, numeric `015_...`)
       -> grouped by that prefix (same capture session = same source)
     - all other (web) images -> capture-signature KMeans pseudo-sources
     StratifiedGroupKFold => a source is never in both train and test.

  3. Configs (edit CONFIGS below):
       effnetv2s  CE   random-CV   (inflated reference)
       effnetv2s  CE   group-CV
       effnetv2s  CB-Focal         group-CV
       effnetv2s  Focal + minority oversampling + strong aug   group-CV
       resnet50   CE   group-CV
       swin_t     CE   group-CV

  4. Outputs (in OUT_DIR, on Google Drive so a disconnect does not lose work)
       runs/<config>_fold<k>.json   per-fold predictions (resume-safe)
       summary.md / summary.csv     paper table (mean ± std over folds)
       cm_<config>.png              pooled out-of-fold confusion matrix
       groups.csv                   group id of every image
       oof_<config>.csv             path, true, pred (for Grad-CAM later)

Run QUICK=True first (~5 min smoke test), then QUICK=False.
Colab:  from google.colab import drive; drive.mount('/content/drive')
--------------------------------------------------------------------------
"""

import io
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter
from sklearn.cluster import KMeans
from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import (efficientnet_v2_s, EfficientNet_V2_S_Weights,
                                resnet50, ResNet50_Weights,
                                swin_t, Swin_T_Weights)

# ============================ CONFIG ============================
DATA_DIR = "/content/clean/stage3_segmented"
OUT_DIR = "/content/drive/MyDrive/bee_final"
QUICK = False              # True => 2 folds, 2 epochs (smoke test)

N_FOLDS = 5
EPOCHS = 12
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 2
SEED = 42
N_WEB_CLUSTERS = 20        # pseudo-sources for web images
CB_BETA = 0.999            # class-balanced loss (Cui et al., 2019)
FOCAL_GAMMA = 2.0
MINORITY_FRAC = 0.10       # class with < 10% of the largest class = minority

LR = {"effnetv2s": 3e-4, "resnet50": 3e-4, "swin_t": 1e-4}
WD = {"effnetv2s": 1e-4, "resnet50": 1e-4, "swin_t": 0.05}

# name, model, loss, split
CONFIGS = [
    ("effnet_ce_random",   "effnetv2s", "ce",            "random"),
    ("effnet_ce",          "effnetv2s", "ce",            "group"),
    ("effnet_cbfocal",     "effnetv2s", "cb_focal",      "group"),
    ("effnet_focal_minaug", "effnetv2s", "focal_minaug", "group"),
    ("resnet50_ce",        "resnet50",  "ce",            "group"),
    ("swin_t_ce",          "swin_t",    "ce",            "group"),
]
# ================================================================

if QUICK:
    N_FOLDS, EPOCHS = 2, 2

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = Path(OUT_DIR)
(OUT / "runs").mkdir(parents=True, exist_ok=True)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ==========================================================
# 1. LOAD ORIGINALS ONLY (drop aug_*)
# ==========================================================
def load_items():
    root = Path(DATA_DIR)
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    items, dropped = [], Counter()
    for ci, c in enumerate(classes):
        for p in sorted((root / c).iterdir()):
            if p.suffix.lower() not in EXTS:
                continue
            if p.name.lower().startswith("aug"):
                dropped[c] += 1
                continue
            items.append((p, ci))
    kept = Counter(classes[l] for _, l in items)
    print("\n[1] pre-augmented copies removed")
    print(f"    {'class':<30}{'kept':>7}{'dropped aug':>13}")
    for c in classes:
        print(f"    {c:<30}{kept[c]:>7}{dropped[c]:>13}")
    print(f"    total originals: {len(items)}")
    return items, classes


# ==========================================================
# 2. GROUPS
# ==========================================================
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")
NUM_RE = re.compile(r"^\d{2,4}$")


def structured_group(stem):
    if DATE_RE.match(stem):
        return "date:" + stem[:10]
    tok = stem.split("_")[0]
    if "_" in stem and NUM_RE.match(tok):
        return "seq:" + tok
    return None


def capture_signature(path):
    img = Image.open(path).convert("RGB")
    small = img.resize((128, 128), Image.LANCZOS)
    a = np.asarray(small, dtype=np.float32) / 255.0
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=75)
    compress = len(buf.getvalue()) / (128 * 128)
    blur = np.asarray(small.filter(ImageFilter.GaussianBlur(2)), dtype=np.float32) / 255.0
    d = np.abs(a - blur)
    g = a.mean(2)
    sharp = float(np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean())
    return [compress, float(d.mean()), float(d.std()), sharp,
            *a.mean((0, 1)), *a.std((0, 1)),
            float(np.percentile(g, 5)), float(np.percentile(g, 95))]


def assign_groups(items, classes):
    cache = OUT / "groups.csv"
    if cache.exists():
        m = dict(line.rstrip("\n").rsplit(",", 1) for line in cache.open() if line.strip())
        if all(str(p) in m for p, _ in items):
            print("\n[2] groups loaded from cache")
            return np.array([m[str(p)] for p, _ in items])

    groups = [structured_group(p.stem) for p, _ in items]
    web_idx = [i for i, g in enumerate(groups) if g is None]
    print(f"\n[2] structured-name images: {len(items) - len(web_idx)} | web images: {len(web_idx)}")
    print("    computing capture signatures for web images...")
    sigs = [capture_signature(items[i][0]) for i in web_idx]
    X = StandardScaler().fit_transform(np.array(sigs))
    k = min(N_WEB_CLUSTERS, len(web_idx))
    lab = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(X)
    for i, l in zip(web_idx, lab):
        groups[i] = f"web:{l}"
    groups = np.array(groups)

    with cache.open("w") as f:
        for (p, _), g in zip(items, groups):
            f.write(f"{p},{g}\n")

    # crosstab: which group holds which class
    y = np.array([l for _, l in items])
    print(f"\n    {'group':<22}{'n':>6}  class mix")
    for g, n in Counter(groups).most_common():
        mix = Counter(classes[c][:12] for c in y[groups == g]).most_common(3)
        print(f"    {g:<22}{n:>6}  {mix}")
    purity = [Counter(y[groups == g]).most_common(1)[0][1] / (groups == g).sum()
              for g in set(groups)]
    print(f"    mean group purity: {np.mean(purity):.3f}")
    return groups


def make_folds(y, groups, split):
    if split == "random":
        cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
        return list(cv.split(np.zeros(len(y)), y))
    cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
    return list(cv.split(np.zeros(len(y)), y, groups))


# ==========================================================
# 3. DATA / TRANSFORMS
# ==========================================================
class RandomJPEG:
    def __call__(self, img):
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=random.randint(30, 95))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


BASE_TRAIN = transforms.Compose([
    RandomJPEG(),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
    transforms.RandomApply([transforms.GaussianBlur(3)], p=0.3),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
    transforms.RandomErasing(p=0.25),
])
STRONG = transforms.Compose([
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30),
    transforms.RandAugment(num_ops=2, magnitude=9),
])
EVAL_TF = transforms.Compose([
    transforms.Resize(int(IMG_SIZE * 1.14)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class DS(Dataset):
    def __init__(self, items, idxs, train, strong_classes=()):
        self.items = [items[i] for i in idxs]
        self.train = train
        self.strong = set(strong_classes)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, l = self.items[i]
        img = Image.open(p).convert("RGB")
        if not self.train:
            return EVAL_TF(img), l
        if l in self.strong:
            img = STRONG(img)
        return BASE_TRAIN(img), l


# ==========================================================
# 4. MODELS / LOSSES
# ==========================================================
def build_model(name, n):
    if name == "effnetv2s":
        m = efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
    elif name == "resnet50":
        m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, n)
    elif name == "swin_t":
        m = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
        m.head = nn.Linear(m.head.in_features, n)
    else:
        raise ValueError(name)
    return m.to(DEV)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits, y):
        logp = F.log_softmax(logits.float(), 1).gather(1, y[:, None]).squeeze(1)
        loss = -((1 - logp.exp()) ** self.gamma) * logp
        if self.weight is not None:
            loss = loss * self.weight[y]
        return loss.mean()


def cb_weights(counts, beta=CB_BETA):
    counts = np.maximum(np.array(counts, dtype=np.float64), 1)
    w = (1 - beta) / (1 - beta ** counts)
    w = w / w.sum() * len(counts)
    return torch.tensor(w, dtype=torch.float32, device=DEV)


# ==========================================================
# 5. ONE FOLD
# ==========================================================
def run_fold(items, classes, tr, te, model_name, loss_name, tag):
    n_cls = len(classes)
    y_tr = np.array([items[i][1] for i in tr])
    counts = np.bincount(y_tr, minlength=n_cls)
    minority = [c for c in range(n_cls) if counts[c] < MINORITY_FRAC * counts.max()]

    sampler, strong = None, ()
    if loss_name == "ce":
        crit = nn.CrossEntropyLoss()
    elif loss_name == "cb_focal":
        crit = FocalLoss(FOCAL_GAMMA, cb_weights(counts))
    elif loss_name == "focal_minaug":
        crit = FocalLoss(FOCAL_GAMMA)
        w = 1.0 / np.sqrt(np.maximum(counts[y_tr], 1))
        sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(tr), replacement=True)
        strong = minority
    else:
        raise ValueError(loss_name)

    tr_dl = DataLoader(DS(items, tr, True, strong), BATCH_SIZE, shuffle=sampler is None,
                       sampler=sampler, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    te_dl = DataLoader(DS(items, te, False), BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)

    m = build_model(model_name, n_cls)
    opt = torch.optim.AdamW(m.parameters(), lr=LR[model_name], weight_decay=WD[model_name])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR[model_name], total_steps=EPOCHS * len(tr_dl),
                                              pct_start=0.1)
    use_amp = DEV == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for ep in range(1, EPOCHS + 1):
        m.train()
        tot, seen = 0.0, 0
        for x, y in tr_dl:
            x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = crit(m(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
            tot += loss.item() * x.size(0)
            seen += x.size(0)
        print(f"      [{tag}] ep {ep:02d}/{EPOCHS} loss {tot / max(seen, 1):.4f}")

    # final-epoch weights only: no model selection on the test fold
    m.eval()
    preds = []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        for x, _ in te_dl:
            preds += m(x.to(DEV)).argmax(1).cpu().tolist()
    del m
    torch.cuda.empty_cache()
    return preds


# ==========================================================
# 6. REPORTING
# ==========================================================
def fold_metrics(y, p):
    return dict(acc=accuracy_score(y, p),
                bal_acc=balanced_accuracy_score(y, p),
                macro_f1=f1_score(y, p, average="macro", zero_division=0))


def confusion(y, p, n):
    cm = np.zeros((n, n), dtype=int)
    for t, q in zip(y, p):
        cm[t, q] += 1
    return cm


def plot_cm(cm, classes, path, title):
    short = [c.replace(" (honey bee)", "").replace("honey bee ", "").replace(" photo", "")
             .replace("abdomen of abnormal bees", "abnormal abdomen") for c in classes]
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(short))); ax.set_xticklabels(short, rotation=35, ha="right")
    ax.set_yticks(range(len(short))); ax.set_yticklabels(short)
    for i in range(len(short)):
        for j in range(len(short)):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def summarize(items, classes, results):
    n = len(classes)
    rows = []
    md = ["| Config | Model | Loss | Split | Accuracy | Balanced acc | Macro-F1 | "
          + " | ".join(f"R: {c[:14]}" for c in classes) + " |",
          "|" + "---|" * (7 + n)]
    for name, model_name, loss_name, split in CONFIGS:
        if name not in results:
            continue
        folds = results[name]
        ms = [fold_metrics(f["true"], f["pred"]) for f in folds]
        y = sum((f["true"] for f in folds), [])
        p = sum((f["pred"] for f in folds), [])
        idx = sum((f["idx"] for f in folds), [])
        cm = confusion(y, p, n)
        rec = [cm[i, i] / max(cm[i].sum(), 1) for i in range(n)]
        agg = {k: (np.mean([m[k] for m in ms]), np.std([m[k] for m in ms])) for k in ms[0]}
        rows.append([name, model_name, loss_name, split,
                     *[f"{agg[k][0]:.4f}±{agg[k][1]:.4f}" for k in ("acc", "bal_acc", "macro_f1")],
                     *[f"{r:.3f}" for r in rec]])
        md.append(f"| {name} | {model_name} | {loss_name} | {split} | "
                  + " | ".join(f"{agg[k][0]*100:.2f} ± {agg[k][1]*100:.2f}" for k in ("acc", "bal_acc", "macro_f1"))
                  + " | " + " | ".join(f"{r:.3f}" for r in rec) + " |")
        plot_cm(cm, classes, OUT / f"cm_{name}.png", f"{name} (pooled out-of-fold)")
        with (OUT / f"oof_{name}.csv").open("w") as f:
            f.write("path,true,pred\n")
            for i, t, q in zip(idx, y, p):
                f.write(f"\"{items[i][0]}\",{classes[t]},{classes[q]}\n")

    header = ["config", "model", "loss", "split", "acc", "bal_acc", "macro_f1"] + [f"recall_{c}" for c in classes]
    with (OUT / "summary.csv").open("w") as f:
        f.write(",".join(f"\"{h}\"" for h in header) + "\n")
        for r in rows:
            f.write(",".join(f"\"{v}\"" for v in r) + "\n")
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    print("\n" + "=" * 70 + "\nFINAL TABLE (mean ± std over folds; recall = pooled out-of-fold)\n" + "=" * 70)
    print("\n".join(md))
    print(f"\nsaved -> {OUT}/summary.md | summary.csv | cm_*.png | oof_*.csv")


# ==========================================================
# MAIN
# ==========================================================
def main():
    set_seed(SEED)
    print(f"[i] device: {DEV} | QUICK={QUICK} | folds={N_FOLDS} | epochs={EPOCHS}")
    items, classes = load_items()
    y = np.array([l for _, l in items])
    groups = assign_groups(items, classes)

    results = defaultdict(list)
    for name, model_name, loss_name, split in CONFIGS:
        folds = make_folds(y, groups, split)
        print(f"\n{'=' * 70}\n[{name}] model={model_name} loss={loss_name} split={split}\n{'=' * 70}")
        for k, (tr, te) in enumerate(folds):
            f_path = OUT / "runs" / f"{name}_fold{k}{'_quick' if QUICK else ''}.json"
            if f_path.exists():
                results[name].append(json.loads(f_path.read_text()))
                print(f"   fold {k}: cached")
                continue
            tr_c = np.bincount(y[tr], minlength=len(classes))
            te_c = np.bincount(y[te], minlength=len(classes))
            print(f"   fold {k}: train {tr_c.tolist()} | test {te_c.tolist()}")
            if (tr_c == 0).any():
                print("   !! a class has 0 training images in this fold — reported, not skipped")
            set_seed(SEED + k)
            preds = run_fold(items, classes, tr, te, model_name, loss_name, f"{name} f{k}")
            rec = dict(idx=[int(i) for i in te], true=[int(t) for t in y[te]], pred=[int(p) for p in preds])
            f_path.write_text(json.dumps(rec))
            m = fold_metrics(rec["true"], rec["pred"])
            print(f"   fold {k}: acc {m['acc']:.4f} | bal_acc {m['bal_acc']:.4f} | macro_f1 {m['macro_f1']:.4f}")
            results[name].append(rec)
        summarize(items, classes, results)


if __name__ == "__main__":
    main()
