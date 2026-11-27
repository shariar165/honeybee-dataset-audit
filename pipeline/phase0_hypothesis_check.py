"""
==========================================================================
PHASE 0 — HYPOTHESIS CHECK (bee disease paper)
==========================================================================
এই script fancy কিছু করে না। এটা শুধু একটা প্রশ্নের উত্তর দেয়:

    "আমার novelty-র গল্পটা কি data-তে আসলেই দাঁড়ায়?"

দুইটা hypothesis test করা হচ্ছে:

  H1 (tiny-object)   : External Parasite (Varroa) class-এর recall
                       বাকি সবার চেয়ে খারাপ হওয়ার কথা, কারণ mite ক্ষুদ্র।

  H2 (causal cluster): Parasite / Deformed Wing / Abnormal Abdomen —
                       এই তিনটা নিজেদের মধ্যে বেশি confuse করার কথা
                       (কারণ Varroa -> DWV -> deformity একটা causal chain),
                       বনাম Healthy / Discolored-এর সাথে কম।

গুরুত্বপূর্ণ: এখানে ইচ্ছা করেই কোনো class-balancing / focal loss ব্যবহার
করা হয়নি। কারণ আমরা baseline-এর *স্বাভাবিক failure* টা দেখতে চাই।
ওটাকে আগেই ঠিক করে ফেললে সমস্যাটাই দেখা যাবে না।

--------------------------------------------------------------------------
চালানোর আগে: নিচের CONFIG অংশে DATA_DIR আর CLUSTER_CLASSES ঠিক করে নে।
Folder structure হতে হবে:

    data/
      Healthy/           img1.jpg ...
      Abnormal_Abdomen/  ...
      External_Parasite/ ...
      Deformed_Wing/     ...
      Discolored_Body/   ...
--------------------------------------------------------------------------
"""

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

# ==========================================================================
# CONFIG  <-- শুধু এই অংশটা তোর মতো করে বদলা
# ==========================================================================
DATA_DIR = "./data"          # ImageFolder root
OUT_DIR = "./phase0_out"

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15                  # baseline-এর জন্য যথেষ্ট। বেশি লাগবে না।
LR = 3e-4
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
SEED = 42
NUM_WORKERS = 4

# causal chain-এর তিনটা class (folder নামের সাথে হুবহু মেলাতে হবে)
CLUSTER_CLASSES = ["External_Parasite", "Deformed_Wing", "Abnormal_Abdomen"]

# যেটাকে আমরা "সবচেয়ে কঠিন" বলে predict করছি
TINY_CLASS = "External_Parasite"
# ==========================================================================


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def stratified_split(targets, val_frac, test_frac, seed):
    """প্রতিটা class থেকে সমান অনুপাতে ভাগ করে — imbalanced data-তে এটা জরুরি।"""
    rng = np.random.RandomState(seed)
    targets = np.array(targets)
    train_idx, val_idx, test_idx = [], [], []

    for c in np.unique(targets):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_test = int(round(n * test_frac))
        n_val = int(round(n * val_frac))
        test_idx += idx[:n_test].tolist()
        val_idx += idx[n_test:n_test + n_val].tolist()
        train_idx += idx[n_test + n_val:].tolist()

    return train_idx, val_idx, test_idx


def build_transforms():
    weights = EfficientNet_V2_S_Weights.IMAGENET1K_V1
    mean, std = weights.transforms().mean, weights.transforms().std

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(IMG_SIZE * 1.14)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, eval_tf


@torch.no_grad()
def evaluate(model, loader, device, n_classes):
    """confusion matrix বানায়: rows = true, cols = predicted"""
    model.eval()
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        pred = model(x).argmax(1).cpu().numpy()
        for t, p in zip(y.numpy(), pred):
            cm[t, p] += 1
    return cm


def per_class_metrics(cm, classes):
    out = {}
    for i, c in enumerate(classes):
        tp = cm[i, i]
        support = cm[i].sum()
        pred_pos = cm[:, i].sum()
        recall = tp / support if support else 0.0
        precision = tp / pred_pos if pred_pos else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        out[c] = dict(support=int(support), recall=float(recall),
                      precision=float(precision), f1=float(f1))
    return out


def cluster_confusion_test(cm, classes, cluster_classes):
    """
    H2-এর আসল test.

    cluster-এর class গুলোর যেসব sample ভুল হয়েছে, সেই ভুলগুলোর কত অংশ
    cluster-এর *ভেতরেই* পড়েছে?

    Chance baseline: ভুল যদি random হতো, তাহলে cluster-এর একটা class-এর
    ভুল cluster-এর ভেতরে পড়ার সম্ভাবনা = (k-1)/(C-1)
    যেখানে k = cluster size, C = মোট class সংখ্যা।

    Observed >> chance হলে H2 support করে।
    """
    idx = [classes.index(c) for c in cluster_classes]
    C, k = len(classes), len(cluster_classes)
    chance = (k - 1) / (C - 1)

    total_err = 0
    within_err = 0
    per_class = {}

    for i in idx:
        row = cm[i]
        errs = row.sum() - row[i]
        w = sum(row[j] for j in idx if j != i)
        total_err += errs
        within_err += w
        per_class[classes[i]] = dict(
            errors=int(errs),
            within_cluster_errors=int(w),
            within_share=float(w / errs) if errs else None,
        )

    observed = float(within_err / total_err) if total_err else None
    return dict(
        chance_level=chance,
        observed_within_cluster_error_share=observed,
        lift_over_chance=(observed / chance) if observed else None,
        total_errors=int(total_err),
        per_class=per_class,
    )


def plot_confusion(cm, classes, path):
    cm_norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=40, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Row-normalized confusion matrix (test set)")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=9)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    set_seed(SEED)
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[i] device: {device}")

    train_tf, eval_tf = build_transforms()
    base = datasets.ImageFolder(DATA_DIR)
    classes = base.classes
    n_classes = len(classes)
    print(f"[i] classes: {classes}")
    print(f"[i] class counts: {dict(Counter([classes[t] for _, t in base.samples]))}")

    for c in CLUSTER_CLASSES + [TINY_CLASS]:
        if c not in classes:
            raise ValueError(
                f"'{c}' folder-এ নেই। CONFIG-এ CLUSTER_CLASSES / TINY_CLASS "
                f"তোর folder নামের সাথে মিলিয়ে নে। পাওয়া গেছে: {classes}"
            )

    targets = [t for _, t in base.samples]
    tr_idx, va_idx, te_idx = stratified_split(targets, VAL_SPLIT, TEST_SPLIT, SEED)

    train_ds = Subset(datasets.ImageFolder(DATA_DIR, transform=train_tf), tr_idx)
    val_ds = Subset(datasets.ImageFolder(DATA_DIR, transform=eval_tf), va_idx)
    test_ds = Subset(datasets.ImageFolder(DATA_DIR, transform=eval_tf), te_idx)
    print(f"[i] split -> train {len(train_ds)} | val {len(val_ds)} | test {len(test_ds)}")

    dl = lambda ds, sh: DataLoader(ds, batch_size=BATCH_SIZE, shuffle=sh,
                                   num_workers=NUM_WORKERS, pin_memory=True)
    train_dl, val_dl, test_dl = dl(train_ds, True), dl(val_ds, False), dl(test_ds, False)

    model = efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)
    model = model.to(device)

    # ---- ইচ্ছা করেই plain CrossEntropy: baseline-এর আসল দুর্বলতা দেখতে চাই ----
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_acc, best_state = 0.0, None
    for ep in range(1, EPOCHS + 1):
        model.train()
        run_loss, seen = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * x.size(0)
            seen += x.size(0)
        scheduler.step()

        cm_val = evaluate(model, val_dl, device, n_classes)
        val_acc = np.trace(cm_val) / cm_val.sum()
        print(f"  epoch {ep:02d}/{EPOCHS} | loss {run_loss/seen:.4f} | val_acc {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    torch.save(best_state, f"{OUT_DIR}/baseline_effnetv2s.pt")

    # ================= TEST + ANALYSIS =================
    cm = evaluate(model, test_dl, device, n_classes)
    np.savetxt(f"{OUT_DIR}/confusion_matrix.csv", cm, fmt="%d", delimiter=",",
               header=",".join(classes))
    plot_confusion(cm, classes, f"{OUT_DIR}/confusion_matrix.png")

    metrics = per_class_metrics(cm, classes)
    overall = float(np.trace(cm) / cm.sum())
    macro_recall = float(np.mean([m["recall"] for m in metrics.values()]))
    h2 = cluster_confusion_test(cm, classes, CLUSTER_CLASSES)

    print("\n" + "=" * 70)
    print("PHASE 0 REPORT")
    print("=" * 70)
    print(f"overall accuracy : {overall:.4f}")
    print(f"macro recall     : {macro_recall:.4f}\n")

    print(f"{'class':<22}{'support':>8}{'recall':>9}{'precision':>11}{'f1':>8}")
    for c, m in sorted(metrics.items(), key=lambda kv: kv[1]["recall"]):
        print(f"{c:<22}{m['support']:>8}{m['recall']:>9.3f}{m['precision']:>11.3f}{m['f1']:>8.3f}")

    # ---------- H1 ----------
    worst = min(metrics.items(), key=lambda kv: kv[1]["recall"])[0]
    tiny_recall = metrics[TINY_CLASS]["recall"]
    others = [m["recall"] for c, m in metrics.items() if c != TINY_CLASS]
    print("\n--- H1: tiny-object (Varroa) সবচেয়ে কঠিন? ---")
    print(f"  {TINY_CLASS} recall : {tiny_recall:.3f}")
    print(f"  বাকিদের গড় recall  : {np.mean(others):.3f}")
    print(f"  সবচেয়ে খারাপ class : {worst}")
    if worst == TINY_CLASS:
        print("  ==> H1 SUPPORTED. tiny-object angle-টা শক্ত ভিত্তির উপর দাঁড়াচ্ছে.")
    else:
        print(f"  ==> H1 দুর্বল. '{worst}' বেশি কঠিন. গল্পটা ওদিকে ঘোরানো লাগতে পারে.")

    # ---------- H2 ----------
    print("\n--- H2: causal cluster নিজেদের মধ্যেই confuse করে? ---")
    print(f"  cluster : {CLUSTER_CLASSES}")
    print(f"  cluster class গুলোর মোট ভুল          : {h2['total_errors']}")
    print(f"  ভুলের কত অংশ cluster-এর ভেতরে পড়েছে : {h2['observed_within_cluster_error_share']:.3f}")
    print(f"  random হলে যতটা পড়ার কথা (chance)    : {h2['chance_level']:.3f}")
    print(f"  lift over chance                     : {h2['lift_over_chance']:.2f}x")
    lift = h2["lift_over_chance"]
    if lift and lift >= 1.3:
        print("  ==> H2 SUPPORTED. রোগগুলো সত্যিই biologically-linked ভাবে গুলোচ্ছে.")
        print("      biological causal framing paper-এ ব্যবহার করার মতো শক্ত.")
    elif lift and lift >= 1.05:
        print("  ==> H2 দুর্বলভাবে support করছে. motivation হিসেবে চলবে, দাবি হিসেবে না.")
    else:
        print("  ==> H2 SUPPORTED না. causal-cluster গল্প বাদ; পুরো ওজন tiny-object-এ দে.")

    print("\n  per-class breakdown:")
    for c, d in h2["per_class"].items():
        s = f"{d['within_share']:.3f}" if d["within_share"] is not None else "n/a"
        print(f"    {c:<22} errors={d['errors']:<5} within-cluster={d['within_cluster_errors']:<5} share={s}")

    with open(f"{OUT_DIR}/phase0_report.json", "w") as f:
        json.dump(dict(classes=classes, overall_accuracy=overall,
                       macro_recall=macro_recall, per_class=metrics,
                       h2_cluster_test=h2), f, indent=2)

    print("\n" + "=" * 70)
    print(f"saved -> {OUT_DIR}/confusion_matrix.png | confusion_matrix.csv | phase0_report.json")
    print("=" * 70)


if __name__ == "__main__":
    main()
