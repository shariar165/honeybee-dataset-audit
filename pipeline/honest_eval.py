"""
==========================================================================
HONEST EVAL — পর্যায় ৪, ৫, ৬
==========================================================================
debias_pipeline.py চালানোর *পরে* এটা চালাতে হবে।

  পর্যায় ৪  RE-AUDIT   — T1/T3 আবার চালিয়ে প্রমাণ করা যে shortcut মরেছে।
                          (paper-এ এটাই তোর "before vs after" টেবিল)

  পর্যায় ৫  GROUP SPLIT — এটাই plan-এর হৃদপিণ্ড।
                          per-image source save করা হয়নি, কিন্তু source-এর
                          *ছাপ* ছবিতেই আছে। তাই capture-signature দিয়ে
                          cluster করে pseudo-source বানাই, তারপর সেই cluster
                          ধরে split করি — একটা source হয় পুরো train-এ, নয়
                          পুরো test-এ। কখনো দুই জায়গায় না।
                          => model আর source মুখস্থ করে জিততে পারবে না।

  পর্যায় ৬  HONEST TRAIN — capture-invariance augmentation সহ retrain.
                          random JPEG quality, random blur, random resize —
                          যাতে model capture-style-কে ভরসা করতে না পারে।

দুইটা সংখ্যা বের হবে:
   (a) random split      -> ফোলানো সংখ্যা (পুরনোটা যেমন ছিল)
   (b) group-aware split -> **আসল সংখ্যা**
   এই দুইটার ফারাকই তোর paper-এর সবচেয়ে দামি ফলাফল।

সততা: pseudo-source cluster আনুমানিক, ground truth নয়। এটা paper-এর
       limitation-এ স্পষ্ট লিখতে হবে। কিন্তু random split-এর চেয়ে
       অনেক বেশি সৎ।
--------------------------------------------------------------------------
"""

import io
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

# ============================ CONFIG ============================
RAW_DIR = "/content/destination_folder/research"      # আসল (তুলনার জন্য)
CLEAN_DIR = "/content/clean/stage3_segmented"         # debias করা
N_PSEUDO_SOURCES = 25        # আনুমানিক source সংখ্যা (তোর list-এ ~40 ছিল)
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15
LR = 3e-4
SEED = 42
# ================================================================

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def list_images(root):
    root = Path(root)
    classes = sorted([d.name for d in root.iterdir() if d.is_dir()])
    items = []
    for ci, c in enumerate(classes):
        for p in sorted((root / c).iterdir()):
            if p.suffix.lower() in EXTS:
                items.append((p, ci))
    return items, classes


# ==========================================================
# capture signature — "এই ছবিটা কোন যন্ত্র/সাইট থেকে এসেছে"
# ==========================================================
def capture_signature(path):
    """
    ছবির *বিষয়বস্তু* নয়, ছবির *ধরন*. এগুলোই source-এর আঙুলের ছাপ:
      - JPEG re-compression কতটা সহজে হয় (compressibility)
      - high-frequency noise (sensor/lens/upscaling-এর ছাপ)
      - global color grading
      - sharpness
    """
    try:
        img = Image.open(path).convert("RGB")
    except Exception:
        return None

    small = img.resize((128, 128), Image.LANCZOS)
    a = np.asarray(small, dtype=np.float32) / 255.0

    # re-compressibility: একই quality-তে save করলে কত byte হয়
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=75)
    compress = len(buf.getvalue()) / (128 * 128)

    # high-frequency energy (blur করে বিয়োগ)
    blur = np.asarray(small.filter(ImageFilter.GaussianBlur(2)), dtype=np.float32) / 255.0
    hf = float(np.abs(a - blur).mean())
    hf_std = float(np.abs(a - blur).std())

    # laplacian-ish sharpness
    g = a.mean(2)
    sharp = float(np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean())

    return [
        compress, hf, hf_std, sharp,
        *a.mean((0, 1)), *a.std((0, 1)),
        float(np.percentile(g, 5)), float(np.percentile(g, 95)),
    ]


# ==========================================================
# পর্যায় ৪ — RE-AUDIT
# ==========================================================
def audit(root, tag):
    items, classes = list_images(root)
    F, B, y = [], [], []
    for p, l in items:
        try:
            img = Image.open(p).convert("RGB")
            w, h = img.size
            fs = p.stat().st_size
            s = np.asarray(img.resize((16, 16), Image.LANCZOS), dtype=np.float32) / 255.0
        except Exception:
            continue
        F.append([w, h, w / max(h, 1), w * h, fs])
        b = 4
        border = np.concatenate([
            s[:b].reshape(-1, 3), s[-b:].reshape(-1, 3),
            s[b:-b, :b].reshape(-1, 3), s[b:-b, -b:].reshape(-1, 3)], 0)
        B.append([*border.mean(0), *border.std(0)])
        y.append(l)

    F, B, y = np.array(F), np.array(B), np.array(y)
    maj = Counter(y).most_common(1)[0][1] / len(y)

    def sc(X):
        clf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
        return cross_val_score(clf, X, y, cv=5).mean()

    t1, t3 = sc(F), sc(B)
    print(f"\n  [{tag}]  majority={maj:.3f}")
    print(f"     T1 file-only    : {t1:.4f}   (majority+{t1-maj:+.3f})")
    print(f"     T3 border-only  : {t3:.4f}   (majority+{t3-maj:+.3f})")
    return dict(majority=maj, t1=t1, t3=t3)


# ==========================================================
# পর্যায় ৫ — PSEUDO-SOURCE GROUP SPLIT
# ==========================================================
def pseudo_source_split(items, n_clusters=N_PSEUDO_SOURCES):
    print("\n[*] capture signature বের করছি...")
    sigs, keep = [], []
    for i, (p, l) in enumerate(items):
        if i % 1000 == 0 and i:
            print(f"    {i}/{len(items)}")
        s = capture_signature(p)
        if s is not None:
            sigs.append(s)
            keep.append((p, l))
    X = StandardScaler().fit_transform(np.array(sigs))

    km = KMeans(n_clusters=n_clusters, random_state=SEED, n_init=10)
    groups = km.fit_predict(X)

    y = np.array([l for _, l in keep])

    # একটা cluster কতটা "একটা class-এই আটকে আছে" — বেশি হলে বুঝব
    # source আর class সত্যিই জড়িয়ে আছে
    purity = []
    for g in range(n_clusters):
        m = groups == g
        if m.sum() > 0:
            purity.append(Counter(y[m]).most_common(1)[0][1] / m.sum())
    print(f"\n  pseudo-source cluster: {n_clusters}")
    print(f"  গড় cluster purity   : {np.mean(purity):.3f}")
    print("  (১.০-র কাছে মানে প্রতিটা source প্রায় একটাই class — মারাত্মক জট)")

    # cluster ধরে split: cluster গুলোকে ভাগ করি, ছবি নয়
    rng = np.random.RandomState(SEED)
    order = rng.permutation(n_clusters)
    n_test_g = max(1, int(round(n_clusters * 0.20)))
    n_val_g = max(1, int(round(n_clusters * 0.15)))
    test_g = set(order[:n_test_g])
    val_g = set(order[n_test_g:n_test_g + n_val_g])

    tr = [i for i, g in enumerate(groups) if g not in test_g and g not in val_g]
    va = [i for i, g in enumerate(groups) if g in val_g]
    te = [i for i, g in enumerate(groups) if g in test_g]
    return keep, tr, va, te, groups


def random_split(n, seed=SEED):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    n_te, n_va = int(n * 0.20), int(n * 0.15)
    return idx[n_te + n_va:].tolist(), idx[n_te:n_te + n_va].tolist(), idx[:n_te].tolist()


# ==========================================================
# পর্যায় ৬ — HONEST TRAIN
# ==========================================================
class RandomJPEG:
    """random quality-তে re-compress => compression fingerprint নষ্ট"""
    def __call__(self, img):
        q = random.randint(30, 95)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class DS(Dataset):
    def __init__(self, items, idxs, tf):
        self.items = [items[i] for i in idxs]
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, l = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), l


def make_tf(train):
    w = EfficientNet_V2_S_Weights.IMAGENET1K_V1.transforms()
    if train:
        return transforms.Compose([
            RandomJPEG(),                                  # capture invariance
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
            transforms.RandomApply([transforms.GaussianBlur(3)], p=0.3),
            transforms.ToTensor(),
            transforms.Normalize(w.mean, w.std),
            transforms.RandomErasing(p=0.25),
        ])
    return transforms.Compose([
        transforms.Resize(int(IMG_SIZE * 1.14)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(w.mean, w.std),
    ])


def train_eval(items, tr, va, te, classes, tag):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr_dl = DataLoader(DS(items, tr, make_tf(True)), BATCH_SIZE, shuffle=True, num_workers=4)
    va_dl = DataLoader(DS(items, va, make_tf(False)), BATCH_SIZE, num_workers=4)
    te_dl = DataLoader(DS(items, te, make_tf(False)), BATCH_SIZE, num_workers=4)

    m = efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(classes))
    m = m.to(dev)

    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    crit = nn.CrossEntropyLoss()

    def ev(dl):
        m.eval()
        cm = np.zeros((len(classes), len(classes)), dtype=int)
        with torch.no_grad():
            for x, y in dl:
                pr = m(x.to(dev)).argmax(1).cpu().numpy()
                for t, p in zip(y.numpy(), pr):
                    cm[t, p] += 1
        return cm

    best, best_sd = 0, None
    for ep in range(1, EPOCHS + 1):
        m.train()
        for x, y in tr_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            crit(m(x), y).backward()
            opt.step()
        sch.step()
        cm = ev(va_dl)
        acc = np.trace(cm) / max(cm.sum(), 1)
        if acc > best:
            best, best_sd = acc, {k: v.cpu().clone() for k, v in m.state_dict().items()}
        print(f"    [{tag}] ep {ep:02d} val_acc {acc:.4f}")

    m.load_state_dict(best_sd)
    cm = ev(te_dl)
    acc = np.trace(cm) / max(cm.sum(), 1)
    rec = [cm[i, i] / max(cm[i].sum(), 1) for i in range(len(classes))]
    return acc, float(np.mean(rec)), dict(zip(classes, rec)), cm


if __name__ == "__main__":
    set_seed(SEED)

    print("=" * 68)
    print("পর্যায় ৪ — RE-AUDIT (shortcut মরেছে কি?)")
    print("=" * 68)
    a_raw = audit(RAW_DIR, "আগে (raw)")
    a_cln = audit(CLEAN_DIR, "পরে (debiased)")

    print("\n  >>> T1 কমেছে: "
          f"{a_raw['t1']:.3f} -> {a_cln['t1']:.3f}")
    print(f"  >>> T3 কমেছে: {a_raw['t3']:.3f} -> {a_cln['t3']:.3f}")
    print("  (এই টেবিলটাই paper-এ যাবে)")

    items, classes = list_images(CLEAN_DIR)
    print(f"\n[i] পরিষ্কার data: {len(items)} ছবি, class: {classes}")

    print("\n" + "=" * 68)
    print("পর্যায় ৫+৬ — দুই split-এ train")
    print("=" * 68)

    # (a) random split — ফোলানো সংখ্যা
    tr, va, te = random_split(len(items))
    acc_r, mrec_r, rec_r, _ = train_eval(items, tr, va, te, classes, "random")

    # (b) group-aware split — আসল সংখ্যা
    kept, tr2, va2, te2, groups = pseudo_source_split(items)
    acc_g, mrec_g, rec_g, cm_g = train_eval(kept, tr2, va2, te2, classes, "group")

    print("\n" + "=" * 68)
    print("চূড়ান্ত ফলাফল")
    print("=" * 68)
    print(f"  random split (ফোলানো)      : acc {acc_r:.4f} | macro-recall {mrec_r:.4f}")
    print(f"  group-aware split (আসল)    : acc {acc_g:.4f} | macro-recall {mrec_g:.4f}")
    print(f"  ধস                          : {(acc_r - acc_g)*100:.1f} শতাংশ পয়েন্ট")

    print("\n  group-aware split-এ per-class recall (এটাই সত্যি):")
    for c, r in sorted(rec_g.items(), key=lambda kv: kv[1]):
        print(f"    {c:<30} {r:.3f}")

    print("\n" + "-" * 68)
    drop = acc_r - acc_g
    if drop > 0.15:
        print("  বড় ধস => আগের 99% সত্যিই source মুখস্থ ছিল।")
        print("  এই ধসটাই তোর paper-এর কেন্দ্রীয় ফলাফল।")
        print("  আর group-split-এর নিচু সংখ্যাগুলোই এখন আসল headroom —")
        print("  তোর architecture এখানে সত্যিকারের উন্নতি দেখাতে পারবে।")
    else:
        print("  ধস ছোট => হয় debiasing খুব ভালো কাজ করেছে,")
        print("  নয়তো pseudo-source cluster আসল source ধরতে পারেনি।")
        print("  cluster purity সংখ্যাটা দেখে বুঝতে হবে।")
    print("-" * 68)
