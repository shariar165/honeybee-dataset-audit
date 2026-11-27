"""
==========================================================================
PHASE 0.5 — DATASET INTEGRITY CHECK
==========================================================================
কেন এটা চালাচ্ছি:
  vanilla EfficientNetV2 → 99.13% accuracy. এটা সন্দেহজনকভাবে ভালো।
  scrape-করা dataset-এ এমন হলে সাধারণত দুইটা কারণে হয়:

    A) DUPLICATE LEAKAGE — একই (বা প্রায় একই) ছবি train আর test
       দুই জায়গায়। model মুখস্থ করছে, শিখছে না।

    B) SOURCE SHORTCUT — প্রতিটা class আলাদা website থেকে, তাই আলাদা
       resolution/background/style. model রোগ না দেখে "photographic
       style" দেখে class বলে দিচ্ছে (Clever Hans).

এই script GPU ছাড়াই কয়েক মিনিটে দুইটাই test করে।
--------------------------------------------------------------------------
"""

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

# ============================ CONFIG ============================
DATA_DIR = "/content/destination_folder/research"
SEED = 42
VAL_SPLIT, TEST_SPLIT = 0.15, 0.15   # phase0-এর হুবহু একই split
DHASH_SIZE = 8                        # perceptual hash resolution
NEAR_DUP_MAX_HAMMING = 5              # <=5 bit ভিন্নতা = near-duplicate
# ================================================================


def dhash(path, size=DHASH_SIZE):
    """difference hash — resize/recompress/watermark সহ্য করে।"""
    try:
        img = Image.open(path).convert("L").resize((size + 1, size), Image.LANCZOS)
    except Exception:
        return None
    a = np.asarray(img, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return np.packbits(bits).tobytes()


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def meta_features(path):
    """pixel content নয় — শুধু 'ছবিটা কেমন file' সেই তথ্য।"""
    try:
        img = Image.open(path)
        w, h = img.size
        arr = np.asarray(img.convert("RGB").resize((32, 32)), dtype=np.float32) / 255.0
    except Exception:
        return None
    return [
        w, h, w / max(h, 1), w * h,
        Path(path).stat().st_size,
        *arr.mean(axis=(0, 1)),   # গড় R, G, B
        *arr.std(axis=(0, 1)),    # R, G, B-এর বিস্তার
    ]


def stratified_split(targets, val_frac, test_frac, seed):
    rng = np.random.RandomState(seed)
    targets = np.array(targets)
    tr, va, te = [], [], []
    for c in np.unique(targets):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_te, n_va = int(round(n * test_frac)), int(round(n * val_frac))
        te += idx[:n_te].tolist()
        va += idx[n_te:n_te + n_va].tolist()
        tr += idx[n_te + n_va:].tolist()
    return tr, va, te


def main():
    root = Path(DATA_DIR)
    classes = sorted([d.name for d in root.iterdir() if d.is_dir()])
    print(f"[i] classes: {classes}\n")

    paths, labels = [], []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for ci, c in enumerate(classes):
        for p in sorted((root / c).iterdir()):
            if p.suffix.lower() in exts:
                paths.append(p)
                labels.append(ci)
    print(f"[i] মোট ছবি: {len(paths)}")

    # =====================================================
    # TEST A — DUPLICATE LEAKAGE
    # =====================================================
    print("\n[*] hashing... (একটু সময় নেবে)")
    md5s, dhs = [], []
    for i, p in enumerate(paths):
        if i % 1000 == 0 and i:
            print(f"    {i}/{len(paths)}")
        md5s.append(md5(p))
        dhs.append(dhash(p))

    print("\n" + "=" * 70)
    print("TEST A — DUPLICATE / LEAKAGE")
    print("=" * 70)

    exact = Counter(md5s)
    n_exact_dup = sum(v - 1 for v in exact.values() if v > 1)
    print(f"হুবহু একই ছবি (byte-identical), অতিরিক্ত কপি : {n_exact_dup}"
          f"  ({100*n_exact_dup/len(paths):.1f}%)")

    # near-duplicate: hash bucket + hamming distance
    valid = [(i, h) for i, h in enumerate(dhs) if h is not None]
    hb = np.array([np.frombuffer(h, dtype=np.uint8) for _, h in valid])
    idxs = np.array([i for i, _ in valid])

    groups = defaultdict(list)          # ছবি -> group id (union-find lite)
    parent = list(range(len(idxs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # bucket by first 2 bytes করে O(n^2) এড়ানো
    buckets = defaultdict(list)
    for j in range(len(idxs)):
        buckets[hb[j, 0]].append(j)

    for _, members in buckets.items():
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                ja, jb = members[a], members[b]
                ham = np.unpackbits(hb[ja] ^ hb[jb]).sum()
                if ham <= NEAR_DUP_MAX_HAMMING:
                    union(ja, jb)

    for j in range(len(idxs)):
        groups[find(j)].append(j)

    multi = {g: m for g, m in groups.items() if len(m) > 1}
    n_redundant = sum(len(m) - 1 for m in multi.values())
    print(f"near-duplicate cluster সংখ্যা               : {len(multi)}")
    print(f"অপ্রয়োজনীয় (redundant) ছবি                  : {n_redundant}"
          f"  ({100*n_redundant/len(paths):.1f}%)")

    # cross-class duplicate = label noise (ভয়ংকর)
    cross = 0
    for m in multi.values():
        lab = {labels[idxs[j]] for j in m}
        if len(lab) > 1:
            cross += 1
    print(f"একই ছবি দুই ভিন্ন class-এ (label noise)      : {cross} cluster")

    # আসল প্রশ্ন: phase0-এর split-এ কতটা leak হয়েছিল?
    tr, va, te = stratified_split(labels, VAL_SPLIT, TEST_SPLIT, SEED)
    tr_set, te_set = set(tr), set(te)
    leaked = 0
    for m in multi.values():
        orig = [idxs[j] for j in m]
        if any(o in te_set for o in orig) and any(o in tr_set for o in orig):
            leaked += sum(1 for o in orig if o in te_set)
    print(f"\n>>> test set-এর যে ছবিগুলোর যমজ train-এ ছিল : {leaked}"
          f"  ({100*leaked/max(len(te),1):.1f}% of test set)")

    if leaked / max(len(te), 1) > 0.10:
        print(">>> রায়: গুরুতর LEAKAGE. তোর 99% আসলে মুখস্থ, শেখা নয়।")
        print("    dedupe করে আবার train করতে হবে। accuracy পড়বে — সেটাই আসল সংখ্যা।")
    elif leaked / max(len(te), 1) > 0.02:
        print(">>> রায়: কিছুটা leakage. accuracy সামান্য ফোলানো।")
    else:
        print(">>> রায়: leakage তেমন নেই। ভালো খবর — কিন্তু TEST B দেখ।")

    # =====================================================
    # TEST B — SOURCE SHORTCUT (Clever Hans)
    # =====================================================
    print("\n" + "=" * 70)
    print("TEST B — SOURCE SHORTCUT")
    print("=" * 70)
    print("প্রশ্ন: ছবির *বিষয়বস্তু* না দেখে, শুধু file-এর আকার/রং/আকৃতি")
    print("       দেখে কি class বলে দেওয়া যায়? পারলে = model প্রতারণা করছে।\n")

    X, y = [], []
    for p, l in zip(paths, labels):
        f = meta_features(p)
        if f is not None:
            X.append(f)
            y.append(l)
    X, y = np.array(X), np.array(y)

    clf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    scores = cross_val_score(clf, X, y, cv=5, scoring="accuracy")
    acc = scores.mean()
    majority = Counter(y).most_common(1)[0][1] / len(y)

    print(f"metadata-only accuracy (কোনো pixel content নেই!) : {acc:.4f}")
    print(f"সবচেয়ে বড় class-কেই সবসময় বললে যা হতো         : {majority:.4f}")
    print(f"chance (random)                                  : {1/len(classes):.4f}")

    if acc > majority + 0.20:
        print("\n>>> রায়: SHORTCUT নিশ্চিত. class গুলো আলাদা source থেকে এসেছে —")
        print("    আলাদা resolution/style. model রোগ নয়, 'ছবির উৎস' চিনছে।")
        print("    এটাই তোর 99%-এর আসল কারণ। Reviewer এটাই ধরবে।")
    elif acc > majority + 0.08:
        print("\n>>> রায়: মাঝারি shortcut আছে. উদ্বেগজনক, তদন্ত দরকার।")
    else:
        print("\n>>> রায়: বড় metadata shortcut নেই। এদিকটা পরিষ্কার।")

    print("\n" + "=" * 70)
    print("পরের ধাপ: A-তে leakage পেলে → dedupe → retrain।")
    print("          B-তে shortcut পেলে → dataset-ই মূল সমস্যা, গল্প বদলাতে হবে।")
    print("=" * 70)


if __name__ == "__main__":
    main()
