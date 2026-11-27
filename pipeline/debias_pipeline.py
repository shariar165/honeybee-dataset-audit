"""
==========================================================================
DEBIAS PIPELINE — পর্যায় ১, ২, ৩
==========================================================================
লক্ষ্য: dataset থেকে model-এর "ঠকার রাস্তা" গুলো বন্ধ করা।

  পর্যায় ১  DEDUPE      — duplicate + near-duplicate + cross-class label
                          noise বাদ। (leakage বন্ধ)

  পর্যায় ২  STANDARDIZE — সব ছবি হুবহু একই resolution, একই JPEG quality,
                          EXIF মুছে ফেলা।
                          => T1 (file fingerprint) *গঠনগতভাবেই* মরে যায়,
                             কারণ এখন সব ছবির মাপ সমান। তর্কের জায়গা নেই।

  পর্যায় ৩  SEGMENT     — মৌমাছিকে আলাদা করে crop, background সমান ধূসর।
                          => T3 (background shortcut) মরে যায়।
                          model-কে বাধ্য করা হয় মৌমাছির দিকে তাকাতে।

যা এটা করতে পারে না: capture bias (lens, compression artifact, framing).
সেটা পর্যায় ৫ (group-aware split) + পর্যায় ৬ (augmentation) সামলাবে।

--------------------------------------------------------------------------
Colab-এ আগে:
    !pip install rembg onnxruntime pillow tqdm
--------------------------------------------------------------------------
"""

import hashlib
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

# ============================ CONFIG ============================
SRC_DIR = "/content/destination_folder/research"
OUT_DEDUP = "/content/clean/stage1_dedup"
OUT_STD = "/content/clean/stage2_standard"
OUT_SEG = "/content/clean/stage3_segmented"

TARGET_SIZE = 384          # সব ছবি এই মাপে। পরে 224-তে crop হবে।
JPEG_QUALITY = 90          # সবার জন্য একই — compression fingerprint মারার জন্য
DHASH_SIZE = 8
NEAR_DUP_HAMMING = 5
BG_COLOR = (128, 128, 128) # নিরপেক্ষ ধূসর — কোনো class-এর পক্ষে যায় না
DO_SEGMENT = True          # rembg না থাকলে False দিয়ে পর্যায় ২ পর্যন্ত চালা
# ================================================================

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(root):
    root = Path(root)
    out = []
    for c in sorted([d.name for d in root.iterdir() if d.is_dir()]):
        for p in sorted((root / c).iterdir()):
            if p.suffix.lower() in EXTS:
                out.append((p, c))
    return out


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(path, size=DHASH_SIZE):
    try:
        img = Image.open(path).convert("L").resize((size + 1, size), Image.LANCZOS)
    except Exception:
        return None
    a = np.asarray(img, dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten())


# ==========================================================
# পর্যায় ১ — DEDUPE
# ==========================================================
def stage1_dedupe():
    print("\n" + "=" * 68)
    print("পর্যায় ১ — DEDUPE")
    print("=" * 68)

    items = list_images(SRC_DIR)
    print(f"শুরুতে: {len(items)} ছবি")

    hashes = []
    valid = []
    for p, c in items:
        h = dhash(p)
        if h is not None:
            hashes.append(h)
            valid.append((p, c))
    hb = np.array(hashes)

    # union-find দিয়ে near-duplicate cluster
    parent = list(range(len(valid)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    buckets = defaultdict(list)
    for j in range(len(valid)):
        buckets[hb[j, 0]].append(j)

    for members in buckets.values():
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                ja, jb = members[a], members[b]
                if np.unpackbits(hb[ja] ^ hb[jb]).sum() <= NEAR_DUP_HAMMING:
                    union(ja, jb)

    groups = defaultdict(list)
    for j in range(len(valid)):
        groups[find(j)].append(j)

    kept, dropped_dup, dropped_noise = [], 0, 0
    for members in groups.values():
        labels = {valid[j][1] for j in members}
        if len(labels) > 1:
            # একই ছবি দুই class-এ => label noise. পুরো cluster বাদ।
            dropped_noise += len(members)
            continue
        kept.append(members[0])              # cluster থেকে একটাই রাখি
        dropped_dup += len(members) - 1

    print(f"বাদ: {dropped_dup} duplicate/near-duplicate")
    print(f"বাদ: {dropped_noise} label-noise (একই ছবি দুই class-এ)")
    print(f"থাকল: {len(kept)} ছবি")

    out = Path(OUT_DEDUP)
    if out.exists():
        shutil.rmtree(out)
    for j in kept:
        p, c = valid[j]
        d = out / c
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, d / p.name)

    print(f"class বণ্টন: {dict(Counter(valid[j][1] for j in kept))}")
    return out


# ==========================================================
# পর্যায় ২ — STANDARDIZE  (T1 killer)
# ==========================================================
def stage2_standardize(src):
    print("\n" + "=" * 68)
    print("পর্যায় ২ — STANDARDIZE  (file fingerprint হত্যা)")
    print("=" * 68)
    print(f"সব ছবি -> {TARGET_SIZE}x{TARGET_SIZE}, JPEG q={JPEG_QUALITY}, EXIF মুছে")

    out = Path(OUT_STD)
    if out.exists():
        shutil.rmtree(out)

    items = list_images(src)
    for i, (p, c) in enumerate(items):
        if i % 1000 == 0 and i:
            print(f"  {i}/{len(items)}")
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            continue

        # aspect ratio রাখি, বাকিটা ধূসর দিয়ে ভরি (center-pad)
        w, h = img.size
        s = TARGET_SIZE / max(w, h)
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
        canvas = Image.new("RGB", (TARGET_SIZE, TARGET_SIZE), BG_COLOR)
        canvas.paste(img, ((TARGET_SIZE - img.width) // 2,
                           (TARGET_SIZE - img.height) // 2))

        d = out / c
        d.mkdir(parents=True, exist_ok=True)
        # নতুন করে save => EXIF নেই, একই encoder, একই quality
        canvas.save(d / f"{p.stem}.jpg", "JPEG", quality=JPEG_QUALITY, optimize=False)

    print(">>> এখন সব ছবির মাপ সমান। T1 আর কাজ করতে পারবে না — গঠনগতভাবেই।")
    return out


# ==========================================================
# পর্যায় ৩ — SEGMENT  (T3 killer)
# ==========================================================
def stage3_segment(src):
    print("\n" + "=" * 68)
    print("পর্যায় ৩ — SEGMENT  (background hattyā)")
    print("=" * 68)

    try:
        from rembg import new_session, remove
    except ImportError:
        print("!! rembg নেই. চালা:  !pip install rembg onnxruntime")
        print("   আপাতত পর্যায় ২-এর output নিয়েই এগো (কিন্তু T3 বেঁচে থাকবে).")
        return src

    session = new_session("u2net")
    out = Path(OUT_SEG)
    if out.exists():
        shutil.rmtree(out)

    items = list_images(src)
    failed = 0
    for i, (p, c) in enumerate(items):
        if i % 200 == 0 and i:
            print(f"  {i}/{len(items)}  (ব্যর্থ: {failed})")
        try:
            img = Image.open(p).convert("RGB")
            cut = remove(img, session=session)          # RGBA
            alpha = np.asarray(cut)[:, :, 3]

            ys, xs = np.where(alpha > 30)
            if len(xs) < 200:            # segmentation ব্যর্থ — মৌমাছি খুঁজে পায়নি
                failed += 1
                continue

            # bbox + একটু margin
            x0, x1 = max(0, xs.min() - 8), min(img.width, xs.max() + 8)
            y0, y1 = max(0, ys.min() - 8), min(img.height, ys.max() + 8)

            # background সমান ধূসর করে বসাই
            bg = Image.new("RGB", cut.size, BG_COLOR)
            bg.paste(cut, mask=cut.split()[3])
            bee = bg.crop((x0, y0, x1, y1))

            # আবার square canvas-এ — মাপ আবারও সবার সমান
            w, h = bee.size
            s = TARGET_SIZE / max(w, h)
            bee = bee.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
            canvas = Image.new("RGB", (TARGET_SIZE, TARGET_SIZE), BG_COLOR)
            canvas.paste(bee, ((TARGET_SIZE - bee.width) // 2,
                               (TARGET_SIZE - bee.height) // 2))

            d = out / c
            d.mkdir(parents=True, exist_ok=True)
            canvas.save(d / f"{p.stem}.jpg", "JPEG", quality=JPEG_QUALITY)
        except Exception:
            failed += 1

    kept = len(list_images(out))
    print(f"\nসফল: {kept} | ব্যর্থ: {failed}")
    print(f"class বণ্টন: {dict(Counter(c for _, c in list_images(out)))}")
    print("\n!! সতর্কতা: segmentation-এ কিছু ছবি হারাবে। যদি কোনো class-এ")
    print("   অনুপাতে বেশি হারায়, সেটা নিজেই একটা bias — রিপোর্টে লিখতে হবে।")
    return out


if __name__ == "__main__":
    d1 = stage1_dedupe()
    d2 = stage2_standardize(d1)
    d3 = stage3_segment(d2) if DO_SEGMENT else d2

    print("\n" + "=" * 68)
    print("শেষ। এখন এই folder-এ পরিষ্কার data:")
    print(f"  {d3}")
    print("পরের ধাপ: honest_eval.py চালা — re-audit + group-aware split.")
    print("=" * 68)
