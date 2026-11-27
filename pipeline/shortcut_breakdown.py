"""
==========================================================================
PHASE 0.6 — SHORTCUT-এর উৎস কোথায়? (খাঁটি version)
==========================================================================
আগের test বলেছিল "shortcut আছে" — কিন্তু ওতে mean/std RGB ছিল, যেটা
আসলে কিছুটা pixel content. 'discolored body' class তো রঙ নিয়েই, তাই
ওর কিছু অংশ বৈধ হতে পারে। এখন আলাদা করে দেখব।

চারটা আলাদা test — প্রতিটা একটা প্রশ্নের উত্তর দেয়:

  T1  FILE-ONLY      : শুধু width/height/filesize. কোনো pixel নেই।
                       ছবির মাপে মৌমাছির রোগ থাকা অসম্ভব।
                       এখানে যা আসবে = খাঁটি source fingerprint. অকাট্য।

  T2  COLOR-ONLY     : শুধু গড় রং. এর কিছুটা বৈধ (discolored body).

  T3  BORDER-ONLY    : ছবির প্রান্তের pixel — অর্থাৎ background.
                       (Noyan 2022, PlantVillage — ঠিক এই test)
                       মৌমাছি সাধারণত মাঝখানে থাকে, তাই প্রান্ত = পটভূমি.
                       এখানে ভালো accuracy = model পটভূমি চিনছে, রোগ নয়.

  T4  CENTER-CROP    : মাঝখানের ৫০% — যেখানে মৌমাছি থাকার কথা.
                       T3-এর সাথে তুলনা করার জন্য reference.

রায় পড়ার নিয়ম:
  T1 বা T3 >> majority হলে dataset আক্রান্ত। কোনো architecture এটা বাঁচাবে না।
--------------------------------------------------------------------------
"""

from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

# ============================ CONFIG ============================
DATA_DIR = "/content/destination_folder/research"
SEED = 42
BORDER_PX = 4      # প্রান্তের কত pixel চওড়া ফালি নেব
GRID = 16          # ছবিকে GRIDxGRID-এ নামিয়ে আনি
# ================================================================


def extract(path):
    """একবার ছবি খুলে চারটা test-এর feature বের করে নিই।"""
    try:
        img = Image.open(path)
        w, h = img.size
        fsize = Path(path).stat().st_size
        rgb = img.convert("RGB")
    except Exception:
        return None

    # ---- T1: file-only (কোনো pixel নয়) ----
    f_file = [w, h, w / max(h, 1), w * h, fsize, fsize / max(w * h, 1)]

    small = np.asarray(rgb.resize((GRID, GRID), Image.LANCZOS), dtype=np.float32) / 255.0

    # ---- T2: color-only ----
    f_color = [*small.mean(axis=(0, 1)), *small.std(axis=(0, 1))]

    # ---- T3: border-only (background) ----
    b = BORDER_PX
    top, bot = small[:b, :, :], small[-b:, :, :]
    lef, rig = small[b:-b, :b, :], small[b:-b, -b:, :]
    border = np.concatenate([top.reshape(-1, 3), bot.reshape(-1, 3),
                             lef.reshape(-1, 3), rig.reshape(-1, 3)], axis=0)
    f_border = [*border.mean(0), *border.std(0),
                *np.percentile(border, 25, axis=0),
                *np.percentile(border, 75, axis=0)]

    # ---- T4: center crop (যেখানে মৌমাছি থাকার কথা) ----
    q = GRID // 4
    center = small[q:GRID - q, q:GRID - q, :].reshape(-1, 3)
    f_center = [*center.mean(0), *center.std(0),
                *np.percentile(center, 25, axis=0),
                *np.percentile(center, 75, axis=0)]

    return f_file, f_color, f_border, f_center


def run(name, X, y, majority, note=""):
    clf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
    acc = cross_val_score(clf, X, y, cv=5, scoring="accuracy").mean()
    gap = acc - majority
    flag = "!! ALARM" if gap > 0.20 else ("~ সন্দেহজনক" if gap > 0.08 else "ok")
    print(f"  {name:<16} acc={acc:.4f}   majority+{gap:+.3f}   [{flag}]")
    if note:
        print(f"                   {note}")
    return acc


def main():
    root = Path(DATA_DIR)
    classes = sorted([d.name for d in root.iterdir() if d.is_dir()])
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    paths, labels = [], []
    for ci, c in enumerate(classes):
        for p in sorted((root / c).iterdir()):
            if p.suffix.lower() in exts:
                paths.append(p)
                labels.append(ci)
    print(f"[i] {len(paths)} ছবি, {len(classes)} class")

    print("[*] feature বের করছি...")
    F, C, B, K, y = [], [], [], [], []
    for i, (p, l) in enumerate(zip(paths, labels)):
        if i % 2000 == 0 and i:
            print(f"    {i}/{len(paths)}")
        r = extract(p)
        if r is None:
            continue
        F.append(r[0]); C.append(r[1]); B.append(r[2]); K.append(r[3]); y.append(l)

    F, C, B, K, y = map(np.array, (F, C, B, K, y))
    majority = Counter(y).most_common(1)[0][1] / len(y)
    chance = 1 / len(classes)

    print("\n" + "=" * 70)
    print("SHORTCUT BREAKDOWN")
    print("=" * 70)
    print(f"  chance (random)            : {chance:.4f}")
    print(f"  majority-class baseline    : {majority:.4f}")
    print("  --- এর উপরে যা কিছু, তাই shortcut-এর প্রমাণ ---\n")

    a1 = run("T1 FILE-ONLY", F, y, majority, "কোনো pixel নেই — শুধু মাপ ও filesize")
    a2 = run("T2 COLOR-ONLY", C, y, majority, "গড় রং — কিছুটা বৈধ হতে পারে")
    a3 = run("T3 BORDER-ONLY", B, y, majority, "শুধু পটভূমি (Noyan 2022-এর test)")
    a4 = run("T4 CENTER", K, y, majority, "যেখানে মৌমাছি থাকার কথা (reference)")

    print("\n" + "=" * 70)
    print("রায়")
    print("=" * 70)

    verdicts = []
    if a1 > majority + 0.20:
        print(f"[!!] FILE-ONLY = {a1:.3f}. ছবির *মাপ* দিয়েই class বলা যাচ্ছে।")
        print("     ছবির dimension-এ রোগ থাকতে পারে না। এটা খাঁটি source fingerprint।")
        print("     প্রতিটা class আলাদা website/source থেকে এসেছে — অকাট্য প্রমাণ।")
        verdicts.append("file")
    else:
        print(f"[ok] FILE-ONLY = {a1:.3f}. মাপ থেকে বড় leak নেই।")

    if a3 > majority + 0.20:
        print(f"\n[!!] BORDER-ONLY = {a3:.3f}. শুধু *পটভূমি* দেখেই class বলা যাচ্ছে।")
        print("     model মৌমাছি নয়, ছবির পরিবেশ/style চিনছে। Clever Hans নিশ্চিত।")
        verdicts.append("background")
    else:
        print(f"\n[ok] BORDER-ONLY = {a3:.3f}. পটভূমি থেকে বড় leak নেই।")

    if a3 > a4 - 0.05:
        print(f"\n[!!] পটভূমি ({a3:.3f}) প্রায় মৌমাছির অংশের ({a4:.3f}) সমান তথ্য দিচ্ছে।")
        print("     এটাই সবচেয়ে ভয়ংকর লক্ষণ — রোগের চেয়ে পটভূমি সমান informative।")
        verdicts.append("bg>=center")

    print("\n" + "-" * 70)
    if verdicts:
        print("সিদ্ধান্ত: dataset-টা shortcut-এ আক্রান্ত। তোর 99% আসল না।")
        print("          এর উপর যত ভালো architecture বানাস, সব অর্থহীন —")
        print("          কারণ model রোগ শিখছেই না।")
        print("          কিন্তু এই finding-টাই এখন তোর সবচেয়ে দামি সম্পদ।")
    else:
        print("সিদ্ধান্ত: বড় shortcut নেই। তাহলে 99% সত্যি, আর dataset saturated।")
        print("          এখানে paper নেই — কঠিনতর data বা setting লাগবে।")
    print("-" * 70)


if __name__ == "__main__":
    main()
