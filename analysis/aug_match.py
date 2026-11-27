"""Match each pre-augmented copy (aug_*) to an original image: colour-histogram shortlist
(rotation invariant) + ORB keypoints with RANSAC geometric verification.
args: seg_dir out_csv"""
import sys
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd, cv2

seg, out = Path(sys.argv[1]), sys.argv[2]
cv2.setRNGSeed(0)
orb = cv2.ORB_create(nfeatures=800)
bf = cv2.BFMatcher(cv2.NORM_HAMMING)
recs = []
for c in sorted(d.name for d in seg.iterdir() if d.is_dir()):
    for p in sorted((seg / c).iterdir()):
        img = cv2.imread(str(p))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        fg = (np.abs(img.astype(int) - 128).max(2) > 8).astype(np.uint8)   # not the grey fill
        h = cv2.calcHist([hsv], [0, 1, 2], fg, [12, 8, 8], [0, 180, 0, 256, 0, 256]).flatten()
        h = h / max(h.sum(), 1)
        kp, des = orb.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), fg)
        recs.append(dict(cls=c, file=p.name, aug=p.name.startswith("aug"), hist=h, kp=kp, des=des))
orig = [r for r in recs if not r["aug"]]; aug = [r for r in recs if r["aug"]]
H = np.stack([r["hist"] for r in orig])
def inliers(a, b):
    if a["des"] is None or b["des"] is None or len(a["kp"]) < 8 or len(b["kp"]) < 8:
        return 0
    m = bf.knnMatch(a["des"], b["des"], k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 6:
        return 0
    src = np.float32([a["kp"][g.queryIdx].pt for g in good]); dst = np.float32([b["kp"][g.trainIdx].pt for g in good])
    M, mask = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=6.0)
    return int(mask.sum()) if mask is not None else 0
rows = []
for r in aug:
    d = 0.5 * ((H - r["hist"]) ** 2 / (H + r["hist"] + 1e-9)).sum(1)       # chi-square
    cand = np.argsort(d)[:40]
    same = [i for i, o in enumerate(orig) if o["cls"] == r["cls"]]
    if len(same) <= 200:                                                    # small classes: check every original
        cand = np.unique(np.concatenate([cand, same]))
    best, bi = 0, -1
    for i in cand:
        s = inliers(r, orig[i])
        if s > best:
            best, bi = s, i
    rows.append(dict(cls=r["cls"], file=r["file"], best_inliers=best, match_cls=orig[bi]["cls"] if bi >= 0 else "", match_file=orig[bi]["file"] if bi >= 0 else ""))
df = pd.DataFrame(rows); df.to_csv(out, index=False)
for thr in [12, 20, 30]:
    ok = df["best_inliers"] >= thr
    print(f"\ninlier threshold {thr}: matched {ok.sum()}/{len(df)} ({ok.mean():.1%})")
    for c, g in df.groupby("cls"):
        m = g["best_inliers"] >= thr
        same = (g["match_cls"] == c) & m
        print(f"  {c[:28]:<30} aug {len(g):<5} matched {m.sum():<5} ({m.mean():.0%}) same-class {same.sum():<5} other-class {(m & ~same).sum():<4} "
              f"distinct originals {g.loc[same, 'match_file'].nunique():<4} (of {sum(1 for o in orig if o['cls']==c)})")
print("\ninlier distribution (quantiles):", df["best_inliers"].quantile([.1, .25, .5, .75, .9]).to_dict())
