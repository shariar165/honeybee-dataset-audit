"""Describe the geometric transforms of matched aug_* copies: re-estimate the affine map between each
copy and its matched original (ORB + RANSAC, as in aug_match.py) and decompose it.
args: seg_dir aug_matches_csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, cv2
seg = Path(sys.argv[1]); A = pd.read_csv(sys.argv[2]); A = A[A.best_inliers >= 30]
cv2.setRNGSeed(0); orb = cv2.ORB_create(nfeatures=800); bf = cv2.BFMatcher(cv2.NORM_HAMMING)
def feats(p):
    img = cv2.imread(str(p)); fg = (np.abs(img.astype(int) - 128).max(2) > 8).astype(np.uint8)
    return orb.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), fg)
out = []
for _, r in A.iterrows():
    kb, db = feats(seg / r.match_cls / r.match_file); ka, da = feats(seg / r.cls / r.file)
    m = bf.knnMatch(db, da, k=2); good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 6: continue
    src = np.float32([kb[g.queryIdx].pt for g in good]); dst = np.float32([ka[g.trainIdx].pt for g in good])
    M, mask = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=6.0)
    if M is None or mask.sum() < 30: continue
    a, b, c, d = M[0, 0], M[0, 1], M[1, 0], M[1, 1]; det = a * d - b * c
    refl = det < 0
    if refl: a, c = -a, -c          # undo a horizontal flip before reading the angle
    out.append(dict(refl=refl, scale=np.sqrt(abs(det)), rot=np.degrees(np.arctan2(c, a)), shift=np.hypot(M[0, 2], M[1, 2])))
D = pd.DataFrame(out)
print("pairs re-estimated:", len(D), "of", len(A))
print("reflected (flip): %.1f%%" % (100 * D.refl.mean()))
print("|rotation| > 5 deg: %.1f%%; rotation 5/50/95 pct:" % (100 * (D.rot.abs() > 5).mean()), np.percentile(D.rot, [5, 50, 95]).round(1))
print("scale 5/50/95 pct:", np.percentile(D.scale, [5, 50, 95]).round(2), "| scale outside 0.95-1.05: %.1f%%" % (100 * ((D.scale < .95) | (D.scale > 1.05)).mean()))
print("max |rotation|: %.1f" % D.rot.abs().max())
