"""
ANALYZE RESULTS — run after final_experiments.py (CPU only, ~10 seconds)
Answers: which source type does each class come from, and where does the model fail?
"""
import json
from pathlib import Path
import numpy as np

OUT = Path("/content/drive/MyDrive/bee_final")
SUFFIX = ""          # "_quick" for the smoke-test runs
CFGS = ["effnet_ce_random", "effnet_ce", "effnet_cbfocal", "effnet_focal_minaug", "resnet50_ce", "swin_t_ce"]
KINDS = ["date", "seq", "web"]

rows = [l.rstrip("\n").rsplit(",", 1) for l in open(OUT / "groups.csv") if l.strip()]
paths = [r[0] for r in rows]
groups = np.array([r[1] for r in rows])
kind = np.array([g.split(":")[0] for g in groups])
classes = sorted({Path(p).parent.name for p in paths})
short = {c: c.replace(" (honey bee)", "").replace("honey bee ", "").replace(" photo", "")
         .replace("abdomen of abnormal bees", "abnormal abdomen") for c in classes}
y = np.array([classes.index(Path(p).parent.name) for p in paths])


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


print("=" * 72 + "\n[A] SOURCE TYPE x CLASS (originals only)\n" + "=" * 72)
print(f"  {'class':<20}" + "".join(f"{k:>8}" for k in KINDS) + "   largest group (share)")
for ci, c in enumerate(classes):
    m = y == ci
    g, n = np.unique(groups[m], return_counts=True)
    top = g[n.argmax()]
    print(f"  {short[c]:<20}" + "".join(f"{int((kind[m] == k).sum()):>8}" for k in KINDS)
          + f"   {top} ({n.max() / m.sum():.0%})")


def load(cfg):
    idx, t, p, fold = [], [], [], []
    for f in sorted((OUT / "runs").glob(f"{cfg}_fold*{SUFFIX}.json")):
        if SUFFIX == "" and f.stem.endswith("_quick"):
            continue
        r = json.loads(f.read_text())
        k = int(f.stem.split("_fold")[1].split("_")[0])
        idx += r["idx"]; t += r["true"]; p += r["pred"]; fold += [k] * len(r["idx"])
    return np.array(idx), np.array(t), np.array(p), np.array(fold)


print("\n" + "=" * 72 + "\n[B] POOLED OUT-OF-FOLD: balanced acc + per-class recall with 95% Wilson CI\n" + "=" * 72)
for cfg in CFGS:
    idx, t, p, _ = load(cfg)
    if len(idx) == 0:
        continue
    recs = []
    print(f"\n  {cfg}")
    for ci, c in enumerate(classes):
        m = t == ci
        k, n = int((p[m] == ci).sum()), int(m.sum())
        lo, hi = wilson(k, n)
        recs.append(k / max(n, 1))
        print(f"    {short[c]:<20} recall {k / max(n, 1):.3f}  [{lo:.3f}, {hi:.3f}]  ({k}/{n})")
    print(f"    pooled balanced acc: {np.mean(recs):.4f}")

print("\n" + "=" * 72 + "\n[C] RECALL BY SOURCE TYPE (is the failure a source shift?)\n" + "=" * 72)
for cfg in ["effnet_ce_random", "effnet_ce", "swin_t_ce"]:
    idx, t, p, _ = load(cfg)
    if len(idx) == 0:
        continue
    print(f"\n  {cfg}")
    for ci, c in enumerate(classes):
        parts = []
        for k in KINDS:
            m = (t == ci) & (kind[idx] == k)
            if m.sum():
                parts.append(f"{k}: {(p[m] == ci).mean():.2f} (n={m.sum()})")
        print(f"    {short[c]:<20} " + "   ".join(parts))

print("\n" + "=" * 72 + "\n[D] effnet_ce PER FOLD: test size and recall per class\n" + "=" * 72)
idx, t, p, fold = load("effnet_ce")
for k in sorted(set(fold)):
    m = fold == k
    parts = []
    for ci, c in enumerate(classes):
        mc = m & (t == ci)
        if mc.sum():
            parts.append(f"{short[c][:10]} {(p[mc] == ci).mean():.2f}/{mc.sum()}")
    print(f"  fold {k}: " + " | ".join(parts))

print("\n" + "=" * 72 + "\n[E] effnet_ce: WHERE DO MISSED PARASITE IMAGES GO?\n" + "=" * 72)
pi = classes.index(next(c for c in classes if "parasite" in c))
m = t == pi
for ci, c in enumerate(classes):
    print(f"  predicted as {short[c]:<20} {int((p[m] == ci).sum()):>5}")
