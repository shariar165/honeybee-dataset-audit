"""Model-free probes (Table II, debiased columns) on the 5,824 debiased originals, with the same groups as the CNN CV.
Splits: random (stratified), grouped (videos / sessions / web clusters), dataset held out (VarroaDataset and
BeeImage one group each, web clusters as in the group file).  args: seg_dir data/groups.csv data/provenance.csv out_json   (needs the processed images)"""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score
seg = Path(sys.argv[1])
G = pd.read_csv(sys.argv[2])  # columns: path (class/file), group
G["cls"] = G.path.map(lambda s: Path(s).parent.name); G["file"] = G.path.map(lambda s: Path(s).name)
P = pd.read_csv(sys.argv[3]); P = P[~P["aug"]][["cls", "file", "source"]]
G = G.merge(P, on=["cls", "file"], how="left"); assert G.source.notna().all() and len(G) == 5824
GRID, B = 16, 4
F = {"T1 file size": [], "T2 global colour": [], "T3 border": [], "T4 centre": []}
for c, f in zip(G.cls, G.file):
    p = seg / c / f
    s = np.asarray(Image.open(p).convert("RGB").resize((GRID, GRID), Image.LANCZOS), dtype=np.float32) / 255.0
    F["T1 file size"].append([p.stat().st_size])
    F["T2 global colour"].append([*s.mean((0, 1)), *s.std((0, 1))])
    b = np.concatenate([s[:B].reshape(-1, 3), s[-B:].reshape(-1, 3), s[B:-B, :B].reshape(-1, 3), s[B:-B, -B:].reshape(-1, 3)])
    F["T3 border"].append([*b.mean(0), *b.std(0), *np.percentile(b, 25, 0), *np.percentile(b, 75, 0)])
    q = GRID // 4; k = s[q:GRID - q, q:GRID - q].reshape(-1, 3)
    F["T4 centre"].append([*k.mean(0), *k.std(0), *np.percentile(k, 25, 0), *np.percentile(k, 75, 0)])
y = G.cls.to_numpy(); grp = G.group.to_numpy()
dg = np.where(G.source == "VarroaDataset", "VarroaDataset", np.where(G.source == "BeeImage", "BeeImage", G.group))
res = {"n": len(y), "majority": Counter(y).most_common(1)[0][1] / len(y)}
splits = {"random": lambda X: StratifiedKFold(5, shuffle=True, random_state=42).split(X, y),
          "group": lambda X: StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, grp),
          "dataset": lambda X: StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, dg)}
for name, X in F.items():
    X = np.array(X)
    for sp, cv in splits.items():
        pred = np.empty(len(y), dtype=object)
        for tr, te in cv(X):
            pred[te] = RandomForestClassifier(300, random_state=42, n_jobs=-1).fit(X[tr], y[tr]).predict(X[te])
        res[f"{name}|{sp}"] = dict(acc=accuracy_score(y, pred), bal=balanced_accuracy_score(y, pred))
        print(f"{name:<18} {sp:<8} acc {100 * res[f'{name}|{sp}']['acc']:.1f} | bal {100 * res[f'{name}|{sp}']['bal']:.1f}")
print("majority", round(100 * res["majority"], 1))
for k, (tr, te) in enumerate(splits["group"](np.zeros((len(y), 1)))):
    print("group fold", k, "VarroaDataset videos in test:", sorted(set(grp[te][G.source.to_numpy()[te] == "VarroaDataset"])))
json.dump(res, open(sys.argv[4], "w"), indent=1)
