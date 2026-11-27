"""Reproduce the source-grouped 5-fold split used by pipeline/final_experiments.py.

The training runs used scikit-learn < 1.8. In those versions StratifiedGroupKFold(shuffle=True) shuffles the
per-group class counts but not the group ids, so folds are balanced on mismatched counts (fixed in 1.8).
This script re-implements both versions, checks which one matches the fold sizes printed in the training
log, and writes the per-image fold assignment of the matching version.

args: groups_csv experiment_log out_csv
"""
import re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd

G = pd.read_csv(sys.argv[1])
CL = sorted(G.path.map(lambda s: Path(s).parent.name).unique())
y = G.path.map(lambda s: CL.index(Path(s).parent.name)).to_numpy(); groups = G.group.to_numpy()
log = open(sys.argv[2], encoding="utf-8", errors="replace").read()
logged = {}
for k, te in re.findall(r"fold (\d): train \[[\d, ]+\] \| test \[([\d, ]+)\]", log):
    v = [int(x) for x in te.split(",")]
    assert logged.setdefault(int(k), v) == v, "fold sizes differ between runs"


def best_fold(cnt_fold, y_cnt, g, k):
    best, me, ms = None, np.inf, np.inf
    for i in range(k):
        cnt_fold[i] += g; ev = np.mean(np.std(cnt_fold / y_cnt.reshape(1, -1), axis=0)); cnt_fold[i] -= g
        s = cnt_fold[i].sum()
        if ev < me or (np.isclose(ev, me) and s < ms):
            best, me, ms = i, ev, s
    return best


def sgkf(y, groups, k=5, seed=42, old=True):
    rng = np.random.RandomState(seed)
    _, y_inv, y_cnt = np.unique(y, return_inverse=True, return_counts=True)
    _, g_inv, g_cnt = np.unique(groups, return_inverse=True, return_counts=True)
    cpg = np.zeros((len(g_cnt), len(y_cnt)))
    for c, g in zip(y_inv, g_inv):
        cpg[g, c] += 1
    order = np.arange(len(g_cnt))
    if old:
        rng.shuffle(cpg)                      # scikit-learn < 1.8: counts shuffled, group ids not
    else:
        rng.shuffle(order); cpg = cpg[order]  # scikit-learn >= 1.8
    cnt_fold = np.zeros((k, len(y_cnt))); gpf = defaultdict(set)
    for gi in np.argsort(-np.std(cpg, axis=1), kind="mergesort"):
        b = best_fold(cnt_fold, y_cnt, cpg[gi], k); cnt_fold[b] += cpg[gi]; gpf[b].add(order[gi])
    fold = np.full(len(y), -1)
    for i in range(k):
        fold[np.isin(g_inv, list(gpf[i]))] = i
    return fold


for old in (False, True):
    fold = sgkf(y, groups, old=old)
    got = {i: np.bincount(y[fold == i], minlength=len(CL)).tolist() for i in range(5)}
    vds = [int(pd.Series(groups[fold == i]).str.startswith("date:").sum()) for i in range(5)]
    match = got == logged
    print(f"{'scikit-learn < 1.8' if old else 'scikit-learn >= 1.8'}: matches log fold by fold: {match}")
    for i in range(5):
        print(f"   fold {i} test {got[i]} | VarroaDataset frames: {vds[i]}")
    if old and match:
        pd.DataFrame({"path": G.path, "group": groups, "fold": fold}).to_csv(sys.argv[3], index=False)
        print("written", sys.argv[3])
