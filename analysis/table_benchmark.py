"""Table IV: pooled out-of-fold accuracy, balanced accuracy and per-class recall for each configuration.
args: out_csv oof_csv:name [oof_csv:name ...]"""
import sys
import numpy as np, pandas as pd

CL = ["abdomen of abnormal bees", "discolored body (honey bee)", "external parasite", "healthy honey bee photo", "honey bee deformed wing"]
rows = []
for arg in sys.argv[2:]:
    path, name = arg.rsplit(":", 1)
    o = pd.read_csv(path); t, p = o.true.to_numpy(), o.pred.to_numpy()
    rec = [(p[t == c] == c).mean() for c in CL]
    rows.append(dict(config=name, n=len(o), acc=(p == t).mean(), bal_acc=np.mean(rec), **{f"recall_{c}": r for c, r in zip(CL, rec)}))
df = pd.DataFrame(rows); df.to_csv(sys.argv[1], index=False)
print(df.assign(acc=lambda d: (100 * d.acc).round(1), bal_acc=lambda d: (100 * d.bal_acc).round(1)).round(3).to_string(index=False))
