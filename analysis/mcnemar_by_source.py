"""Per-image McNemar comparison of two models (Section V-D), split by image source, against folder labels
and against source labels. args: data/provenance.csv oof_model_A.csv oof_model_B.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest
prov = pd.read_csv(sys.argv[1], dtype={"v_label": str}); prov = prov[~prov["aug"]].set_index(["cls", "stem"])
def load(p):
    o = pd.read_csv(p); o["cls"] = o["path"].map(lambda s: Path(s).parent.name); o["stem"] = o["path"].map(lambda s: Path(s).stem)
    o = o.join(prov[["source", "v_label"]], on=["cls", "stem"]).set_index("path")
    o["fix"] = np.where((o.source == "VarroaDataset") & (o.v_label == "0"), "healthy honey bee photo", o["true"])
    return o
e, s = load(sys.argv[2]), load(sys.argv[3]); s = s.loc[e.index]
for lab in ["true", "fix"]:
    ce, cs = e["pred"] == e[lab], s["pred"] == s[lab]
    print(f"\n[{lab} labels] discordant pairs by source (EffNet-only correct / Swin-only correct)")
    for src in ["VarroaDataset", "BeeImage", "web"]:
        m = e["source"] == src
        b, c = int((ce & ~cs & m).sum()), int((~ce & cs & m).sum())
        p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1
        print(f"   {src:<14} n={int(m.sum()):<5} effnet-only {b:<4} swin-only {c:<4} exact p={p:.2g}")
    for cls in sorted(e["true"].unique()):
        m = (e["true"] == cls) & (e["source"] != "VarroaDataset")
        b, c = int((ce & ~cs & m).sum()), int((~ce & cs & m).sum())
        print(f"     non-Varroa {cls[:22]:<24} effnet-only {b:<4} swin-only {c:<4}")
