"""Re-score out-of-fold predictions against the VarroaDataset per-image annotation.
args: provenance_csv out_json oof_csv:name [oof_csv:name ...]
"""
import json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, binomtest, chi2
from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score

PAR, HEA = "external parasite", "healthy honey bee photo"
prov = pd.read_csv(sys.argv[1], dtype={"v_label": str})
prov = prov[~prov["aug"]].set_index(["cls", "stem"])
out_json = sys.argv[2]
rng = np.random.default_rng(0)
B = 2000

def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d
    h = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return max(0.0, c-h), min(1.0, c+h)

def or_ci(a, b, c, d):
    """odds ratio (a*d)/(b*c), Woolf CI, Haldane +0.5 if any zero"""
    if min(a, b, c, d) == 0:
        a, b, c, d = a+.5, b+.5, c+.5, d+.5
    o = (a*d)/(b*c); se = math.sqrt(1/a + 1/b + 1/c + 1/d)
    return o, math.exp(math.log(o) - 1.96*se), math.exp(math.log(o) + 1.96*se)

def mh_or(tables):
    num = sum(a*d/(a+b+c+d) for a, b, c, d in tables)
    den = sum(b*c/(a+b+c+d) for a, b, c, d in tables)
    return num / den if den else float("inf")

def boot_ci(fn, *arrays):
    n = len(arrays[0]); vals = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        vals.append(fn(*[a[i] for a in arrays]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

def metrics(t, p, labels):
    return dict(acc=accuracy_score(t, p), bal=balanced_accuracy_score(t, p),
                f1=f1_score(t, p, labels=labels, average="macro", zero_division=0))

results = {}
preds = {}
for arg in sys.argv[3:]:
    path, name = arg.rsplit(":", 1)
    o = pd.read_csv(path)
    o["cls"] = o["path"].map(lambda s: Path(s).parent.name)
    o["stem"] = o["path"].map(lambda s: Path(s).stem)
    assert (o["cls"] == o["true"]).all()
    o = o.join(prov[["source", "v_label", "v_video"]], on=["cls", "stem"])
    assert o["source"].notna().all(), "unmatched rows"
    preds[name] = o
    labels = sorted(o["true"].unique())
    R = {"n": len(o)}
    # reported (folder-level) labels, pooled
    R["orig"] = metrics(o["true"], o["pred"], labels)
    R["orig_recall"] = {c: float((o.loc[o["true"] == c, "pred"] == c).mean()) for c in labels}
    # corrected labels: source-healthy VarroaDataset frames -> healthy
    o["true_fix"] = np.where((o["source"] == "VarroaDataset") & (o["v_label"] == "0"), HEA, o["true"])
    R["fix"] = metrics(o["true_fix"], o["pred"], labels)
    R["fix_recall"] = {c: float((o.loc[o["true_fix"] == c, "pred"] == c).mean()) for c in labels}
    R["fix_n"] = o["true_fix"].value_counts().to_dict()
    t = o["true_fix"].to_numpy(); p = o["pred"].to_numpy(); t0 = o["true"].to_numpy()
    R["fix_bal_ci"] = boot_ci(lambda a, b: balanced_accuracy_score(a, b), t, p)
    R["orig_bal_ci"] = boot_ci(lambda a, b: balanced_accuracy_score(a, b), t0, p)
    R["fix_acc_ci"] = boot_ci(lambda a, b: float((a == b).mean()), t, p)
    pp = o["pred"] == PAR
    R["parasite_precision_orig"] = float((o.loc[pp, "true"] == PAR).mean())
    R["parasite_precision_fix"] = float((o.loc[pp, "true_fix"] == PAR).mean())
    R["n_pred_parasite"] = int(pp.sum())
    # VarroaDataset frames: called parasite vs source annotation
    v = o[o["source"] == "VarroaDataset"].copy()
    v["inf"] = v["v_label"].isin(["1", "3"])
    v["callp"] = v["pred"] == PAR
    a = int((v.inf & v.callp).sum()); b = int((v.inf & ~v.callp).sum())
    c = int((~v.inf & v.callp).sum()); d = int((~v.inf & ~v.callp).sum())
    sens, fa = a/(a+b), c/(c+d)
    R["varroa"] = dict(a=a, b=b, c=c, d=d, sens=sens, sens_ci=wilson(a, a+b), fa=fa, fa_ci=wilson(c, c+d),
                       bal=(sens + 1 - fa)/2, or_=or_ci(a, b, c, d), fisher_p=fisher_exact([[a, b], [c, d]])[1],
                       pred_dist_inf=v[v.inf]["pred"].value_counts().to_dict(),
                       pred_dist_healthy=v[~v.inf]["pred"].value_counts().to_dict(),
                       label1_rate=float(v[v.v_label == "1"]["callp"].mean()), label3_rate=float(v[v.v_label == "3"]["callp"].mean()))
    R["varroa"]["bal_ci"] = boot_ci(lambda i, cp: (cp[i].mean() + 1 - cp[~i].mean())/2, v["inf"].to_numpy(), v["callp"].to_numpy())
    tabs = {}
    for vid, g in v.groupby("v_video"):
        tabs[vid] = (int((g.inf & g.callp).sum()), int((g.inf & ~g.callp).sum()), int((~g.inf & g.callp).sum()), int((~g.inf & ~g.callp).sum()))
    R["varroa"]["per_video"] = {k: dict(table=t_, sens=t_[0]/max(t_[0]+t_[1], 1), fa=t_[2]/max(t_[2]+t_[3], 1),
                                       or_=or_ci(*t_)[0] if min(t_[0]+t_[1], t_[2]+t_[3]) > 0 else None) for k, t_ in tabs.items()}
    R["varroa"]["mh_or"] = mh_or([t_ for t_ in tabs.values() if sum(t_) > 20])
    # web parasite images
    w = o[(o["true"] == PAR) & (o["source"] == "web")]
    R["web_parasite"] = dict(n=len(w), recall=float((w["pred"] == PAR).mean()), ci=wilson(int((w["pred"] == PAR).sum()), len(w)))
    results[name] = R

# McNemar: per-image correctness, random vs group (original labels)
def mcnemar(x, y):
    b = int((x & ~y).sum()); c = int((~x & y).sum())
    stat = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
    return dict(only_first=b, only_second=c, chi2=stat, p=float(chi2.sf(stat, 1)), p_exact=float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0)

if "effnet_random" in preds and "effnet_group" in preds:
    r, g = preds["effnet_random"].set_index("path"), preds["effnet_group"].set_index("path")
    g = g.loc[r.index]
    results["mcnemar_random_vs_group"] = mcnemar((r["pred"] == r["true"]).to_numpy(), (g["pred"] == g["true"]).to_numpy())
if "effnet_group" in preds and "swin_group" in preds:
    e, s = preds["effnet_group"].set_index("path"), preds["swin_group"].set_index("path")
    s = s.loc[e.index]
    results["mcnemar_effnet_vs_swin_group"] = mcnemar((e["pred"] == e["true"]).to_numpy(), (s["pred"] == s["true"]).to_numpy())
    results["mcnemar_effnet_vs_swin_group_fix"] = mcnemar((e["pred"] == e["true_fix"]).to_numpy(), (s["pred"] == s["true_fix"]).to_numpy())

json.dump(results, open(out_json, "w"), indent=1, default=float)

def f(x): return f"{100*x:.2f}"
for name, R in results.items():
    if name.startswith("mcnemar"):
        print(f"\n[{name}] {R}"); continue
    print(f"\n===== {name} (n={R['n']}) =====")
    print(f"  folder labels : acc {f(R['orig']['acc'])} | bal {f(R['orig']['bal'])} [{f(R['orig_bal_ci'][0])}, {f(R['orig_bal_ci'][1])}] | macroF1 {f(R['orig']['f1'])}")
    print(f"  corrected     : acc {f(R['fix']['acc'])} [{f(R['fix_acc_ci'][0])}, {f(R['fix_acc_ci'][1])}] | bal {f(R['fix']['bal'])} [{f(R['fix_bal_ci'][0])}, {f(R['fix_bal_ci'][1])}] | macroF1 {f(R['fix']['f1'])}")
    print("  recall folder :", {k[:10]: round(v, 3) for k, v in R["orig_recall"].items()})
    print("  recall fixed  :", {k[:10]: round(v, 3) for k, v in R["fix_recall"].items()}, R["fix_n"])
    print(f"  'parasite' predictions: {R['n_pred_parasite']} | precision vs folder labels {R['parasite_precision_orig']:.3f} | vs corrected {R['parasite_precision_fix']:.3f}")
    V = R["varroa"]
    print(f"  VarroaDataset frames: infested->parasite {V['a']}/{V['a']+V['b']} = {V['sens']:.3f} {tuple(round(x,3) for x in V['sens_ci'])} | "
          f"healthy->parasite {V['c']}/{V['c']+V['d']} = {V['fa']:.3f} {tuple(round(x,3) for x in V['fa_ci'])}")
    print(f"     binary bal acc {V['bal']:.3f} {tuple(round(x,3) for x in V['bal_ci'])} | OR {V['or_'][0]:.2f} [{V['or_'][1]:.2f}, {V['or_'][2]:.2f}] | Fisher p {V['fisher_p']:.2e} | MH-OR(by video) {V['mh_or']:.2f}")
    print(f"     label1 rate {V['label1_rate']:.3f} | label3 rate {V['label3_rate']:.3f}")
    for k, pv in V["per_video"].items():
        print(f"     {k}: table {pv['table']} sens {pv['sens']:.3f} fa {pv['fa']:.3f} OR {pv['or_']}")
    print("     preds on infested:", V["pred_dist_inf"]); print("     preds on healthy :", V["pred_dist_healthy"])
    W = R["web_parasite"]; print(f"  web parasite recall {W['recall']:.3f} (n={W['n']}) CI {tuple(round(x,3) for x in W['ci'])}")
