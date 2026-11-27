"""Recompute every data-derived number in the paper and compare it with the value printed there.

Run from the repository root:
    python analysis/check_numbers.py <VarroaDataset gt.csv> <BeeImage bee_data.csv>
Uses data/, results/ and analysis/reproduce_group_folds.py. Writes results/check_numbers.md and .json.
It does not reuse provenance.py or rescoring.py, so it is an independent check of their outputs.
"""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, binomtest, norm

gt_path, bee_path = sys.argv[1:3]
oof_r, oof_g, oof_s, oof_cb, oof_fm, oof_rn = (f"results/oof/oof_{n}.csv" for n in
    ["effnet_ce_random", "effnet_ce", "swin_t_ce", "effnet_cbfocal", "effnet_focal_minaug", "resnet50_ce"])
log_path, groups_csv = "results/final_experiments_log.txt", "data/groups.csv"
out_md, out_json = "results/check_numbers.md", "results/check_numbers.json"
PAR, HEA, ABD, DIS, DEF = ("external parasite", "healthy honey bee photo", "abdomen of abnormal bees",
                           "discolored body (honey bee)", "honey bee deformed wing")
CLASSES = [ABD, DIS, PAR, HEA, DEF]
checks, R = [], {}


def chk(cid, what, paper, value, source):
    """paper: the string printed in the paper; value: recomputed, already formatted the same way."""
    checks.append(dict(id=cid, what=what, paper=str(paper), recomputed=str(value), ok=str(paper) == str(value), source=source))


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def wilson(k, n, z=1.959963984540054):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


# ---------------------------------------------------------------- 1. processed dataset (data/file_list.csv)
F = pd.read_csv("data/file_list.csv")
F["stem"] = F.file.map(lambda f: Path(f).stem); F["size"] = F["bytes"]
O = F[~F.aug].copy()
seg_n = F.groupby("cls").size(); aug_n = F[F.aug].groupby("cls").size(); org_n = O.groupby("cls").size()
chk("T1-seg", "files after segmentation (total)", "8881", len(F), "data/file_list.csv")
chk("T1-aug", "aug_* copies (total)", "3057", int(F.aug.sum()), "data/file_list.csv")
chk("T1-orig", "originals (total)", "5824", len(O), "data/file_list.csv")
chk("abs-aug%", "aug share of cleaned images", "34.4", pct(F.aug.mean()), "data/file_list.csv")
small3 = [ABD, DIS, DEF]
chk("abs-89", "aug share in three smallest classes", "89", f"{100 * aug_n[small3].sum() / seg_n[small3].sum():.0f}", "data/file_list.csv")
for c, a, s_, o in [(ABD, 328, 368, 40), (DIS, 404, 453, 49), (PAR, 628, 4129, 3501), (HEA, 371, 2436, 2065), (DEF, 1326, 1495, 169)]:
    chk(f"T1-{c[:8]}", f"{c}: seg / aug / orig", f"{s_}/{a}/{o}", f"{seg_n[c]}/{aug_n[c]}/{org_n[c]}", "data/file_list.csv")

# ---------------------------------------------------------------- 2. VarroaDataset ground truth
gt = {}
lab_cnt, box_by_lab, box_wh = Counter(), defaultdict(Counter), []
for line in open(gt_path, errors="replace"):
    t = line.split()
    if len(t) < 2:
        continue
    parts = t[0].split("/")
    nb = (len(t) - 2) // 4
    gt[Path(t[0]).stem] = dict(split=parts[0], video=parts[2], label=t[1], boxes=nb)
    lab_cnt[t[1]] += 1; box_by_lab[t[1]][nb] += 1
    for k in range(nb):
        x1, y1, x2, y2 = map(float, t[2 + 4 * k: 6 + 4 * k]); box_wh.append((abs(x2 - x1), abs(y2 - y1)))
chk("vds-total", "VarroaDataset gt entries", "13509", sum(lab_cnt.values()), "gt.csv")
chk("vds-l1", "label 1 entries", "3083", lab_cnt["1"], "gt.csv")
chk("vds-l3", "label 3 entries", "864", lab_cnt["3"], "gt.csv")
chk("vds-inf", "labels 1+3 (published infected = 3,947, Zenodo page)", "3947", lab_cnt["1"] + lab_cnt["3"], "gt.csv; zenodo.org/records/4085044")
chk("vds-l0", "label 0 entries (published healthy = 9,562)", "9562", lab_cnt["0"], "gt.csv; Zenodo page")
chk("vds-l0-nobox", "label-0 entries with a box", "0", sum(v for k, v in box_by_lab["0"].items() if k > 0), "gt.csv")
chk("vds-l13-box", "label-1/3 entries without a box", "0", box_by_lab["1"][0] + box_by_lab["3"][0], "gt.csv")
chk("vds-boxrange", "boxes per infested entry (min-max)", "1-3",
    f"{min(k for l in '13' for k in box_by_lab[l] if box_by_lab[l][k])}-{max(k for l in '13' for k in box_by_lab[l] if box_by_lab[l][k])}", "gt.csv")
bw, bh = np.median(np.array(box_wh), 0)
R["box_median_wh"] = [float(bw), float(bh)]
chk("vds-boxsize", "median box size (w x h, px)", "32x31", f"{bw:.0f}x{bh:.0f}", "gt.csv")
chk("vds-other", "labels other than 0/1/3", "0", sum(v for k, v in lab_cnt.items() if k not in "013"), "gt.csv")

# ---------------------------------------------------------------- 3. BeeImage metadata
bee = pd.read_csv(bee_path)
bee["stem"] = bee["file"].map(lambda f: Path(f).stem)
bmap = bee.set_index("stem").to_dict("index")


def source(stem):
    return "VarroaDataset" if stem in gt else ("BeeImage" if stem in bmap else "web")


O["source"] = O.stem.map(source)
xt = pd.crosstab(O.cls, O.source)
chk("prov-vds", "VarroaDataset originals (all in parasite)", "3446 / 3446", f"{int(xt['VarroaDataset'].sum())} / {int(xt.loc[PAR, 'VarroaDataset'])}", "file names vs gt.csv")
chk("prov-bee", "BeeImage originals (all in healthy)", "1352 / 1352", f"{int(xt['BeeImage'].sum())} / {int(xt.loc[HEA, 'BeeImage'])}", "file names vs bee_data.csv")
chk("prov-web", "web originals per class (abd, dis, par, hea, def)", "40, 49, 55, 713, 169",
    ", ".join(str(int(xt.loc[c, "web"])) for c in CLASSES), "file names")
chk("abs-98.4", "share of parasite originals from VarroaDataset", "98.4", pct(xt.loc[PAR, "VarroaDataset"] / org_n[PAR]), "file names vs gt.csv")
V = O[O.source == "VarroaDataset"].copy()
V["label"] = V.stem.map(lambda s: gt[s]["label"]); V["video"] = V.stem.map(lambda s: gt[s]["video"]); V["split"] = V.stem.map(lambda s: gt[s]["split"])
V["inf"] = V.label.isin(["1", "3"])
chk("vds-ours-inf", "our VDS frames annotated infested (1 / 3 / total)", "855 / 256 / 1111",
    f"{(V.label == '1').sum()} / {(V.label == '3').sum()} / {int(V.inf.sum())}", "gt.csv labels of our frames")
chk("vds-ours-hea", "our VDS frames annotated healthy", "2335", int((V.label == "0").sum()), "gt.csv labels of our frames")
chk("abs-67.8", "share of our VDS frames annotated healthy", "67.8", pct((V.label == "0").mean()), "gt.csv")
chk("vds-32.2", "share annotated infested", "32.2", pct(V.inf.mean()), "gt.csv")
chk("two-thirds", "share of parasite originals labeled healthy by source (two-thirds)", "66.7", pct((V.label == "0").sum() / org_n[PAR]), "gt.csv")
chk("two-per-one", "mite-free per infested frame in parasite class (two to one)", "2.1", f"{(V.label == '0').sum() / V.inf.sum():.1f}", "gt.csv")
chk("prov-4798", "originals matching a public dataset", "4798", int((O.source != "web").sum()), "file names")
chk("vds-splits", "gt split of our frames", "train", "/".join(sorted(V.split.unique())), "gt.csv")
vids = V.groupby("video").size().sort_values(ascending=False)
chk("vds-videos", "frames per video", "2637, 804, 5", ", ".join(str(v) for v in vids.values), "gt.csv")
full = pd.DataFrame([dict(video=v["video"], inf=v["label"] in ("1", "3")) for v in gt.values()])
shares = []
for vid in vids.index[:2]:
    ours, whole = V[V.video == vid].inf.mean(), full[full.video == vid].inf.mean()
    nfull = int((full.video == vid).sum())
    shares.append(f"{pct(ours)} vs {pct(whole)} (n {len(V[V.video == vid])}/{nfull})")
    R[f"video_{vid}"] = dict(ours=float(ours), whole=float(whole), n_ours=int((V.video == vid).sum()), n_whole=nfull)
chk("vds-share", "infested share, our copy vs whole video", "37.1 vs 37.8; 16.3 vs 16.6",
    "; ".join(s.split(" (")[0] for s in shares), "gt.csv")
chk("vds-subset", "our frames / all frames of the two videos", "2637/3839, 804/2018",
    ", ".join(f"{R[f'video_{v}']['n_ours']}/{R[f'video_{v}']['n_whole']}" for v in vids.index[:2]), "gt.csv")
R["video_shares_detail"] = shares
B = O[O.source == "BeeImage"].copy()
B["health"] = B.stem.map(lambda s: bmap[s]["health"]); B["loc"] = B.stem.map(lambda s: bmap[s]["location"])
B["session"] = B.stem.str.split("_").str[0]
chk("bee-health", "BeeImage metadata health of matches", "healthy", "/".join(sorted(B.health.unique())), "bee_data.csv")
chk("bee-loc", "BeeImage location of matches", "Saratoga, CA, USA", "/".join(sorted(B["loc"].unique())), "bee_data.csv")
chk("bee-sess", "BeeImage sessions (count)", "6", B.session.nunique(), "file-name prefix")
R["bee_sessions"] = B.groupby("session").size().to_dict()

# ---------------------------------------------------------------- 4. JPEG size of debiased originals
med = O.groupby("source")["size"].median() / 1024
chk("size-med", "median JPEG size KB (VDS, BeeImage, web)", "17.8, 10.1, 11.9",
    f"{med['VarroaDataset']:.1f}, {med['BeeImage']:.1f}, {med['web']:.1f}", "data/file_list.csv")

# ---------------------------------------------------------------- 5. out-of-fold predictions
key = O.set_index(["cls", "stem"])


def load(p):
    o = pd.read_csv(p)
    o["cls"] = o.path.map(lambda s: Path(s).parent.name); o["stem"] = o.path.map(lambda s: Path(s).stem)
    assert (o.cls == o.true).all()
    o = o.join(key[["source"]], on=["cls", "stem"])
    assert o.source.notna().all() and len(o) == 5824
    o["label"] = [gt[s]["label"] if src == "VarroaDataset" else "" for s, src in zip(o.stem, o.source)]
    o["video"] = [gt[s]["video"] if src == "VarroaDataset" else "" for s, src in zip(o.stem, o.source)]
    o["fix"] = np.where((o.source == "VarroaDataset") & (o.label == "0"), HEA, o.true)
    return o


def bal(t, p):
    return float(np.mean([(p[t == c] == c).mean() for c in CLASSES if (t == c).any()]))


def boot_bal(t, p, B=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(t); v = []
    for _ in range(B):
        i = rng.integers(0, n, n); v.append(bal(t[i], p[i]))
    return np.percentile(v, [2.5, 97.5])


def woolf(a, b, c, d):
    if min(a, b, c, d) == 0:
        a, b, c, d = a + .5, b + .5, c + .5, d + .5
    orr = a * d / (b * c); se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return orr, orr * np.exp(-1.96 * se), orr * np.exp(1.96 * se)


M = {"effnet_random": load(oof_r), "effnet_group": load(oof_g), "swin_group": load(oof_s)}
rows = {"effnet_random": ("d", "d'"), "effnet_group": ("e", "e'")}
for name, o in M.items():
    t, p, f = o.true.to_numpy(), o.pred.to_numpy(), o.fix.to_numpy()
    acc, b_ = (p == t).mean(), bal(t, p); facc, fb = (p == f).mean(), bal(f, p)
    R[name] = dict(acc=acc, bal=b_, fix_acc=facc, fix_bal=fb)
    if name in rows:
        r0, r1 = rows[name]
        lo, hi = boot_bal(t, p); flo, fhi = boot_bal(f, p)
        R[name].update(bal_ci=[lo, hi], fix_bal_ci=[flo, fhi])
        paper = {"d": "98.7 | 82.5 [78.3, 86.4]", "e": "59.1 | 67.0 [63.5, 70.5]", "d'": "58.6 | 71.7 [67.9, 75.7]", "e'": "60.9 | 64.0 [60.3, 67.5]"}
        for rr, a_, b2, l_, h_ in [(r0, acc, b_, lo, hi), (r1, facc, fb, flo, fhi)]:
            pa, pb, pl, ph = re.match(r"([\d.]+) \| ([\d.]+) \[([\d.]+), ([\d.]+)\]", paper[rr]).groups()
            ok_pt = (pa, pb) == (pct(a_), pct(b2)); ok_ci = abs(float(pl) - 100 * l_) <= 0.3 and abs(float(ph) - 100 * h_) <= 0.3
            chk(f"tab3-{rr}", f"Table III row ({rr}) acc | bal [CI]; CI is Monte Carlo, tolerance 0.3 pp", paper[rr],
                paper[rr] if (ok_pt and ok_ci) else f"{pct(a_)} | {pct(b2)} [{pct(l_)}, {pct(h_)}]",
                f"OOF {name}{' vs source labels' if rr.endswith(chr(39)) else ''}; independent bootstrap gave [{pct(l_)}, {pct(h_)}]")
    vm = (o.source == "VarroaDataset").to_numpy(); inf = o.label.isin(["1", "3"]).to_numpy(); cp = p == PAR
    a, b, c, d = int((vm & inf & cp).sum()), int((vm & inf & ~cp).sum()), int((vm & ~inf & cp).sum()), int((vm & ~inf & ~cp).sum())
    orr, lo, hi = woolf(a, b, c, d); fp = fisher_exact([[a, b], [c, d]])[1]
    num = den = 0.0; per = {}
    for vid, g in o[vm].groupby("video"):
        gi, gc = g.label.isin(["1", "3"]).to_numpy(), (g.pred == PAR).to_numpy()
        aa, bb, cc, dd = (gi & gc).sum(), (gi & ~gc).sum(), (~gi & gc).sum(), (~gi & ~gc).sum(); n = len(g)
        num += aa * dd / n; den += bb * cc / n
        per[vid] = woolf(aa, bb, cc, dd)[0] if min(aa, bb, cc, dd) > 0 else None
    R[name]["camera"] = dict(a=a, b=b, c=c, d=d, OR=orr, lo=lo, hi=hi, fisher=fp, mh=num / den if den else None, per_video={k: v for k, v in per.items()})
    R[name]["n_pred_par"] = int(cp.sum())
    R[name]["prec_folder"] = float((t[cp] == PAR).mean()); R[name]["prec_fix"] = float((f[cp] == PAR).mean())
    web_par = (o.source == "web").to_numpy() & (t == PAR)
    R[name]["web_par"] = [int((p[web_par] == PAR).sum()), int(web_par.sum())]
    for src in ["BeeImage", "web"]:
        m = (o.source == src).to_numpy() & (t == HEA)
        R[name][f"hea_recall_{src}"] = float((p[m] == HEA).mean())
    R[name]["missed_inf"] = dict(Counter(p[vm & inf & ~cp]))
    R[name]["recall"] = {c: float((p[t == c] == c).mean()) for c in CLASSES}

e, w, s = R["effnet_random"], R["effnet_group"], R["swin_group"]
ec = e["camera"]
chk("cam-rand", "random CV: infested called parasite / mite-free called parasite", "1110/1111; 2334/2335",
    f"{ec['a']}/{ec['a'] + ec['b']}; {ec['c']}/{ec['c'] + ec['d']}", "OOF effnet random")
chk("cam-rand-p", "random CV Fisher p", "0.54", f"{ec['fisher']:.2f}", "OOF effnet random")
chk("prec-n", "random CV: number of parasite predictions", "3494", e["n_pred_par"], "OOF effnet random")
chk("prec-fix", "random CV: parasite precision vs source labels / folder labels", "33.0 / 99.8", f"{pct(e['prec_fix'])} / {pct(e['prec_folder'])}", "OOF effnet random")
chk("rec-par", "random CV parasite recall", "99.6", pct(e["recall"][PAR]), "OOF effnet random")
for nm, lab, paper in [("effnet_group", "EffNet group", "56.4 vs 22.8; OR 4.4 [3.8, 5.1]"), ("swin_group", "Swin group", "57.2 vs 27.9; OR 3.4 [3.0, 4.0]")]:
    cc = R[nm]["camera"]
    chk(f"cam-{nm}", f"{lab}: share called parasite (infested vs mite-free); OR [Woolf CI]", paper,
        f"{pct(cc['a'] / (cc['a'] + cc['b']))} vs {pct(cc['c'] / (cc['c'] + cc['d']))}; OR {cc['OR']:.1f} [{cc['lo']:.1f}, {cc['hi']:.1f}]", f"OOF {nm}")
chk("cam-eff-p", "EffNet group Fisher p < 1e-80", "True", str(w["camera"]["fisher"] < 1e-80), "OOF effnet group")
pv = lambda nm: ", ".join(f"{R[nm]['camera']['per_video'][v]:.1f}" for v in ["2017-09-20_19-24-55", "2017-08-30_15-42-59"])
chk("cam-pervideo", "per-video OR (EffNet: 09-20, 08-30 | Swin: 09-20, 08-30)", "6.4, 2.3 | 5.2, 1.1", f"{pv('effnet_group')} | {pv('swin_group')}", "OOF group CV")
mi = w["missed_inf"]
chk("missed", "EffNet group: missed infested predicted deformed wing / healthy", "309 / 156", f"{mi.get(DEF, 0)} / {mi.get(HEA, 0)}", "OOF effnet group")
hv = [w["hea_recall_BeeImage"], w["hea_recall_web"], s["hea_recall_BeeImage"], s["hea_recall_web"]]
chk("hea-src", "Healthy recall, BeeImage and web, EffNet and Swin group CV: all in 0.98-0.99", "True",
    str(all(0.975 <= v < 0.995 for v in hv)), "OOF group CV: " + ", ".join(f"{v:.3f}" for v in hv))
chk("web-par", "web parasite recall random / group", "42/55, 38/55", f"{e['web_par'][0]}/{e['web_par'][1]}, {w['web_par'][0]}/{w['web_par'][1]}", "OOF")

# McNemar EffNet vs Swin (group CV), overall and by source
eg, sg = M["effnet_group"], M["swin_group"].set_index("path").loc[M["effnet_group"].path].reset_index()
ce, cs = (eg.pred == eg.true).to_numpy(), (sg.pred == sg.true).to_numpy()
b_, c_ = int((ce & ~cs).sum()), int((~ce & cs).sum())
chk("mcn", "McNemar EffNet-only vs Swin-only correct; exact p", "476 vs 595; 3e-04", f"{b_} vs {c_}; {binomtest(min(b_, c_), b_ + c_, .5).pvalue:.0e}", "OOF group CV")
bysrc = []
for src in ["VarroaDataset", "BeeImage", "web"]:
    m = (eg.source == src).to_numpy()
    bysrc.append(f"{int((ce & ~cs & m).sum())} vs {int((~ce & cs & m).sum())}")
chk("mcn-src", "discordant by source (VDS; BeeImage; web)", "443 vs 570; 20 vs 6; 13 vs 19", "; ".join(bysrc), "OOF group CV")

# ---------------------------------------------------------------- 6. training log (Table IV, folds)
log = open(log_path, encoding="utf-8", errors="replace").read()
tab = log[log.rfind("FINAL TABLE"):]
nc = np.array([org_n[c] for c in CLASSES])
paper4 = {"effnet_ce_random": "98.7 82.5 .475 .776 .996 .995 .882", "effnet_ce": "59.1 67.0 .275 .857 .342 .989 .888",
          "effnet_cbfocal": "56.6 67.3 .425 .796 .310 .974 .858", "effnet_focal_minaug": "45.7 55.8 .250 .714 .127 .995 .704",
          "resnet50_ce": "60.3 66.6 .400 .796 .366 .991 .775", "swin_t_ce": "61.2 69.6 .400 .837 .378 .984 .882"}
for line in tab.splitlines():
    cells = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(cells) >= 12 and cells[0] in paper4:
        rec = np.array([float(x) for x in cells[7:12]])
        pooled_acc = (rec * nc).sum() / nc.sum()
        val = f"{100 * pooled_acc:.1f} {100 * rec.mean():.1f} " + " ".join(f"{x:.3f}".lstrip("0") for x in rec)
        chk(f"tab4-{cells[0]}", f"Table IV {cells[0]}: pooled acc, bal, recalls", paper4[cells[0]], val, "experiment log, final table")
fold_lines = re.findall(r"fold (\d): train \[([\d, ]+)\] \| test \[([\d, ]+)\]", log)
folds = {}
for k, tr, te in fold_lines:
    folds[int(k)] = ([int(x) for x in tr.split(",")], [int(x) for x in te.split(",")])
chk("fold0", "fold 0: test parasite / train parasite", "3446 / 55", f"{folds[0][1][2]} / {folds[0][0][2]}", "experiment log")
sizes = sorted(sum(folds[k][1]) for k in folds)
chk("fold-sizes", "group-CV fold test sizes (min-max)", "114-3662", f"{sizes[0]}-{sizes[-1]}", "experiment log")
for rc, k in [("cbf-aa", 17), ("ce-aa", 11)]:
    lo, hi = wilson(k, 40)
    R[rc] = [lo, hi]
chk("aa-wilson", "Abn. Abdomen recall CE 11/40 [CI]; CB-Focal 17/40 [CI]", "0.275 [0.16, 0.43]; 0.425 [0.29, 0.58]",
    f"{11 / 40:.3f} [{R['ce-aa'][0]:.2f}, {R['ce-aa'][1]:.2f}]; {17 / 40:.3f} [{R['cbf-aa'][0]:.2f}, {R['cbf-aa'][1]:.2f}]", "Wilson on log recalls (.275 x 40 = 11, .425 x 40 = 17)")

# ---------------------------------------------------------------- 6b. Table IV exact, from all six OOF files
M.update({"effnet_cbfocal": load(oof_cb), "effnet_focal_minaug": load(oof_fm), "resnet50_ce": load(oof_rn)})
for cfg, nm in [("effnet_ce_random", "effnet_random"), ("effnet_ce", "effnet_group"), ("effnet_cbfocal", "effnet_cbfocal"),
                ("effnet_focal_minaug", "effnet_focal_minaug"), ("resnet50_ce", "resnet50_ce"), ("swin_t_ce", "swin_group")]:
    o = M[nm]; t, p = o.true.to_numpy(), o.pred.to_numpy()
    rec = np.array([(p[t == c] == c).mean() for c in CLASSES])
    val = f"{100 * (p == t).mean():.1f} {100 * rec.mean():.1f} " + " ".join(f"{x:.3f}".lstrip("0") for x in rec)
    chk(f"tab4oof-{cfg}", f"Table IV {cfg} from OOF file (exact)", paper4[cfg], val, f"OOF {nm}")

# ---------------------------------------------------------------- 6c. logged folds reproduced from the user's groups.csv
import subprocess, tempfile
tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False).name
out = subprocess.run([sys.executable, "-I", "analysis/reproduce_group_folds.py", groups_csv, log_path, tmp], capture_output=True, text=True).stdout
blk = out.split("scikit-learn < 1.8:")[1]
# image-level check: per-fold accuracy recomputed from the OOF files must equal the per-fold values in the log
from sklearn.metrics import accuracy_score, balanced_accuracy_score
FO = pd.read_csv(tmp).set_index("path"); nfold = nbad = 0
for name, body in zip(re.split(r"\n=+\n\[(\w+)\] model=", log)[1::2], re.split(r"\n=+\n\[(\w+)\] model=", log)[2::2]):
    if not Path(f"results/oof/oof_{name}.csv").exists():
        continue
    o = pd.read_csv(f"results/oof/oof_{name}.csv"); o["fold"] = FO.loc[o.path, "fold"].to_numpy()
    for k, a_, b_ in re.findall(r"fold (\d): acc ([\d.]+) \| bal_acc ([\d.]+)", body):
        m = o[o.fold == int(k)]; nfold += 1
        nbad += not (abs(accuracy_score(m.true, m.pred) - float(a_)) < 5e-5 and abs(balanced_accuracy_score(m.true, m.pred) - float(b_)) < 5e-5)
chk("folds-perfold", "logged per-fold acc and bal acc reproduced from OOF files + reproduced folds (mismatches)", "0", f"{nbad}", f"{nfold} per-fold results in the log")
chk("folds-repro", "logged group folds reproduced fold by fold from groups.csv (scikit-learn < 1.8 shuffle)", "True",
    str("matches log fold by fold: True" in blk), "analysis/reproduce_group_folds.py")
chk("folds-vds", "VarroaDataset frames per reproduced test fold", "3446, 0, 0, 0, 0",
    ", ".join(re.findall(r"VarroaDataset frames: (\d+)", blk)), "analysis/reproduce_group_folds.py")

# ---------------------------------------------------------------- 7. augmented-copy matching
A = pd.read_csv("data/aug_matches.csv")
ok = A.best_inliers >= 30
same = ok & (A.match_cls == A.cls)
msrc = A.loc[ok, "match_file"].map(lambda f: source(Path(f).stem))
chk("aug-match", "copies matched (>=30 inliers) / same class / other class", "1027 / 1021 / 6", f"{int(ok.sum())} / {int(same.sum())} / {int((ok & ~same).sum())}", "aug_matches.csv")
msrc_same = A.loc[same, "match_file"].map(lambda f: source(Path(f).stem))
chk("aug-src", "same-class matches whose original is a web image", "1021/1021", f"{(msrc_same == 'web').sum()}/{len(msrc_same)}", "aug_matches.csv + provenance")
dist = A[same].groupby("cls").match_file.nunique()
chk("aug-orig", "originals with a matched copy: abd, dis, def, par", "28/40, 29/49, 141/169, 54/55",
    f"{dist[ABD]}/{org_n[ABD]}, {dist[DIS]}/{org_n[DIS]}, {dist[DEF]}/{org_n[DEF]}, {dist[PAR]}/{int(xt.loc[PAR, 'web'])}", "aug_matches.csv")

# ---------------------------------------------------------------- 8. probes (from probe outputs)
P1 = json.load(open("results/probes.json")); P2 = {k.split("|")[0]: v for k, v in P1.items() if k.endswith("|dataset")}
names = [("T1 file size", "T1"), ("T2 global colour", "T2"), ("T3 border", "T3"), ("T4 centre", "T4")]
chk("probe-maj", "debiased majority share", "60.1", pct(P1["majority"]), "results/probes.json")
paper_r = {"T1": "89.9 (40.3)", "T2": "92.9 (50.0)", "T3": "90.1 (39.0)", "T4": "93.0 (51.9)"}
paper_h = {"T1": "38.8 (21.2)", "T2": "24.2 (22.2)", "T3": "22.2 (14.3)", "T4": "24.0 (23.0)"}
grp = []
for full_, sh in names:
    r_ = P1[f"{full_}|random"]; g_ = P1[f"{full_}|group"]; h_ = P2[full_]
    chk(f"probe-{sh}-rand", f"{sh} debiased random acc (bal)", paper_r[sh], f"{pct(r_['acc'])} ({pct(r_['bal'])})", "results/probes.json")
    chk(f"probe-{sh}-held", f"{sh} dataset held out acc (bal)", paper_h[sh], f"{pct(h_['acc'])} ({pct(h_['bal'])})", "results/probes.json")
    grp.append(g_["acc"])
chk("probe-grp", "grouped (video/session/cluster) acc range", "81.6-87.2", f"{pct(min(grp))}-{pct(max(grp))}", "results/probes.json")
chk("probe-held-bal", "dataset held out bal acc range", "14.3-23.0", f"{pct(min(P2[n]['bal'] for n, _ in names))}-{pct(max(P2[n]['bal'] for n, _ in names))}", "results/probes.json")

# ---------------------------------------------------------------- write
json.dump(R, open(out_json, "w"), indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))
bad = [c for c in checks if not c["ok"]]
with open(out_md, "w", encoding="utf-8") as f:
    f.write("| ID | Quantity | Paper | Recomputed | Match | Source |\n|---|---|---|---|---|---|\n")
    for c in checks:
        mark = "yes" if c["ok"] else "**NO**"
        f.write(f"| {c['id']} | {c['what']} | {c['paper']} | {c['recomputed']} | {mark} | {c['source']} |\n")
print(f"{len(checks)} checks, {len(bad)} mismatches")
for c in checks:
    if not c["ok"]:
        print(f"  {c['id']:<14} paper [{c['paper']}]  recomputed [{c['recomputed']}]")
print("box median w,h:", R["box_median_wh"], "| sessions:", R["bee_sessions"])
print("video shares:", R["video_shares_detail"])
