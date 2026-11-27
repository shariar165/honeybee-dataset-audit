"""Figures 1 and 3 of the paper. args: seg_dir data/provenance.csv results/rescoring.json out_dir
(Fig. 1 needs the processed images; Fig. 3 needs only rescoring.json.)"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

seg, prov_csv, resc_json, outdir = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C_INF, C_HEA = "#2a78d6", "#eb6834"      # validated categorical slots 1-2

# ---------- Fig: examples ----------
P = pd.read_csv(prov_csv, dtype={"v_label": str})
v = P[(~P["aug"]) & (P["source"] == "VarroaDataset") & (P["v_video"] == "2017-09-20_19-24-55")]
rng = np.random.default_rng(7)
rows = [("Mite annotated\nin source", v[v["v_label"] == "1"]), ("No mite\nin source", v[v["v_label"] == "0"])]
fig, axes = plt.subplots(2, 5, figsize=(3.45, 1.62))
for r, (lab, g) in enumerate(rows):
    pick = g.iloc[rng.choice(len(g), 5, replace=False)]
    for c, (_, row) in enumerate(pick.iterrows()):
        ax = axes[r, c]
        ax.imshow(Image.open(seg / row["cls"] / row["file"]).convert("RGB").crop((40, 0, 344, 384)))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(C_INF if r == 0 else C_HEA); s.set_linewidth(1.4)
    axes[r, 0].set_ylabel(lab, fontsize=6.5, color=TEXT, labelpad=3)
plt.subplots_adjust(left=0.13, right=0.995, top=0.995, bottom=0.005, wspace=0.05, hspace=0.06)
fig.savefig(outdir / "fig_examples.pdf"); fig.savefig(outdir / "fig_examples.png", dpi=300)
plt.close(fig)

# ---------- Fig: called-parasite rates ----------
R = json.load(open(resc_json))
cfg = [("effnet_random", "EfficientNetV2-S\nrandom CV"), ("effnet_group", "EfficientNetV2-S\ngroup CV"), ("swin_group", "Swin-T\ngroup CV")]
fig, ax = plt.subplots(figsize=(3.45, 1.75))
x = np.arange(len(cfg)); w = 0.32
for k, (key, color, label) in enumerate([("sens", C_INF, "Mite annotated (n = 1,111)"), ("fa", C_HEA, "No mite (n = 2,335)")]):
    vals = [R[c]["varroa"][key] for c, _ in cfg]
    ci = np.array([R[c]["varroa"][key + "_ci"] for c, _ in cfg])
    xs = x + (k - 0.5) * (w + 0.03)
    ax.bar(xs, vals, width=w, color=color, label=label, zorder=2)
    ax.errorbar(xs, vals, yerr=[np.array(vals) - ci[:, 0], ci[:, 1] - np.array(vals)], fmt="none", ecolor=TEXT, elinewidth=0.6, capsize=1.5, zorder=3)
    for xi, vi in zip(xs, vals):
        ax.text(xi, vi + 0.035, f"{vi:.2f}", ha="center", va="bottom", fontsize=6.5, color=TEXT)
ax.set_xticks(x); ax.set_xticklabels([l for _, l in cfg], fontsize=6.8, color=TEXT)
ax.set_ylim(0, 1.18); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(["0", ".25", ".50", ".75", "1"], color=MUTED, fontsize=6.8)
ax.set_ylabel("Share predicted\n“External Parasite”", fontsize=6.8, color=TEXT)
ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0); ax.set_axisbelow(True)
for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(MUTED); ax.tick_params(length=0)
ax.legend(frameon=False, fontsize=6.6, loc="upper right", ncol=1, handlelength=1.0, borderaxespad=0.1)
plt.subplots_adjust(left=0.17, right=0.995, top=0.98, bottom=0.2)
fig.savefig(outdir / "fig_camera.pdf"); fig.savefig(outdir / "fig_camera.png", dpi=300)
plt.close(fig)
print("ok")
