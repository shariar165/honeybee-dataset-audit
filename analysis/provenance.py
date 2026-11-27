"""Build a per-image provenance table for the segmented dataset.
args: seg_dir gt_csv bee_data_csv out_csv
"""
import re, sys
from pathlib import Path
from collections import Counter
import pandas as pd

seg, gt_path, bee_path, out = map(Path, sys.argv[1:5])

# VarroaDataset ground truth: "<split>/videos/<video>/<file>.png <label> [boxes...]"
gt = {}
for line in open(gt_path, errors="replace"):
    t = line.split()
    if len(t) < 2:
        continue
    rel = t[0]
    parts = rel.split("/")
    gt[Path(rel).stem] = dict(v_split=parts[0], v_video=parts[2], v_label=t[1], v_boxes=(len(t) - 2) // 4)

bee = pd.read_csv(bee_path)
bee["stem"] = bee["file"].map(lambda f: Path(f).stem)
bee["b_session"] = bee["file"].str.split("_").str[0]
bee["b_loc"] = bee["location"].astype(str).str.replace("Georgia", "GA").str.replace(r"\s+", " ", regex=True).str.strip()
bmap = bee.set_index("stem")[["health", "b_loc", "date", "b_session"]].rename(columns={"health": "b_health", "date": "b_date"}).to_dict("index")

rows = []
for cdir in sorted(d for d in seg.iterdir() if d.is_dir()):
    for p in sorted(cdir.iterdir()):
        if not p.is_file():
            continue
        r = dict(cls=cdir.name, file=p.name, stem=p.stem, aug=p.name.lower().startswith("aug"))
        if p.stem in gt:
            r.update(source="VarroaDataset", **gt[p.stem])
        elif p.stem in bmap:
            r.update(source="BeeImage", **bmap[p.stem])
        else:
            r.update(source="web")
        r["seq_pattern"] = bool(re.match(r"^\d{2,4}_\d+$", p.stem))
        r["date_pattern"] = bool(re.match(r"^\d{4}-\d{2}-\d{2}", p.stem))
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(out, index=False)

o = df[~df["aug"]]
print("all files:", len(df), "| originals:", len(o), "| aug:", int(df["aug"].sum()))
print("\n[1] originals: class x source")
print(pd.crosstab(o["cls"], o["source"], margins=True))
print("\n[1b] pattern vs match (sanity): date-pattern files not in gt:", int((o["date_pattern"] & (o["source"] != "VarroaDataset")).sum()),
      "| seq-pattern files not in BeeImage:", int((o["seq_pattern"] & (o["source"] != "BeeImage")).sum()),
      "| BeeImage matches without seq pattern:", int((~o["seq_pattern"] & (o["source"] == "BeeImage")).sum()))
v = o[o["source"] == "VarroaDataset"]
print("\n[2] VarroaDataset originals: class x source label")
print(pd.crosstab(v["cls"], v["v_label"], margins=True))
print("\n[2b] VarroaDataset originals: video x source split x label")
print(pd.crosstab([v["v_video"], v["v_split"]], v["v_label"], margins=True))
b = o[o["source"] == "BeeImage"]
print("\n[3] BeeImage originals: class x BeeImage health")
print(pd.crosstab(b["cls"], b["b_health"], margins=True))
print("\n[3b] BeeImage originals: class x location")
print(pd.crosstab(b["cls"], b["b_loc"], margins=True))
print("\n[3c] BeeImage sessions used:", sorted(b["b_session"].unique()), "| n sessions:", b["b_session"].nunique())
print(b.groupby(["b_session", "b_loc", "b_health"]).size().to_string())
w = o[o["source"] == "web"]
print("\n[4] web originals per class:", w["cls"].value_counts().to_dict())
print("    examples:", {c: list(w[w.cls == c]["file"].head(3)) for c in sorted(w.cls.unique())})
