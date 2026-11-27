"""List every image of the processed dataset with its size, MD5 and 64-bit difference hash (dHash, as in
pipeline/debias_pipeline.py). args: seg_dir out_csv"""
import hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

seg, out = Path(sys.argv[1]), sys.argv[2]
rows = []
for cdir in sorted(p for p in seg.iterdir() if p.is_dir()):
    for f in sorted(p for p in cdir.iterdir() if p.is_file()):
        g = np.asarray(Image.open(f).convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
        rows.append(dict(path=f"{cdir.name}/{f.name}", cls=cdir.name, file=f.name, aug=f.name.lower().startswith("aug"),
                         bytes=f.stat().st_size, md5=hashlib.md5(f.read_bytes()).hexdigest(),
                         dhash64=np.packbits((g[:, 1:] > g[:, :-1]).flatten()).tobytes().hex()))
pd.DataFrame(rows).to_csv(out, index=False)
print(len(rows), "files")
