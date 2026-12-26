"""Pick demo leaves for the web app from the TEST split only (3 per class)."""
import json, zipfile
import numpy as np
from common import DATA, ROOT
out = ROOT / "app/static/samples"
te = [p.replace("/content/data/", "") for p in
      json.loads((ROOT / "data/train_test_split.json").read_text())["test_paths"]]
z, rng, man = zipfile.ZipFile(DATA / "tomato_potato.zip"), np.random.default_rng(7), {}
for c in sorted({p.split("/")[0] for p in te}):
    pick = rng.choice(sorted(p for p in te if p.startswith(c + "/")), 3, replace=False)
    man[c] = []
    for i, p in enumerate(pick):
        b = z.read(p)                       # original bytes, no re-compression
        (out / f"{c}_{i}.jpg").write_bytes(b)
        man[c].append({"file": f"{c}_{i}.jpg", "source": str(p)})
(out / "manifest.json").write_text(json.dumps(man, indent=1))
