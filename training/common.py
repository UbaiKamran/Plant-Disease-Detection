import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
DATA = ROOT / "data"
SEED = 42


def load():
    d = np.load(DATA / "features.npz")
    return {k: d[k] for k in d.files}


def near_dup_groups(h, max_bits=10):
    """Group near-identical photos: 256-bit difference hashes within max_bits (union-find)."""
    H = np.unpackbits(h, axis=1).astype(np.float32) * 2 - 1
    parent = np.arange(len(H))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for s in range(0, len(H), 1000):
        a, b = np.nonzero(H[s:s + 1000] @ H.T >= 256 - 2 * max_bits)
        for i, j in zip(a + s, b):
            if i < j:
                parent[find(j)] = find(i)
    return np.array([find(i) for i in range(len(H))])


def subset(names, kind):
    """Column mask for 'color', 'texture' or 'combined'."""
    color = np.char.startswith(names, "color_")
    return {"color": color, "texture": ~color, "combined": np.ones(len(names), bool)}[kind]


def save_json(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=2))
