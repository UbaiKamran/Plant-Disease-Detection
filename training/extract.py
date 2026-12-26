"""Read every image straight from tomato_potato.zip and cache the feature table."""
import json, sys, time, zipfile
from multiprocessing import Pool
import cv2
import numpy as np
from common import DATA
from features import extract, feature_names

Z = None


def init():
    global Z
    cv2.setNumThreads(1)
    Z = zipfile.ZipFile(DATA / "tomato_potato.zip")


def work(name):
    img = cv2.imdecode(np.frombuffer(Z.read(name), np.uint8), cv2.IMREAD_COLOR)
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (17, 16), interpolation=cv2.INTER_AREA)
    return extract(img), np.packbits(g[:, 1:] > g[:, :-1])     # features, 256-bit dHash


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    sp = json.loads((DATA / "train_test_split.json").read_text())
    strip = lambda p: p.replace("/content/data/", "")
    tr, te = [list(map(strip, sp[k])) for k in ("train_paths", "test_paths")]
    paths = (tr + te)[:limit]
    t = time.time()
    with Pool(6, init) as pool:
        out = pool.map(work, paths, chunksize=32)
    X = np.stack([o[0] for o in out])
    assert X.shape[1] == len(feature_names()) and np.isfinite(X).all()
    print(X.shape, f"{time.time() - t:.1f}s", flush=True)
    if limit is None:
        np.savez(DATA / "features.npz", X=X, dhash=np.stack([o[1] for o in out]),
                 y=np.array([p.split("/")[0] for p in paths]), path=np.array(paths),
                 is_test=np.arange(len(paths)) >= len(tr), names=np.array(feature_names()))
