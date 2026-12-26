"""Tune one classifier by cross-validation on the TRAINING images only.
usage: tune.py svm|rf|knn      Near-duplicate photos always stay in the same fold."""
import sys, time
import numpy as np
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import SEED, load, near_dup_groups, save_json

which = sys.argv[1]
d = load()
m = ~d["is_test"]
X, y, g = d["X"][m], d["y"][m], near_dup_groups(d["dhash"][m])
folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(X, y, g))


def project(tr, va, k=400):
    sc = StandardScaler().fit(X[tr])
    p = PCA(k, svd_solver="randomized", random_state=SEED).fit(sc.transform(X[tr]))
    return p.transform(sc.transform(X[tr])), p.transform(sc.transform(X[va]))


def run(cfg, f):
    tr, va = folds[f]
    if which == "rf":
        A, B = X[tr], X[va]
        clf = RandomForestClassifier(200, n_jobs=5, random_state=SEED, **cfg)
    else:
        A, B = proj[f]
        k = cfg["pca"]
        A, B = A[:, :k], B[:, :k]
        if which == "svm":
            clf = SVC(C=cfg["C"], gamma=cfg["g"] / (k * A.var()), cache_size=150)
        else:
            clf = KNeighborsClassifier(cfg["k"], weights="distance", metric=cfg["metric"])
    p = clf.fit(A, y[tr]).predict(B)
    return accuracy_score(y[va], p), f1_score(y[va], p, average="macro")


GRID = {
    "svm": [dict(pca=k, C=C, g=gm) for k in (150, 300) for C in (10,) for gm in (0.5, 1, 2)]
           + [dict(pca=400, C=10, g=1)],
    "rf": [dict(max_features=mf, min_samples_leaf=1, class_weight=cw)
           for mf in ("sqrt", 0.1) for cw in (None, "balanced_subsample")],
    "knn": [dict(pca=k, k=n, metric=me) for k in (50, 100, 200) for n in (1, 3, 5)
            for me in ("euclidean", "cosine")],
}[which]

if __name__ == "__main__":
    t = time.time()
    proj = None if which == "rf" else [project(*f) for f in folds]
    jobs = [(c, f) for c in GRID for f in range(3)]
    res = Parallel({"svm": 4, "rf": 1, "knn": 2}[which], backend="threading")(
        delayed(run)(*j) for j in jobs)
    rows = []
    for i, c in enumerate(GRID):
        r = np.array(res[3 * i:3 * i + 3])
        rows.append({**c, "cv_acc": r[:, 0].mean(), "cv_f1": r[:, 1].mean(), "cv_f1_std": r[:, 1].std()})
    rows.sort(key=lambda r: -r["cv_f1"])
    save_json(f"tuning_{which}.json", rows)
    for r in rows[:8]:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    print(which, f"{time.time() - t:.0f}s")
