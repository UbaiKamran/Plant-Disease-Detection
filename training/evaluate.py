"""Train on the 80% split with the CV-chosen settings and score once on the 20% test split.
usage: evaluate.py svm|rf|knn"""
import json, sys, time
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import OUT, SEED, load, near_dup_groups, save_json, subset


def build(which, cfg, n_feat, smote=False, gamma=None):
    sm = [("smote", SMOTE(random_state=SEED))] if smote else []
    if which == "rf":
        return Pipeline(sm + [("model", RandomForestClassifier(
            500, n_jobs=4, random_state=SEED, max_features=cfg["max_features"],
            min_samples_leaf=cfg["min_samples_leaf"], class_weight=cfg["class_weight"]))])
    k = min(cfg["pca"], n_feat)
    clf = (SVC(C=cfg["C"], gamma=gamma or "scale", cache_size=400) if which == "svm" else
           KNeighborsClassifier(cfg["k"], weights="distance", metric=cfg["metric"]))
    return Pipeline([("scaler", StandardScaler()),
                     ("pca", PCA(k, svd_solver="randomized", random_state=SEED))] + sm + [("model", clf)])


def fit(which, cfg, X, y, smote=False):
    gamma = None
    if which == "svm":       # gamma is stored as a multiple of sklearn's "scale" rule
        k = min(cfg["pca"], X.shape[1])
        sc = StandardScaler().fit_transform(X)
        ev = PCA(k, svd_solver="randomized", random_state=SEED).fit(sc).explained_variance_
        gamma = float(cfg["g"] / ev.sum())
    return build(which, cfg, X.shape[1], smote, gamma).fit(X, y)


def metrics(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(y, p), precision=pr, recall=rc, f1=f1)


if __name__ == "__main__":
    which, t = sys.argv[1], time.time()
    cfg = json.loads((OUT / f"tuning_{which}.json").read_text())[0]
    d = load()
    X, y, te, names = d["X"], d["y"], d["is_test"], d["names"]
    g = near_dup_groups(d["dhash"])
    clean = ~np.isin(g[te], g[~te])            # test photos with no near-copy in training
    rows = []

    def record(exp, model, mask_tr, mask_te, cols):
        p = model.predict(X[mask_te][:, cols])
        r = dict(model=which, experiment=exp, n_test=int(mask_te.sum()), **metrics(y[mask_te], p))
        for c in ("Potato___healthy", "Tomato__Tomato_mosaic_virus"):
            if (y[mask_te] == c).any():
                r["recall_" + c] = recall_score(y[mask_te], p, labels=[c], average="macro")
        rows.append(r)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()},
              f"{time.time() - t:.0f}s", flush=True)
        return p

    for kind in ("combined", "color", "texture"):
        cols = subset(names, kind)
        mdl = fit(which, cfg, X[~te][:, cols], y[~te])
        p = record(kind, mdl, ~te, te, cols)
        if kind == "combined":
            rows.append(dict(model=which, experiment="combined_no_near_duplicates",
                             n_test=int(clean.sum()), **metrics(y[te][clean], p[clean])))
            print(rows[-1], flush=True)
    allc = subset(names, "combined")
    record("combined_smote", fit(which, cfg, X[~te], y[~te], smote=True), ~te, te, allc)
    tom = np.char.startswith(y, "Tomato")
    record("tomato_only", fit(which, cfg, X[~te & tom], y[~te & tom]), ~te & tom, te & tom, allc)
    save_json(f"test_{which}.json", rows)
