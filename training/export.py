"""Fit the deployed SVM on the training split, test it, and write the web app's model + results."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import OUT, ROOT, SEED, load, near_dup_groups, save_json
from evaluate import metrics

cfg = json.loads((OUT / "tuning_svm.json").read_text())[0]
d = load()
X, y, te = d["X"], d["y"], d["is_test"]
g = near_dup_groups(d["dhash"])
prep = make_pipeline(StandardScaler(), PCA(cfg["pca"], svd_solver="randomized", random_state=SEED))
A = prep.fit_transform(X[~te]).astype(np.float32)
B = prep.transform(X[te]).astype(np.float32)
svc = SVC(C=cfg["C"], gamma=float(cfg["g"] / A.var(0).sum()), cache_size=150)
model = CalibratedClassifierCV(svc, method="sigmoid", cv=3, ensemble=False, n_jobs=2).fit(A, y[~te])
P = model.predict_proba(B)
pred, conf = model.classes_[P.argmax(1)], P.max(1)
m = metrics(y[te], pred)
clean = ~np.isin(g[te], g[~te])
is_healthy = np.char.endswith(model.classes_.astype(str), "healthy")      # yes/no answer: healthy or diseased
sick_true, sick_pred = ~np.char.endswith(y[te], "healthy"), P[:, is_healthy].sum(1) < 0.5
yes_no = dict(accuracy=float((sick_true == sick_pred).mean()), correct=int((sick_true == sick_pred).sum()),
              diseased=int(sick_true.sum()), diseased_missed=int((sick_true & ~sick_pred).sum()),
              healthy=int((~sick_true).sum()), healthy_called_diseased=int((~sick_true & sick_pred).sum()))


def nearest(Q, R, skip_self):
    rr, out = (R ** 2).sum(1), []
    for s in range(0, len(Q), 1000):
        q = Q[s:s + 1000]
        D = (q ** 2).sum(1)[:, None] + rr - 2 * q @ R.T
        if skip_self:
            D[np.arange(len(q)), np.arange(s, s + len(q))] = np.inf
        out.append(np.sqrt(np.maximum(D.min(1), 0)))
    return np.concatenate(out)


limit = float(np.percentile(nearest(A, A, True), 99.5))
flagged = float((nearest(B, A, False) > limit).mean())
(ROOT / "app/model").mkdir(exist_ok=True)
joblib.dump(dict(prep=prep, model=model, classes=model.classes_, ref=A, dist_limit=limit, config=cfg),
            ROOT / "app/model/leaf_model.joblib", compress=3)

rows = sum((json.loads((OUT / f"test_{w}.json").read_text()) for w in ("svm", "rf", "knn")
            if (OUT / f"test_{w}.json").exists()), [])
cm = confusion_matrix(y[te], pred, labels=model.classes_)
correct = int((pred == y[te]).sum())
save_json("deployed.json", dict(**m, n_test=int(te.sum()), correct=correct, config=cfg, yes_no=yes_no,
          no_near_duplicates=dict(n_test=int(clean.sum()), **metrics(y[te][clean], pred[clean])),
          mean_confidence=float(conf.mean()), unfamiliar_rate_on_test=flagged))
(ROOT / "app/static/results.json").write_text(json.dumps(dict(
    rows=rows, yes_no=yes_no, deployed=dict(**m, n_test=int(te.sum()), correct=correct),
    baseline=dict(accuracy=0.9678, f1=0.9630),   # version 1: SVM + SMOTE, same test split
    field=(lambda f: dict(n=f["n"], correct=round(f["n"] * f["accuracy"]), not_sure=round(f["n"] * f["says_not_sure"])))(
        json.loads((OUT / "field_test.json").read_text())["deployed"]),
    confusion=dict(classes=model.classes_.tolist(), counts=cm.tolist()),
    how=f"A support vector machine (SVM) weighs all {X.shape[1]:,} measurements against "
        f"{int((~te).sum()):,} labelled leaves and picks the closest match.")))
pd.DataFrame(classification_report(y[te], pred, output_dict=True)).T.to_csv(OUT / "per_class_report.csv")
pd.DataFrame(rows).to_csv(OUT / "all_test_results.csv", index=False)

names = [c.replace("___", " ").replace("__", " ").replace("_", " ").replace("Tomato Tomato", "Tomato")
         .replace(" Two spotted spider mite", "") for c in model.classes_]
fig, ax = plt.subplots(figsize=(10.5, 9))
ax.imshow(np.sqrt(cm / cm.sum(1, keepdims=True)), cmap="Greens")
for i in range(13):
    for j in range(13):
        if cm[i, j]:
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9, color="white" if i == j else "black")
ax.set_xticks(range(13), names, rotation=45, ha="right")
ax.set_yticks(range(13), names)
ax.set(xlabel="Model's answer", ylabel="True condition",
       title=f"SVM on {te.sum():,} test leaves: {m['accuracy']:.2%} accuracy, {m['f1']:.4f} macro F1")
ax.spines[:].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "confusion_matrix.png", dpi=170)
print(json.dumps({**m, "correct": correct, "clean_f1": metrics(y[te][clean], pred[clean])["f1"],
                  "clean_acc": metrics(y[te][clean], pred[clean])["accuracy"], "n_clean": int(clean.sum()),
                  "conf": float(conf.mean()), "flagged": flagged, **{"yn_" + k: v for k, v in yes_no.items()}}, indent=1))
