"""Score the deployed app pipeline on PlantDoc field photos, then try training with field photos.
usage: field_test.py <path to PlantDoc git clone>"""
import subprocess, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import ROOT, SEED, load, save_json
from evaluate import metrics
sys.path.insert(0, str(ROOT / "app"))
import server

MAP = {"Potato leaf early blight": "Potato___Early_blight", "Potato leaf late blight": "Potato___Late_blight",
       "Tomato Early blight leaf": "Tomato_Early_blight", "Tomato Septoria leaf spot": "Tomato_Septoria_leaf_spot",
       "Tomato leaf": "Tomato_healthy", "Tomato leaf bacterial spot": "Tomato_Bacterial_spot",
       "Tomato leaf late blight": "Tomato_Late_blight", "Tomato leaf mosaic virus": "Tomato__Tomato_mosaic_virus",
       "Tomato leaf yellow virus": "Tomato__Tomato_YellowLeaf__Curl_Virus", "Tomato mold leaf": "Tomato_Leaf_Mold",
       "Tomato two spotted spider mites leaf": "Tomato_Spider_mites_Two_spotted_spider_mite"}
git = lambda *a: subprocess.run(["git", "-C", sys.argv[1], *a], capture_output=True, check=True).stdout.decode()
sha = git("rev-parse", "HEAD").strip()
paths = [p for p in git("ls-tree", "-r", "-z", "--name-only", "HEAD").split("\0")
         if p.count("/") == 2 and p.split("/")[1] in MAP]


def work(p):
    url = f"https://raw.githubusercontent.com/pratikkayal/PlantDoc-Dataset/{sha}/{urllib.parse.quote(p)}"
    try:
        raw = urllib.request.urlopen(url, timeout=30).read()
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        s = min(img.shape[:2]); y, x = (img.shape[0] - s) // 2, (img.shape[1] - s) // 2
        return server.diagnose(img) if p.startswith("test/") else None, server.extract(img[y:y + s, x:x + s])
    except Exception as e:
        return repr(e)[:120]


with ThreadPoolExecutor(8) as ex:
    out = list(ex.map(work, paths))
bad = [(p, o) for p, o in zip(paths, out) if isinstance(o, str)]
print(len(paths), "photos,", len(bad), "unreadable", bad[:2])
ok = [(p, o) for p, o in zip(paths, out) if not isinstance(o, str)]
F = np.stack([o[1] for _, o in ok]); y = np.array([MAP[p.split("/")[1]] for p, _ in ok])
te = np.array([p.startswith("test/") for p, _ in ok])
D = [o[0] for (p, o) in ok if p.startswith("test/")]
pred = np.array([d["top"][0]["label"] for d in D]); conf = np.array([d["top"][0]["p"] for d in D])
unf = np.array([d["unfamiliar"] for d in D])
top3 = np.mean([t in [k["label"] for k in d["top"]] for t, d in zip(y[te], D)])
res = {"deployed": dict(n=int(te.sum()), **metrics(y[te], pred), top3=float(top3), says_not_sure=float(unf.mean()),
       answered=int((~unf).sum()), accuracy_when_answered=float((pred == y[te])[~unf].mean()) if (~unf).any() else None,
       mean_confidence=float(conf.mean()), confidently_wrong=int(((conf > .8) & (pred != y[te]) & ~unf).sum()))}
print("deployed", res["deployed"], flush=True)

d = load(); tr = ~d["is_test"]; X, Y = d["X"], d["y"]
for name, A, ya, rep in (("field_only", F[~te], y[~te], 1), ("lab_plus_field", np.vstack([X[tr], F[~te]]), np.r_[Y[tr], y[~te]], 5)):
    prep = make_pipeline(StandardScaler(), PCA(300, svd_solver="randomized", random_state=SEED))
    Z = prep.fit_transform(A)
    w = np.ones(len(A)); w[-int((~te).sum()):] = rep
    m = SVC(C=10, gamma=float(1 / Z.var(0).sum()), cache_size=150).fit(Z, ya, sample_weight=w)
    res[name] = dict(field=metrics(y[te], m.predict(prep.transform(F[te]))))
    if name == "lab_plus_field":
        res[name]["plantvillage_test"] = metrics(Y[~tr], m.predict(prep.transform(X[~tr])))
    print(name, res[name], flush=True)
save_json("field_test.json", res)
