"""Dr. Leaf: tomato and potato leaf diagnosis.   Run:  python app/server.py"""
import json
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "training"))
from features import extract  # noqa: E402  (same code that built the training table)

MAX_BYTES = 15 * 1024 * 1024
bundle = joblib.load(HERE / "model/leaf_model.joblib")
app = FastAPI(title="Dr. Leaf")


@app.middleware("http")
async def always_fresh(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache"      # browsers re-check files after an edit
    return response


def diagnose(img):
    side = min(img.shape[:2])                       # centre square, as shown on the page
    y0, x0 = (img.shape[0] - side) // 2, (img.shape[1] - side) // 2
    img = img[y0:y0 + side, x0:x0 + side]
    x = extract(img).reshape(1, -1)
    z = bundle["prep"].transform(x)
    p = bundle["model"].predict_proba(z)[0]
    order = np.argsort(-p)[:3]
    healthy = float(p[np.char.endswith(bundle["classes"].astype(str), "healthy")].sum())
    # distance to the closest reference leaf: large means "unlike anything in training"
    dist = float(np.sqrt(((bundle["ref"] - z.astype(np.float32)) ** 2).sum(1).min()))
    hue = cv2.cvtColor(cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    strong = hue[..., 1] > 40
    bins = np.bincount((hue[..., 0][strong] // 10).ravel(), minlength=18)[:18]
    return {
        "top": [{"label": str(bundle["classes"][i]), "p": float(p[i])} for i in order],
        "diseased": healthy < 0.5, "sure": max(healthy, 1 - healthy),
        "unfamiliar": dist > bundle["dist_limit"],
        "distance": dist, "limit": float(bundle["dist_limit"]),
        "hues": (bins / max(1, bins.sum())).round(4).tolist(),
    }


@app.post("/api/diagnose")
def api_diagnose(photo: UploadFile = File(...)):
    data = photo.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "That photo is larger than 15 MB. Choose a smaller one.")
    try:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    except cv2.error:
        img = None
    if img is None:
        raise HTTPException(415, "That file could not be read as a photo. Use a JPG or PNG.")
    if min(img.shape[:2]) < 64:
        raise HTTPException(422, "That photo is too small. Use one at least 64 pixels wide.")
    return diagnose(img)


@app.get("/")
def home():
    return FileResponse(HERE / "static/index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

if __name__ == "__main__":
    import threading
    import webbrowser
    import uvicorn
    if "--open" in sys.argv:
        threading.Timer(1.5, webbrowser.open, ["http://127.0.0.1:8000"]).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)
