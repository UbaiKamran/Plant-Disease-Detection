"""Fill test_photos/ with 10 random photos per condition, from the TEST split only."""
import zipfile
import numpy as np
from common import DATA, ROOT, load, near_dup_groups

NAMES = {
    "Potato___Early_blight": "Potato - Early blight", "Potato___Late_blight": "Potato - Late blight",
    "Potato___healthy": "Potato - Healthy", "Tomato_Bacterial_spot": "Tomato - Bacterial spot",
    "Tomato_Early_blight": "Tomato - Early blight", "Tomato_Late_blight": "Tomato - Late blight",
    "Tomato_Leaf_Mold": "Tomato - Leaf mould", "Tomato_Septoria_leaf_spot": "Tomato - Septoria leaf spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Tomato - Spider mites",
    "Tomato__Target_Spot": "Tomato - Target spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Tomato - Yellow leaf curl virus",
    "Tomato__Tomato_mosaic_virus": "Tomato - Mosaic virus", "Tomato_healthy": "Tomato - Healthy"}

d = load()
te, groups = d["is_test"], near_dup_groups(d["dhash"])
unseen = te & ~np.isin(groups, groups[~te])          # also skip near-copies of training photos
rng, z = np.random.default_rng(2026), zipfile.ZipFile(DATA / "tomato_potato.zip")
for label, name in NAMES.items():
    folder = ROOT / "test_photos" / name
    folder.mkdir(parents=True, exist_ok=True)
    picks = rng.choice(d["path"][unseen & (d["y"] == label)], 10, replace=False)
    for i, p in enumerate(picks, 1):
        (folder / f"{name.replace(' - ', ' ').lower().replace(' ', '_')}_{i:02}.jpg").write_bytes(z.read(str(p)))
print("done")
