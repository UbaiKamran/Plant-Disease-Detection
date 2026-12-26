"""Hand-crafted colour + texture features (no deep learning).

Colour : RGB/HSV mean, std, skewness, 16-bin histograms, and a joint HSV histogram.
Texture: GLCM (contrast, dissimilarity, homogeneity, energy, correlation) on 6 channels
         at 4 distances, and uniform LBP histograms on 4 channels at 3 radii.
Histograms are square-rooted (Hellinger mapping), which suits an RBF SVM.
"""
import cv2
import numpy as np

SIZE = 256
LEVELS = 32
GLCM_DIST = (1, 2, 4, 8)
LBP_RADII = (1, 2, 3)
LBP_CH = ("Gray", "H", "S", "B")
GLCM_CH = ("Gray", "R", "G", "B", "H", "S")
PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")


def _uniform_lut():
    lut, k = np.full(256, 58, np.uint8), 0
    for c in range(256):
        bits = [(c >> i) & 1 for i in range(8)]
        if sum(bits[i] != bits[(i + 1) % 8] for i in range(8)) <= 2:
            lut[c] = k
            k += 1
    return lut                      # 58 uniform patterns + 1 "other" bin = 59


_LUT = _uniform_lut()
_I, _J = np.meshgrid(np.arange(LEVELS), np.arange(LEVELS), indexing="ij")
_D = (_I - _J).astype(np.float64)


def lbp_hist(ch, r):
    c = ch[r:-r, r:-r]
    h, w = ch.shape
    code = np.zeros(c.shape, np.uint8)
    offs = [(0, r), (-r, r), (-r, 0), (-r, -r), (0, -r), (r, -r), (r, 0), (r, r)]
    for bit, (dy, dx) in enumerate(offs):
        nb = ch[r + dy:h - r + dy, r + dx:w - r + dx]
        code |= (nb >= c).astype(np.uint8) << bit
    hist = np.bincount(_LUT[code].ravel(), minlength=59)
    return np.sqrt(hist / hist.sum())


def glcm(q, d, angle):
    """Symmetric normalised co-occurrence matrix; angle index 0..3 = 0/45/90/135 deg."""
    dy, dx = ((0, d), (-d, d), (-d, 0), (-d, -d))[angle]
    h, w = q.shape
    a = q[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    b = q[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
    m = np.bincount((a * LEVELS + b).ravel(),
                    minlength=LEVELS * LEVELS).reshape(LEVELS, LEVELS).astype(np.float64)
    m += m.T
    return m / m.sum()


def glcm_props(p):
    mu = (_I * p).sum()
    var = ((_I - mu) ** 2 * p).sum()
    corr = ((_I - mu) * (_J - mu) * p).sum() / var if var > 1e-12 else 1.0
    return ((_D ** 2 * p).sum(), (np.abs(_D) * p).sum(), (p / (1 + _D ** 2)).sum(),
            np.sqrt((p ** 2).sum()), corr)


def feature_names():
    n = []
    for c in "RGBHSV":
        n += [f"color_{c}_{s}" for s in ("mean", "std", "skew")]
        n += [f"color_{c}_hist_{b}" for b in range(16)]
    n += [f"color_HSVjoint_{i}" for i in range(16 * 4 * 4)]
    n += [f"glcm_{c}_d{d}_{p}" for c in GLCM_CH for d in GLCM_DIST for p in PROPS]
    n += [f"lbp_{c}_r{r}_{b}" for c in LBP_CH for r in LBP_RADII for b in range(59)]
    return n


def extract(img_bgr):
    """BGR uint8 image -> 1-D float32 feature vector."""
    if img_bgr.shape[:2] != (SIZE, SIZE):
        shrink = img_bgr.shape[0] > SIZE
        img_bgr = cv2.resize(img_bgr, (SIZE, SIZE),
                             interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
    B, G, R = cv2.split(img_bgr)
    H, S, V = cv2.split(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV))
    ch = dict(R=R, G=G, B=B, H=H, S=S, V=V, Gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
    f = []
    for c in "RGBHSV":
        top = 180 if c == "H" else 256
        full = np.bincount(ch[c].ravel(), minlength=256)[:top] / ch[c].size
        x = np.arange(top)
        mu = (x * full).sum()
        sd = np.sqrt(((x - mu) ** 2 * full).sum())
        f += [mu, sd, (((x - mu) ** 3 * full).sum() / sd ** 3) if sd > 1e-6 else 0.0]
        f.extend(np.sqrt(np.bincount(x * 16 // top, weights=full, minlength=16)))
    joint = (H.astype(np.int32) * 16 // 180) * 16 + (S >> 6).astype(np.int32) * 4 + (V >> 6)
    f.extend(np.sqrt(np.bincount(joint.ravel(), minlength=256) / joint.size))
    for c in GLCM_CH:
        q = ch[c].astype(np.intp)           # intp avoids a cast inside every bincount
        q = q * LEVELS // 180 if c == "H" else q >> 3
        for d in GLCM_DIST:
            f.extend(np.mean([glcm_props(glcm(q, d, a)) for a in range(4)], axis=0))
    for c in LBP_CH:
        for r in LBP_RADII:
            f.extend(lbp_hist(ch[c], r))
    return np.asarray(f, np.float32)
