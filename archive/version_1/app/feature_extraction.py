# -*- coding: utf-8 -*-
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

def remove_background(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower_bound = np.array([10, 20, 20])
    upper_bound = np.array([85, 255, 255])
    mask = cv2.inRange(hsv, lower_bound, upper_bound)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    masked_img = cv2.bitwise_and(img_bgr, img_bgr, mask=mask)
    return mask, masked_img

def extract_features_from_image(img_path, target_size=(128, 128), use_mask=False):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return None
    img_bgr = cv2.resize(img_bgr, target_size)
    processed_bgr = remove_background(img_bgr)[1] if use_mask else img_bgr.copy()

    img_rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2HSV)
    img_gray = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2GRAY)

    features = {}
    channels = {
        'R': img_rgb[:, :, 0], 'G': img_rgb[:, :, 1], 'B': img_rgb[:, :, 2],
        'H': img_hsv[:, :, 0], 'S': img_hsv[:, :, 1], 'V': img_hsv[:, :, 2]
    }
    for name, channel in channels.items():
        features[f"color_{name}_mean"] = float(np.mean(channel))
        features[f"color_{name}_std"] = float(np.std(channel))
        hist, _ = np.histogram(channel, bins=8, range=(0, 256))
        hist_normalized = hist / float(channel.size)
        for b in range(8):
            features[f"color_{name}_hist_bin_{b}"] = float(hist_normalized[b])

    gray_32 = (img_gray // 8).astype(np.uint8)
    distances, angles = [1, 3], [0, np.pi/4, np.pi/2, 3*np.pi/4]
    glcm = graycomatrix(gray_32, distances=distances, angles=angles, levels=32, symmetric=True, normed=True)
    for prop in ['contrast', 'energy', 'homogeneity', 'correlation']:
        prop_vals = graycoprops(glcm, prop)
        for d_idx, dist in enumerate(distances):
            features[f"glcm_{prop}_dist_{dist}"] = float(np.mean(prop_vals[d_idx, :]))

    lbp = local_binary_pattern(img_gray, P=8, R=1, method='uniform')
    lbp_hist, _ = np.histogram(lbp, bins=10, range=(0, 10))
    lbp_hist_normalized = lbp_hist / float(lbp_hist.size)
    for b in range(10):
        features[f"lbp_hist_bin_{b}"] = float(lbp_hist_normalized[b])

    return features
