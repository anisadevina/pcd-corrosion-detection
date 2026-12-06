import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

from src.config import (
    GLCM_ANGLE_DEG,
    GLCM_DISTANCE,
    GLCM_NORMED,
    GLCM_SYMMETRIC,
    GRAY_LEVELS,
    PATCH_SIZE,
    RESIZE_WIDTH,
    UNIFORMITY_THRESH,
)
from src.preprocessing import resize_keep_aspect


def quantize_grayscale(gray, levels=GRAY_LEVELS):
    # Kuantisasi intensitas 0..255 ke 0..(levels-1)
    scaled = (gray.astype(np.float32) * levels) / 256.0
    return np.clip(np.floor(scaled), 0, levels - 1).astype(np.uint8)


def compute_patch_uniformity(patch_q):
    # Hitung GLCM simetris dan ternormalisasi pada arah 0 derajat jarak d=7
    glcm = graycomatrix(
        patch_q,
        distances=[GLCM_DISTANCE],
        angles=[np.deg2rad(GLCM_ANGLE_DEG)],
        levels=GRAY_LEVELS,
        symmetric=GLCM_SYMMETRIC,
        normed=GLCM_NORMED,
    )
    # ASM (Angular Second Moment) = sum(p(i,j)^2) = Uniformity
    return float(graycoprops(glcm, "ASM")[0, 0])


def compute_roughness_map(img_rgb, patch_size=PATCH_SIZE):
    if patch_size <= GLCM_DISTANCE:
        raise ValueError(f"patch_size ({patch_size}) harus lebih besar dari jarak GLCM ({GLCM_DISTANCE}).")

    # Perkecil citra ke lebar 256 px sesuai paper sebelum ekstraksi tekstur
    orig_h, orig_w = img_rgb.shape[:2]
    resized = resize_keep_aspect(img_rgb, RESIZE_WIDTH)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    quantized = quantize_grayscale(gray, GRAY_LEVELS)

    res_h, res_w = quantized.shape
    candidate_256 = np.zeros((res_h, res_w), dtype=bool)

    for y0 in range(0, res_h, patch_size):
        y1 = min(y0 + patch_size, res_h)
        for x0 in range(0, res_w, patch_size):
            x1 = min(x0 + patch_size, res_w)
            patch = quantized[y0:y1, x0:x1]
            # minimal perlu (distance + 1) kolom untuk pasangan horizontal d=7
            if patch.shape[1] <= GLCM_DISTANCE:
                continue
            # Patch dengan Uniformity < 0.15 dikategorikan kasar (kandidat korosi)
            if compute_patch_uniformity(patch) < UNIFORMITY_THRESH:
                candidate_256[y0:y1, x0:x1] = True

    # kembalikan masker kandidat ke ukuran citra asli pakai nearest-neighbor supaya tetap biner
    return cv2.resize(candidate_256.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) > 0
