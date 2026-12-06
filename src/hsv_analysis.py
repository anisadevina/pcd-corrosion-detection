import json

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from src.config import (
    GAUSSIAN_SIGMA,
    H_BINS,
    PROB_THRESHOLD_RATIO,
    S_BINS,
    S_MIN_FOR_VMAX,
    V_MAX,
    V_MIN,
)
from src.preprocessing import apply_clahe_lab, load_image_rgb


def rgb_to_hsv_256(img_rgb):
    # OpenCV menghasilkan H dalam [0, 179]; skalakan ke [0, 255] agar sejajar dengan S dan V
    hsv_cv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h_256 = np.clip(np.floor(hsv_cv[:, :, 0].astype(np.float32) * (256.0 / 180.0)), 0, 255).astype(np.uint8)
    hsv_256 = hsv_cv.copy()
    hsv_256[:, :, 0] = h_256
    return hsv_256


def compute_valid_hsv_mask(hsv_256):
    # kecualikan piksel terlalu gelap atau terlalu terang sesuai paper
    s = hsv_256[:, :, 1]
    v = hsv_256[:, :, 2]
    too_dark = v < V_MIN
    too_bright = (v > V_MAX) & (s > S_MIN_FOR_VMAX)
    return ~(too_dark | too_bright)


def build_hsv_reference_model_from_folder(ref_dir, use_clahe=False):
    if not ref_dir.exists():
        raise FileNotFoundError(f"Folder referensi tidak ditemukan: {ref_dir}")

    img_paths = sorted([p for p in ref_dir.iterdir() if p.is_file()])
    if not img_paths:
        raise RuntimeError(f"Tidak ada gambar referensi di {ref_dir}")

    hist = np.zeros((H_BINS, S_BINS), dtype=np.float64)
    total_pixels = 0
    ref_records = []

    for img_path in img_paths:
        img_rgb = load_image_rgb(img_path)
        if use_clahe:
            img_rgb = apply_clahe_lab(img_rgb)

        hsv_256 = rgb_to_hsv_256(img_rgb)
        valid_v = compute_valid_hsv_mask(hsv_256)
        h_vals = hsv_256[:, :, 0][valid_v]
        s_vals = hsv_256[:, :, 1][valid_v]

        np.add.at(hist, (h_vals, s_vals), 1.0)
        count = int(np.count_nonzero(valid_v))
        total_pixels += count
        ref_records.append({
            "stem": img_path.stem,
            "filename": img_path.name,
            "used_corrosion_pixels": count,
        })

    hist_norm = hist / float(total_pixels)
    # gunakan mode 'wrap' di sumbu Hue agar warna merah 0 dan 255 tetap menyambung melingkar
    hist_smooth = gaussian_filter(hist_norm, sigma=GAUSSIAN_SIGMA, mode=("wrap", "constant"), cval=0.0)
    # Normalisasi ulang setelah smoothing agar jumlah probabilitas tetap 1.0
    smooth_sum = float(np.sum(hist_smooth))
    if smooth_sum > 0:
        hist_smooth = hist_smooth / smooth_sum

    # Ambil bin dengan probabilitas minimal 5% dari nilai puncak histogram halus
    max_prob = float(np.max(hist_smooth))
    prob_threshold = PROB_THRESHOLD_RATIO * max_prob
    lut = hist_smooth >= prob_threshold

    print(
        f"Model HSV {'CLAHE' if use_clahe else 'Original'} selesai: "
        f"{total_pixels} piksel dari {len(img_paths)} gambar, bin aktif={int(np.count_nonzero(lut))}/{lut.size}"
    )

    return {
        "hist_norm": hist_norm,
        "hist_smooth": hist_smooth,
        "lut": lut,
        "max_prob": max_prob,
        "prob_threshold": prob_threshold,
        "total_pixels": total_pixels,
        "use_clahe": use_clahe,
        "reference_images": ref_records,
    }


def save_hsv_model(model, out_dir, tag):
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"hsv_model_{tag}.npz"
    meta_path = out_dir / f"hsv_model_{tag}_meta.json"

    np.savez_compressed(
        npz_path,
        hist_norm=model["hist_norm"],
        hist_smooth=model["hist_smooth"],
        lut=model["lut"],
    )
    meta = {
        "tag": tag,
        "use_clahe": model["use_clahe"],
        "total_pixels": model["total_pixels"],
        "max_prob": model["max_prob"],
        "prob_threshold": model["prob_threshold"],
        "reference_images": model["reference_images"],
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return npz_path


def load_hsv_model(out_dir, tag):
    npz_path = out_dir / f"hsv_model_{tag}.npz"
    meta_path = out_dir / f"hsv_model_{tag}_meta.json"
    data = np.load(npz_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return data["lut"], meta


def compute_standalone_hsv_map(img_rgb, hsv_lut):
    # dipakai hanya untuk menampilkan panel ke-3 pada visualisasi Figure 11
    hsv_256 = rgb_to_hsv_256(img_rgb)
    valid_v = compute_valid_hsv_mask(hsv_256)
    return valid_v & hsv_lut[hsv_256[:, :, 0], hsv_256[:, :, 1]]


def apply_color_analysis_on_candidates(img_rgb, candidate_mask, hsv_lut):
    # Cek warna HSV hanya pada piksel kandidat yang lolos dari tahap GLCM
    out_mask = np.zeros(candidate_mask.shape, dtype=bool)
    if not np.any(candidate_mask):
        return out_mask

    hsv_256 = rgb_to_hsv_256(img_rgb)
    valid_v = compute_valid_hsv_mask(hsv_256)
    active = candidate_mask & valid_v
    if not np.any(active):
        return out_mask

    h_cand = hsv_256[:, :, 0][active]
    s_cand = hsv_256[:, :, 1][active]
    out_mask[active] = hsv_lut[h_cand, s_cand]
    return out_mask
