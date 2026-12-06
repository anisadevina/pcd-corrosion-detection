import numpy as np

from src.config import PATCH_SIZE
from src.glcm_analysis import compute_roughness_map
from src.hsv_analysis import (
    apply_color_analysis_on_candidates,
    compute_standalone_hsv_map,
)
from src.preprocessing import apply_clahe_lab


def detect_corrosion(
    img_rgb,
    hsv_lut,
    use_clahe=False,
    compute_standalone_hsv=False,
    patch_size=PATCH_SIZE,
):
    # terapkan CLAHE terlebih dahulu jika skenario Full CLAHE dipilih
    processed_rgb = apply_clahe_lab(img_rgb) if use_clahe else img_rgb

    # Tahap 1: saring kandidat area kasar pakai GLCM Uniformity
    roughness_map = compute_roughness_map(processed_rgb, patch_size=patch_size)

    # Tahap 2: cek warna HSV khusus pada area kandidat dari Tahap 1
    combined_map = apply_color_analysis_on_candidates(processed_rgb, roughness_map, hsv_lut)

    if compute_standalone_hsv:
        hsv_standalone_map = compute_standalone_hsv_map(processed_rgb, hsv_lut)
    else:
        hsv_standalone_map = np.zeros_like(combined_map)

    return {
        "processed_rgb": processed_rgb,
        "roughness_map": roughness_map,
        "hsv_standalone_map": hsv_standalone_map,
        "combined_map": combined_map,
    }
