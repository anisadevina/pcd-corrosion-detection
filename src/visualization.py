import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_red_overlay(img_rgb, mask, alpha=0.45):
    # Overlay merah transparan supaya tekstur asli di bawah prediksi tetap terlihat
    out = img_rgb.astype(np.float32).copy()
    m = mask.astype(bool)
    red = np.array([255.0, 0.0, 0.0], dtype=np.float32)
    out[m] = (1.0 - alpha) * out[m] + alpha * red
    return np.clip(out, 0, 255).astype(np.uint8)


def _simpan_panel(panels, out_path, figsize, suptitle=None):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(panels), figsize=figsize)
    for ax, (panel_img, title) in zip(axes, panels):
        ax.imshow(panel_img)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    if suptitle:
        fig.suptitle(suptitle, fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_single_sample_diagnostic(
    img_rgb, roughness_map, hsv_map, combined_map, gt_mask, out_path, title_prefix=""
):
    panels = [
        (img_rgb, "1. Original Image"),
        (make_red_overlay(img_rgb, roughness_map), "2. GLCM Roughness (U < 0.15)"),
        (make_red_overlay(img_rgb, hsv_map), "3. HSV Color Analysis"),
        (make_red_overlay(img_rgb, combined_map), "4. Combined (Roughness -> Color)"),
        (make_red_overlay(img_rgb, gt_mask), "5. Ground Truth Annotation"),
    ]
    return _simpan_panel(panels, out_path, figsize=(22, 4.8), suptitle=title_prefix or None)


def save_figure11(img_rgb, roughness_map, hsv_map, combined_map, out_path, suptitle=None):
    panels = [
        (img_rgb, "1. Original Image"),
        (make_red_overlay(img_rgb, roughness_map), "2. After Roughness (GLCM)"),
        (make_red_overlay(img_rgb, hsv_map), "3. After Color (HSV)"),
        (make_red_overlay(img_rgb, combined_map), "4. Roughness + Color (Combined)"),
    ]
    return _simpan_panel(panels, out_path, figsize=(18, 4.5), suptitle=suptitle)


def save_figure6(img_rgb, gt_mask, pred_mask, out_path, suptitle=None):
    panels = [
        (img_rgb, "1. Original Image"),
        (make_red_overlay(img_rgb, gt_mask), "2. Ground Truth"),
        (make_red_overlay(img_rgb, pred_mask), "3. Algorithm Detection"),
    ]
    return _simpan_panel(panels, out_path, figsize=(14, 4.5), suptitle=suptitle)


def save_clahe_comparison(
    orig_rgb, gt_mask, pred_orig, clahe_rgb, pred_clahe, out_path, suptitle=None
):
    panels = [
        (orig_rgb, "1. Original Image"),
        (make_red_overlay(orig_rgb, gt_mask), "2. Ground Truth"),
        (make_red_overlay(orig_rgb, pred_orig), "3. Detection (Original)"),
        (clahe_rgb, "4. CLAHE Image (LAB-L)"),
        (make_red_overlay(clahe_rgb, pred_clahe), "5. Detection (Full CLAHE)"),
    ]
    return _simpan_panel(panels, out_path, figsize=(22, 4.8), suptitle=suptitle)
