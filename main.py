import argparse
import json

import cv2
import numpy as np
import pandas as pd

from src.config import (
    HSV_MODELS_DIR,
    METRICS_DIR,
    PATCH_SIZE,
    PREDICTIONS_CLAHE_DIR,
    PREDICTIONS_ORIGINAL_DIR,
    TRAIN_DIR,
    VISUALIZATIONS_DIR,
)
from src.corrosion_detection import detect_corrosion
from src.evaluation import (
    build_comparison_table,
    compute_binary_metrics,
    summarize_metrics,
)
from src.hsv_analysis import (
    build_hsv_reference_model_from_folder,
    load_hsv_model,
    save_hsv_model,
)
from src.preprocessing import list_dataset_pairs, load_binary_mask, load_image_rgb
from src.visualization import (
    save_clahe_comparison,
    save_figure11,
    save_figure6,
    save_single_sample_diagnostic,
)


def bangun_model_referensi():
    # Bangun dua LUT warna korosi terpisah: Original dan Full CLAHE dari 8 gambar Train
    print(f"Membangun model referensi HSV dari {TRAIN_DIR}...")
    model_orig = build_hsv_reference_model_from_folder(TRAIN_DIR, use_clahe=False)
    p_orig = save_hsv_model(model_orig, HSV_MODELS_DIR, "original")

    model_clahe = build_hsv_reference_model_from_folder(TRAIN_DIR, use_clahe=True)
    p_clahe = save_hsv_model(model_clahe, HSV_MODELS_DIR, "clahe")

    ref_list_path = HSV_MODELS_DIR / "reference_stems.json"
    with open(ref_list_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "source": "dataset/Train",
                "reference_files": [r["filename"] for r in model_orig["reference_images"]],
            },
            f,
            indent=2,
        )
    print(f"Model tersimpan di: {p_orig.name}, {p_clahe.name}, dan {ref_list_path.name}")


def uji_satu_sampel(stem=None, patch_size=PATCH_SIZE):
    test_pairs, _ = list_dataset_pairs("Test", exclude_mismatched=True)
    if not test_pairs:
        raise RuntimeError("Tidak ada pasangan data valid di dataset/Test.")

    if stem is None:
        pair = test_pairs[0]
    else:
        cocok = [p for p in test_pairs if p["stem"] == stem]
        if not cocok:
            raise ValueError(f"Sampel '{stem}' tidak ditemukan di data Test.")
        pair = cocok[0]

    lut_orig, _ = load_hsv_model(HSV_MODELS_DIR, "original")
    lut_clahe, _ = load_hsv_model(HSV_MODELS_DIR, "clahe")

    img = load_image_rgb(pair["image_path"])
    gt = load_binary_mask(pair["mask_path"])

    res_orig = detect_corrosion(
        img, lut_orig, use_clahe=False, compute_standalone_hsv=True, patch_size=patch_size
    )
    res_clahe = detect_corrosion(
        img, lut_clahe, use_clahe=True, compute_standalone_hsv=True, patch_size=patch_size
    )

    m_orig = compute_binary_metrics(res_orig["combined_map"], gt)
    m_clahe = compute_binary_metrics(res_clahe["combined_map"], gt)

    ss_dir = VISUALIZATIONS_DIR / "single_sample"
    save_single_sample_diagnostic(
        res_orig["processed_rgb"],
        res_orig["roughness_map"],
        res_orig["hsv_standalone_map"],
        res_orig["combined_map"],
        gt,
        ss_dir / f"test_{pair['stem']}_original_diagnostic.png",
        title_prefix=(
            f"Test Sample {pair['stem']} (Original) | "
            f"P={m_orig['Precision']:.3f}, R={m_orig['Recall']:.3f}, IoU={m_orig['IoU']:.3f}"
        ),
    )
    save_single_sample_diagnostic(
        res_clahe["processed_rgb"],
        res_clahe["roughness_map"],
        res_clahe["hsv_standalone_map"],
        res_clahe["combined_map"],
        gt,
        ss_dir / f"test_{pair['stem']}_clahe_diagnostic.png",
        title_prefix=(
            f"Test Sample {pair['stem']} (Full CLAHE) | "
            f"P={m_clahe['Precision']:.3f}, R={m_clahe['Recall']:.3f}, IoU={m_clahe['IoU']:.3f}"
        ),
    )
    save_figure11(
        res_orig["processed_rgb"],
        res_orig["roughness_map"],
        res_orig["hsv_standalone_map"],
        res_orig["combined_map"],
        ss_dir / f"test_{pair['stem']}_fig11_original.png",
        suptitle=f"Test Sample {pair['stem']} — Figure 11 (Original)",
    )
    save_figure6(
        res_orig["processed_rgb"],
        gt,
        res_orig["combined_map"],
        ss_dir / f"test_{pair['stem']}_fig6_original.png",
        suptitle=f"Test Sample {pair['stem']} — Figure 6 (Original)",
    )
    save_clahe_comparison(
        res_orig["processed_rgb"],
        gt,
        res_orig["combined_map"],
        res_clahe["processed_rgb"],
        res_clahe["combined_map"],
        ss_dir / f"test_{pair['stem']}_clahe_comparison.png",
        suptitle=f"Test Sample {pair['stem']} — Original vs Full CLAHE",
    )

    print(f"\nHasil uji sampel Test '{pair['stem']}':")
    print(
        f"  Original   -> Precision={m_orig['Precision']:.4f}, Recall={m_orig['Recall']:.4f}, "
        f"IoU={m_orig['IoU']:.4f} (TP={m_orig['TP']}, FP={m_orig['FP']}, FN={m_orig['FN']})"
    )
    print(
        f"  Full CLAHE -> Precision={m_clahe['Precision']:.4f}, Recall={m_clahe['Recall']:.4f}, "
        f"IoU={m_clahe['IoU']:.4f} (TP={m_clahe['TP']}, FP={m_clahe['FP']}, FN={m_clahe['FN']})"
    )
    print(f"Visualisasi disimpan di: {ss_dir}")


def evaluasi_test(patch_size=PATCH_SIZE):
    test_pairs, excluded = list_dataset_pairs("Test", exclude_mismatched=True)
    print(f"Mengevaluasi {len(test_pairs)} gambar Test (dilewati: {excluded})...")

    lut_orig, _ = load_hsv_model(HSV_MODELS_DIR, "original")
    lut_clahe, _ = load_hsv_model(HSV_MODELS_DIR, "clahe")

    orig_rows = []
    clahe_rows = []
    pred_o_dir = PREDICTIONS_ORIGINAL_DIR / "test"
    pred_c_dir = PREDICTIONS_CLAHE_DIR / "test"
    vis_dir = VISUALIZATIONS_DIR / "test"
    pred_o_dir.mkdir(parents=True, exist_ok=True)
    pred_c_dir.mkdir(parents=True, exist_ok=True)

    for idx, pair in enumerate(test_pairs):
        img = load_image_rgb(pair["image_path"])
        gt = load_binary_mask(pair["mask_path"])

        # Jalankan kedua skenario pada gambar dan parameter yang sama agar perbandingannya adil
        hitung_hsv_panel = idx < 6
        res_orig = detect_corrosion(
            img,
            lut_orig,
            use_clahe=False,
            compute_standalone_hsv=hitung_hsv_panel,
            patch_size=patch_size,
        )
        res_clahe = detect_corrosion(
            img,
            lut_clahe,
            use_clahe=True,
            compute_standalone_hsv=hitung_hsv_panel,
            patch_size=patch_size,
        )

        m_o = compute_binary_metrics(res_orig["combined_map"], gt)
        m_o["stem"] = pair["stem"]
        orig_rows.append(m_o)

        m_c = compute_binary_metrics(res_clahe["combined_map"], gt)
        m_c["stem"] = pair["stem"]
        clahe_rows.append(m_c)

        # Simpan topeng prediksi biner (0 atau 255)
        cv2.imwrite(str(pred_o_dir / f"{pair['stem']}.png"), res_orig["combined_map"].astype(np.uint8) * 255)
        cv2.imwrite(str(pred_c_dir / f"{pair['stem']}.png"), res_clahe["combined_map"].astype(np.uint8) * 255)

        save_clahe_comparison(
            res_orig["processed_rgb"],
            gt,
            res_orig["combined_map"],
            res_clahe["processed_rgb"],
            res_clahe["combined_map"],
            vis_dir / f"{pair['stem']}_clahe_comparison.png",
            suptitle=(
                f"test {pair['stem']} — Original vs Full CLAHE | "
                f"Orig IoU={m_o['IoU']:.3f}, CLAHE IoU={m_c['IoU']:.3f}"
            ),
        )

        if idx < 6:
            save_figure11(
                res_orig["processed_rgb"],
                res_orig["roughness_map"],
                res_orig["hsv_standalone_map"],
                res_orig["combined_map"],
                vis_dir / f"{pair['stem']}_fig11_original.png",
                suptitle=f"test {pair['stem']} — Figure 11 (Original)",
            )
            save_figure6(
                res_orig["processed_rgb"],
                gt,
                res_orig["combined_map"],
                vis_dir / f"{pair['stem']}_fig6_original.png",
                suptitle=f"test {pair['stem']} — Figure 6 (Original)",
            )

        if (idx + 1) % 5 == 0 or (idx + 1) == len(test_pairs):
            print(f"  Progres {idx + 1}/{len(test_pairs)}: citra {pair['stem']} selesai (IoU Orig={m_o['IoU']:.3f}, CLAHE={m_c['IoU']:.3f})")

    df_orig = pd.DataFrame(orig_rows)
    df_clahe = pd.DataFrame(clahe_rows)
    comp_df = build_comparison_table(summarize_metrics(df_orig), summarize_metrics(df_clahe))

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    df_orig.to_csv(METRICS_DIR / "test_per_image_original.csv", index=False)
    df_clahe.to_csv(METRICS_DIR / "test_per_image_clahe.csv", index=False)
    comp_df.to_csv(METRICS_DIR / "test_comparison_summary.csv", index=False)

    print("\nRingkasan Perbandingan Test:")
    print(comp_df.to_string(index=False))
    print("\nFile output tersimpan di:")
    print(f"  - Metrik CSV   : {METRICS_DIR}")
    print(f"  - Mask prediksi: {PREDICTIONS_ORIGINAL_DIR} & {PREDICTIONS_CLAHE_DIR}")
    print(f"  - Visualisasi  : {vis_dir}")


def main():
    parser = argparse.ArgumentParser(description="Deteksi Korosi GLCM + HSV dan Analisis CLAHE")
    parser.add_argument("--stage", required=True, choices=["build-ref", "single-sample", "eval-test"])
    parser.add_argument("--stem", default=None, help="Nama file (tanpa ekstensi) untuk uji satu sampel.")
    parser.add_argument("--patch-size", type=int, default=PATCH_SIZE)
    args = parser.parse_args()

    if args.stage == "build-ref":
        bangun_model_referensi()
    elif args.stage == "single-sample":
        uji_satu_sampel(stem=args.stem, patch_size=args.patch_size)
    elif args.stage == "eval-test":
        evaluasi_test(patch_size=args.patch_size)


if __name__ == "__main__":
    main()
