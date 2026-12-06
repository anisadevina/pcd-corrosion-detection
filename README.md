# Replikasi Deteksi Korosi Khayatazad et al. (2020) dengan Analisis CLAHE

Implementasi metode deteksi korosi permukaan baja berdasarkan:
> Khayatazad, M., De Pue, L., & De Waele, W. (2020). *Detection of corrosion on steel structures using automated image processing*. Developments in the Built Environment, 3, 100022.

Pembagian dataset mengikuti struktur paper:
- `dataset/Train/`: `8` citra permukaan karat penuh untuk membangun model referensi HSV (Original & Full CLAHE).
- `dataset/Test/`: `31` citra uji pilihan (`images/`, `masks/`, `json/`).

---

## Struktur Direktori

```text
├── dataset/
│   ├── Train/                 # 8 citra pelat karat penuh (HSV reference)
│   └── Test/                  # 31 citra uji (images/, masks/, json/)
├── src/
│   ├── config.py              # Parameter terpusat GLCM, HSV, CLAHE, dan path
│   ├── preprocessing.py       # Validasi image-mask, resize lebar 256px, LAB-CLAHE
│   ├── glcm_analysis.py       # Kuantisasi 32 level, GLCM 0° d=7, Uniformity < 0.15
│   ├── hsv_analysis.py        # Histogram 2D HS, eksklusi V, circular Gaussian sigma=12
│   ├── corrosion_detection.py # Pipeline berurutan Roughness -> Color -> Binary Mask
│   ├── evaluation.py          # TP, FP, FN, Precision, Recall, IoU (Macro/Micro/Delta)
│   └── visualization.py       # Visualisasi Figure 11, Figure 6, dan perbandingan CLAHE
├── outputs/
│   ├── hsv_models/            # Model referensi HSV (Original & CLAHE) + metadata
│   ├── predictions/           # Mask prediksi biner Test (original/ & clahe/)
│   ├── visualizations/        # Visualisasi diagnostik dan Test
│   ├── metrics/               # Tabel metrik per-gambar dan ringkasan CSV
├── main.py                    # Entry point CLI bertahap
└── requirements.txt
```

---

## Instalasi & Cara Menjalankan

```powershell
pip install -r requirements.txt

# 1. Bangun model referensi HSV dari 8 citra dataset/Train/
python main.py --stage build-ref

# 2. (Opsional) Uji diagnostik satu sampel Test
python main.py --stage single-sample

# 3. Evaluasi final seluruh 31 citra dataset/Test/
python main.py --stage eval-test
```

---

## Ringkasan Hasil Final Test (`n = 31`)

- **Original**: Macro Precision `0.6106`, Macro Recall `0.6929`, Macro IoU `0.4384` | Micro Precision `0.5684`, Micro Recall `0.7388`, Micro IoU `0.4733`
- **Full CLAHE**: Macro Precision `0.5390` (`-0.0716`), Macro Recall `0.7175` (`+0.0246`), Macro IoU `0.4097` (`-0.0287`) | Micro Precision `0.5013` (`-0.0671`), Micro Recall `0.7604` (`+0.0216`), Micro IoU `0.4329` (`-0.0404`)
