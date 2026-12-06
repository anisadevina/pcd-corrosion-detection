import cv2
import numpy as np

from src.config import CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID, TEST_DIR, TRAIN_DIR


def _baca_ukuran(path):
    # Ambil dimensi tinggi dan lebar citra tanpa mengubah file asli
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise IOError(f"Gagal membaca file: {path}")
    return int(arr.shape[0]), int(arr.shape[1])


def list_dataset_pairs(split, exclude_mismatched=True):
    """Ambil daftar pasangan (stem, image_path, mask_path, json_path) untuk Train/Test."""
    split_lower = split.lower()
    if split_lower == "train":
        split_dir = TRAIN_DIR
    elif split_lower == "test":
        split_dir = TEST_DIR
    else:
        raise ValueError(f"Split tidak dikenal: {split}")

    img_dir = split_dir / "images"
    mask_dir = split_dir / "masks"
    json_dir = split_dir / "json"

    # Urutkan nama file secara numerik agar '2' muncul sebelum '10'
    img_files = sorted(
        [p for p in img_dir.iterdir() if p.is_file()],
        key=lambda p: (int(p.stem) if p.stem.isdigit() else 0, p.stem),
    )
    mask_by_stem = {p.stem: p for p in mask_dir.iterdir() if p.is_file()} if mask_dir.exists() else {}
    json_by_stem = {p.stem: p for p in json_dir.iterdir() if p.is_file()} if json_dir.exists() else {}

    pairs = []
    excluded = []

    for img_path in img_files:
        stem = img_path.stem
        if stem not in mask_by_stem:
            raise FileNotFoundError(f"Mask tidak ditemukan untuk {img_path.name} di {mask_dir}")

        mask_path = mask_by_stem[stem]
        json_path = json_by_stem.get(stem, json_dir / f"{stem}.json")

        ih, iw = _baca_ukuran(img_path)
        mh, mw = _baca_ukuran(mask_path)
        if (ih, iw) != (mh, mw):
            print(f"[Peringatan] Dimensi {stem} tidak cocok: citra=({ih},{iw}), mask=({mh},{mw})")
            if exclude_mismatched:
                excluded.append(stem)
                continue

        pairs.append({
            "stem": stem,
            "image_path": img_path,
            "mask_path": mask_path,
            "json_path": json_path,
            "height": ih,
            "width": iw,
        })

    return pairs, excluded


def load_image_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Gagal membaca gambar: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_binary_mask(path):
    # Gabungkan semua kelas anotasi korosi (> 0) menjadi label biner
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise IOError(f"Gagal membaca mask: {path}")
    if mask.ndim == 2:
        return mask > 0
    return np.any(mask > 0, axis=2)


def resize_keep_aspect(img, target_width=256):
    h, w = img.shape[:2]
    if w == target_width:
        return img.copy()
    new_h = max(1, int(round(h * (target_width / float(w)))))
    # INTER_AREA lebih bersih saat mengecilkan gambar resolusi tinggi
    interp = cv2.INTER_AREA if target_width < w else cv2.INTER_LINEAR
    return cv2.resize(img, (target_width, new_h), interpolation=interp)


def apply_clahe_lab(img_rgb, clip_limit=CLAHE_CLIP_LIMIT, tile_grid=CLAHE_TILE_GRID):
    # Terapkan CLAHE hanya pada kanal luminansi L agar warna kromatik a dan b tidak bergeser
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_eq = clahe.apply(l_chan)
    lab_eq = cv2.merge((l_eq, a_chan, b_chan))
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)
