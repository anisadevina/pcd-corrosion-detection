from pathlib import Path

# Path utama proyek dan folder data/output
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
TRAIN_DIR = DATASET_DIR / "Train"
TEST_DIR = DATASET_DIR / "Test"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
HSV_MODELS_DIR = OUTPUT_DIR / "hsv_models"
PREDICTIONS_ORIGINAL_DIR = OUTPUT_DIR / "predictions" / "original"
PREDICTIONS_CLAHE_DIR = OUTPUT_DIR / "predictions" / "clahe"
VISUALIZATIONS_DIR = OUTPUT_DIR / "visualizations"
METRICS_DIR = OUTPUT_DIR / "metrics"

# Parameter GLCM (menurut Khayatazad et al., 2020)
RESIZE_WIDTH = 256
GRAY_LEVELS = 32
GLCM_DISTANCE = 7
GLCM_ANGLE_DEG = 0.0
GLCM_SYMMETRIC = True
GLCM_NORMED = True
UNIFORMITY_THRESH = 0.15
# ukuran patch tidak ditulis eksplisit di paper; dikunci 16x16 sebelum evaluasi Test
PATCH_SIZE = 16

# Parameter Histogram HSV (menurut Khayatazad et al., 2020)
H_BINS = 256
S_BINS = 256
V_MIN = 50
V_MAX = 230
S_MIN_FOR_VMAX = 35
GAUSSIAN_SIGMA = 12.0
PROB_THRESHOLD_RATIO = 0.05

# Parameter CLAHE pada kanal L ruang warna CIELAB
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
