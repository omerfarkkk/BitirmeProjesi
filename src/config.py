"""Projenin tüm sabitleri tek yerde. Bir değeri değiştirmek gerekirse sadece burayı değiştirin."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # indirilen veri setleri buraya
NOISE_DIR = RAW_DIR / "noise"         # gürültü deneyleri için ayrılmış gürültü dosyaları
CUSTOM_DIR = RAW_DIR / "custom"       # MIVIA'dan çıkarılan / elle eklenen kayıtlar: custom/<sinif>/*.wav
META_DIR = DATA_DIR / "meta"          # metadata.csv, folds.csv
FEAT_DIR = DATA_DIR / "features"      # önbelleğe alınmış öznitelikler
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

# ---- Sınıflar ----
CLASSES = ["silah", "cam", "ciglik", "normal"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
DANGER_CLASSES = ["silah", "cam", "ciglik"]

# ---- Ön işleme (FG-1, FG-2) ----
SR = 16_000
CLIP_SECONDS = 2.0
CLIP_SAMPLES = int(SR * CLIP_SECONDS)

# ---- Öznitelikler (FG-3) ----
N_MFCC = 40
N_FFT = 1024        # 64 ms
HOP = 320           # 20 ms  -> 2 sn için 101 çerçeve
N_MELS = 64
FMIN, FMAX = 20, 8000

# ---- Deney düzeni ----
N_FOLDS = 5
SEED = 42
SNR_CONDITIONS = [None, 20, 10]   # None = temiz

# ---- Veri seti etiket eşlemeleri ----
# ESC-50 (meta/esc50.csv -> 'category' sütunu)
ESC50_MAP = {
    "glass_breaking": "cam",
    # Tehlikeye benzeyen "zor" normal sesler (R4 önlemi):
    "door_wood_knock": "normal", "door_wood_creaks": "normal", "clapping": "normal",
    "fireworks": "normal", "laughing": "normal", "footsteps": "normal",
    "can_opening": "normal", "clock_alarm": "normal", "dog": "normal",
    "car_horn": "normal", "siren": "normal", "keyboard_typing": "normal",
    "crying_baby": "normal", "coughing": "normal", "church_bells": "normal",
}
# UrbanSound8K (metadata/UrbanSound8K.csv -> 'class' sütunu)
US8K_MAP = {
    "gun_shot": "silah",
    "dog_bark": "normal", "children_playing": "normal", "street_music": "normal",
    "car_horn": "normal", "drilling": "normal", "jackhammer": "normal", "siren": "normal",
}
# FSD50K (ground_truth/dev.csv, eval.csv -> 'labels' sütunu, virgülle ayrılmış)
# Sıra önemli: bir klipte birden fazla etiket varsa ilk eşleşen kazanır.
FSD50K_MAP = [
    ("Gunshot_and_gunfire", "silah"),
    ("Shatter", "cam"),
    ("Screaming", "ciglik"),
]
# Gürültü havuzu: bu kategoriler normal sınıfa ALINMAZ, sadece gürültü olarak kullanılır.
NOISE_ESC50 = ["rain", "wind", "sea_waves", "airplane", "engine", "train"]
NOISE_US8K = ["air_conditioner", "engine_idling"]

# Normal sınıfın tehlike sınıflarını ezmemesi için üst sınır (R2)
MAX_NORMAL_RATIO = 2.0   # normal sayısı <= en kalabalık tehlike sınıfı * bu oran
