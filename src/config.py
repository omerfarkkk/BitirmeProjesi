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
# Kısa klipleri 2 sn'ye tamamlama yöntemi:
#   "zero"   -> sona sessizlik (sıfır) eklenir (ilk yöntem)
#   "repeat" -> klip kendini tekrar ederek uzatılır
# Veri analizi: sessizlik eklenen klip oranı sınıflar arasında çok farklı (silah %54, normal %14);
# model "sonda sessizlik var mı" ipucunu öğrenebilir. scripts/dolgu_karsilastirma.py ikisini karşılaştırır.
# Kısa klip dolgusu: "zero" (sona sessizlik). Danışmanla kararlaştırıldı (13 Aralık 2026).
# Dolgu karşılaştırmasında (results/dolgu_karsilastirma) SVM'nin dolgulu kliplerde sessizlik ipucunu kullandığı,
# ancak gerçek kullanıma en yakın ölçü olan DOLGUSUZ kliplerde sessizlikle eğitilen modelin 5 turun 5'inde
# daha iyi olduğu görüldü. Bu yüzden zero korunur ve evaluate dolgusuz kliplerdeki doğruluğu ayrıca raporlar.
# Önbellek ve model adları dolgu modunu içerir (features.cache_tag); değiştirmek için önbellek silmeye gerek yok.
PAD_MODE = "zero"
PAD_MODES = ("zero", "repeat")

# CNN eğitiminde veri artırma (zaman/frekans kaydırma). Danışman kararı: birinci dönemde KULLANILMAZ.
# İkinci dönemde SpecAugment ile birlikte değerlendirilecek (yalnızca eğitim katlarına uygulanır).
CNN_AUGMENT = False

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
# Bir klip birden fazla FARKLI tehlike sınıfına eşleniyorsa (ör. hem çığlık hem silah) belirsizdir, atlanır.
FSD50K_MAP = [
    ("Gunshot_and_gunfire", "silah"),
    ("Shatter", "cam"),
    ("Screaming", "ciglik"),
]
# FSD50K'dan normal sınıfa alınan "zor" sesler (R4). Sıra önemli: ilk eşleşen alt tür olur.
# Not: havai fişek klipleri FSD50K'da "Explosion" etiketini de taşır, bu yüzden Explosion dışlanmaz.
FSD50K_NORMAL = ["Fireworks", "Slam", "Knock", "Door", "Laughter", "Applause",
                 "Crushing", "Chink_and_clink", "Thump_and_thud"]
# Bu etiketleri taşıyan klipler normal sınıfa ALINMAZ: tehlikeye fazla yakın
# (bağırma ~ çığlık, bardak/cam ~ cam kırılması).
FSD50K_EXCLUDE = ["Shout", "Yell", "Glass"]
# FSD50K'nın tamamı (~25 GB) yerine notebooks/01_fsd50k_indir.ipynb ile seçilen klipler
# saklandığı için diskte olmayan FSD50K klipleri atlanır.

# Gürültü havuzu: bu kategoriler normal sınıfa ALINMAZ, sadece gürültü olarak kullanılır.
NOISE_ESC50 = ["rain", "wind", "sea_waves", "airplane", "engine", "train"]
NOISE_US8K = ["air_conditioner", "engine_idling"]

# Normal sınıfın tehlike sınıflarını ezmemesi için kaynak başına üst sınır (R2).
# Sınır, o kaynağın normal alt türleri arasında EŞİT dağıtılır (ör. US8K: 7 tür x ~51).
# Rastgele örnekleme yapılsaydı normal sınıf ~%90 US8K olur, ESC-50/FSD50K'daki zor örnekler kaybolurdu.
# None = o kaynaktaki normal kliplerin hepsi alınır.
NORMAL_CAP = {"esc50": None, "us8k": 360, "fsd50k": 500, "custom": None}
