"""Veri yükleme ve ORTAK ön işleme.

Eğitim, değerlendirme ve GUI aynı `onisle` fonksiyonunu kullanır; böylece
dışarıdan yüklenen bir röntgen, modele MedMNIST görüntüleriyle aynı yoldan girer.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

KOK = Path(__file__).resolve().parents[1]
VERI_DIZINI = KOK / "data"
SINIF_ADLARI = ["Normal", "Zatürre"]  # 0: normal, 1: pnömoni (MedMNIST etiketleri)

# Normalizasyon: [0, 255] -> [0, 1] -> (x - 0,5) / 0,5 -> [-1, 1].
# Sabit değerler kullanıldı (veriye göre hesaplanmadı), böylece test/GUI ile
# eğitim arasında istatistik sızıntısı ve uyumsuzluk riski olmaz.
ORTALAMA = 0.5
STD = 0.5


def dosya_yolu(boyut: int) -> Path:
    """MedMNIST+ dosya adı: 28 için ek yok, diğerleri için _64, _128."""
    ek = "" if boyut == 28 else f"_{boyut}"
    return VERI_DIZINI / f"pneumoniamnist{ek}.npz"


def yukle(boyut: int, bolme: str):
    """Resmi bölmeyi (train/val/test) uint8 görüntü ve 0/1 etiket olarak döndürür."""
    if bolme not in ("train", "val", "test"):
        raise ValueError(bolme)
    with np.load(dosya_yolu(boyut)) as d:
        x = d[f"{bolme}_images"]  # (N, H, W) uint8
        y = d[f"{bolme}_labels"].ravel().astype(np.int64)
    return x, y


def merkez_kare_kirp(img: Image.Image) -> Image.Image:
    """Kısa kenar boyunda, merkezden kare kırpma (MedMNIST'teki gibi)."""
    w, h = img.size
    k = min(w, h)
    sol, ust = (w - k) // 2, (h - k) // 2
    return img.crop((sol, ust, sol + k, ust + k))


def goruntuyu_hazirla(goruntu, boyut: int) -> np.ndarray:
    """Herhangi bir girdiyi (PIL, numpy, dosya yolu) boyut×boyut uint8 griye çevirir.

    Adımlar: gri tonlama -> merkezden kare kırpma -> bicubic yeniden boyutlandırma.
    MedMNIST görüntüleri zaten kare ve doğru boyutta olduğundan bu adımlar onlar
    için birim dönüşümdür; dış görüntüler için ise MedMNIST hattını taklit eder.
    """
    if isinstance(goruntu, (str, Path)):
        goruntu = Image.open(goruntu)
    if isinstance(goruntu, np.ndarray):
        a = goruntu
        if a.dtype != np.uint8:  # float girdiyi [0,255]'e ölçekle
            a = a.astype(np.float64)
            a = (a - a.min()) / max(a.max() - a.min(), 1e-8) * 255
            a = a.astype(np.uint8)
        goruntu = Image.fromarray(a)
    goruntu = ImageOps.exif_transpose(goruntu)  # telefon fotoğraflarında yön düzeltme
    if goruntu.mode in ("RGBA", "LA", "P"):
        # Saydam alanları siyah zemine oturt (röntgen arka planı koyudur)
        goruntu = goruntu.convert("RGBA")
        zemin = Image.new("RGBA", goruntu.size, (0, 0, 0, 255))
        goruntu = Image.alpha_composite(zemin, goruntu)
    if goruntu.mode in ("I;16", "I", "F"):  # 16 bit PNG vb.
        a = np.asarray(goruntu, dtype=np.float64)
        a = (a - a.min()) / max(a.max() - a.min(), 1e-8) * 255
        goruntu = Image.fromarray(a.astype(np.uint8))
    goruntu = goruntu.convert("L")
    goruntu = merkez_kare_kirp(goruntu)
    if goruntu.size != (boyut, boyut):
        goruntu = goruntu.resize((boyut, boyut), Image.Resampling.BICUBIC)
    return np.asarray(goruntu, dtype=np.uint8)


def normalize(x_uint8: np.ndarray) -> np.ndarray:
    """uint8 (…, H, W) -> float32 (…, 1, H, W), [-1, 1] aralığında."""
    x = x_uint8.astype(np.float32) / 255.0
    x = (x - ORTALAMA) / STD
    return x[..., None, :, :]


def onisle(goruntu, boyut: int) -> np.ndarray:
    """TEK ön işleme fonksiyonu: tek görüntü -> (1, boyut, boyut) float32.

    GUI bunu doğrudan çağırır; eğitim tarafı `onisle_toplu` ile aynı adımları
    (hazırla + normalize) toplu uygular.
    """
    return normalize(goruntuyu_hazirla(goruntu, boyut))


def onisle_toplu(x_uint8: np.ndarray, boyut: int) -> np.ndarray:
    """Veri kümesi için: her görüntüyü aynı `goruntuyu_hazirla` yolundan geçirir."""
    if x_uint8.shape[1:] != (boyut, boyut):
        x_uint8 = np.stack([goruntuyu_hazirla(g, boyut) for g in x_uint8])
    return normalize(x_uint8)
