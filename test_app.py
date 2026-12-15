"""app.py'yi tarayıcısız, fonksiyon düzeyinde test eder.

Çalıştırma: python test_app.py
Kontroller:
 1. Ön işleme: MedMNIST görüntüsü `goruntuyu_hazirla`dan değişmeden geçer (eğitim = GUI hattı).
 2. Dış görüntü biçimleri: RGB, RGBA, 16 bit, dikdörtgen, büyük boyut -> doğru şekil.
 3. demo_ornekler/ üzerinde uçtan uca tahmin: dosyadan okunan PNG ile eğitimdeki tensörün
    tahmini aynı; çıktı alanları geçerli; doğruluk raporu.
 4. arayuz() Gradio çıktılarını üretir.
"""
import csv
import sys
sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolunda Türkçe/simge
from pathlib import Path

import numpy as np
from PIL import Image

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))

import app  # noqa: E402
from src.veri import goruntuyu_hazirla, onisle, yukle  # noqa: E402

hatalar = []


def kontrol(kosul, mesaj):
    print(("  ✓ " if kosul else "  ✗ ") + mesaj)
    if not kosul:
        hatalar.append(mesaj)


print("1) Ön işleme birim dönüşüm kontrolü")
model, boyut, esik = app.model_al()
x, _ = yukle(boyut, "train")
ayni = all(np.array_equal(goruntuyu_hazirla(x[i], boyut), x[i]) for i in range(50))
kontrol(ayni, f"50 eğitim görüntüsü {boyut}×{boyut} hattından değişmeden geçti")
kontrol(onisle(x[0], boyut).shape == (1, boyut, boyut), "onisle çıktı şekli (1,H,W)")
kontrol(abs(onisle(np.full((10, 10), 255, np.uint8), boyut).max() - 1.0) < 1e-6, "normalizasyon [-1,1]")

print("2) Dış görüntü biçimleri")
taban = Image.open(sorted((KOK / "demo_ornekler").glob("*.png"))[0])
bicimler = {
    "RGB": taban.convert("RGB"),
    "RGBA": taban.convert("RGBA"),
    "16 bit": Image.fromarray((np.asarray(taban, dtype=np.uint16) * 257)),
    "dikdörtgen 300x200": taban.resize((300, 200)),
    "büyük 1024x1024": taban.resize((1024, 1024)),
    "numpy float": np.asarray(taban, dtype=np.float32) / 255.0,
}
for ad, g in bicimler.items():
    r = app.tahmin_et(g)
    kontrol(r["girdi_gri"].shape == (boyut, boyut) and 0 <= r["p_zature"] <= 1, f"{ad}: p={r['p_zature']:.3f}")
p_rgb = app.tahmin_et(bicimler["RGB"])["p_zature"]
p_gri = app.tahmin_et(taban)["p_zature"]
kontrol(abs(p_rgb - p_gri) < 1e-4, "RGB'ye çevrilmiş gri görüntü aynı tahmini verir")
kontrol(app.renkli_mi(Image.new("RGB", (64, 64), (200, 30, 30))), "renkli görüntü uyarısı tetiklenir")
kontrol(not app.renkli_mi(bicimler["RGB"]), "gri röntgen renkli sayılmaz")

print("3) demo_ornekler uçtan uca")
with open(KOK / "demo_ornekler" / "etiketler.csv", encoding="utf-8") as f:
    satirlar = list(csv.DictReader(f))
dogru, dusuk = 0, 0
sonuc_satirlari = []
for s in satirlar:
    r = app.tahmin_et(KOK / "demo_ornekler" / s["dosya"])
    gercek = int(s["etiket"])
    dogru += r["sinif_no"] == gercek
    dusuk += r["dusuk_guven"]
    kontrol(r["cam_rgb"].shape == (boyut, boyut, 3) and r["cam"].max() <= 1.0 + 1e-6,
            f"{s['dosya']}: gerçek={s['sinif']:<7} tahmin={r['sinif']:<7} p={r['p_zature']:.3f}"
            + (" [düşük güven]" if r["dusuk_guven"] else ""))
    sonuc_satirlari.append((s["dosya"], s["sinif"], r["sinif"], r["p_zature"], r["dusuk_guven"]))
print(f"   Demo doğruluğu: {dogru}/{len(satirlar)}, düşük güven: {dusuk}")
# PNG -> GUI yolu ile veri kümesi dizisi -> toplu eğitim/değerlendirme yolu aynı olasılığı vermeli
import torch  # noqa: E402
from src.egitim import olasilik  # noqa: E402
from src.veri import onisle_toplu  # noqa: E402
xt, _ = yukle(boyut, "test")  # yalnız demo görüntülerinin dizideki karşılıkları (seçimde kullanılmaz)
idx = [int(s["test_indeksi"]) for s in satirlar]
p_toplu = olasilik(model, torch.from_numpy(onisle_toplu(xt[idx], boyut)).to(app.CIHAZ))
p_gui = np.array([r[3] for r in sonuc_satirlari])
fark = float(np.abs(p_toplu - p_gui).max())
kontrol(fark < 0.02, f"GUI yolu ile toplu değerlendirme yolu aynı tahmini veriyor (en büyük fark {fark:.4f}; "
        "bf16/fp32 farkı tolere edilir)")

print("4) arayuz() çıktıları")
etiket, metin, isi, onis = app.arayuz(taban)
kontrol(set(etiket) == {"Normal", "Zatürre"} and abs(sum(etiket.values()) - 1) < 1e-5, "olasılık sözlüğü")
kontrol("teşhis aracı değildir" in metin and "eşik" in metin, "uyarı ve eşik metni")
kontrol(isi.size == (256, 256) and onis.size == (256, 256), "ısı haritası ve ön işlenmiş görüntü")
kontrol(app.arayuz(None)[0] is None, "boş girdi güvenli")

with open(KOK / "results" / "demo_test_sonuclari.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["dosya", "gercek", "tahmin", "p_zature", "dusuk_guven"])
    w.writerows(sonuc_satirlari)

print(f"\nSONUÇ: {'BAŞARILI' if not hatalar else f'{len(hatalar)} HATA'}"
      f" | demo {dogru}/{len(satirlar)} doğru, eşik={esik:.2f}, boyut={boyut}")
sys.exit(1 if hatalar else 0)
