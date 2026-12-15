"""Zatürre tespiti — canlı tahmin arayüzü (Gradio).

Çalıştırma:  python app.py   ->  http://127.0.0.1:7860
Bu bir teşhis aracı DEĞİLDİR; ders projesi kapsamında bir gösterimdir.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.gradcam import bindir, grad_cam
from src.modeller import model_olustur
from src.veri import SINIF_ADLARI, goruntuyu_hazirla, normalize

KOK = Path(__file__).resolve().parent
MODEL_YOLU = KOK / "models" / "gui_model.pt"
CIHAZ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DUSUK_GUVEN_ARALIGI = (0.4, 0.6)
UYARI = ("⚠️ **Bu bir teşhis aracı değildir.** Yalnızca eğitim amaçlı bir ders projesidir; "
         "model tek merkezli, çocuk hastalara ait bir veri kümesiyle eğitilmiştir. "
         "Klinik karar için hekime başvurun.")

_MODEL = None


def model_al():
    """GUI modelini bir kez yükler: ağırlıklar + eğitim boyutu + val'de seçilen eşik."""
    global _MODEL
    if _MODEL is None:
        k = torch.load(MODEL_YOLU, map_location=CIHAZ, weights_only=False)
        a = k["ayar"]
        m = model_olustur(a["model"], a["boyut"], kanallar=tuple(a["kanallar"]), dropout=a["dropout"])
        m.load_state_dict(k["durum"])
        _MODEL = (m.to(CIHAZ).eval(), a["boyut"], float(k["esik"]))
    return _MODEL


def virgul(x: float, n: int) -> str:
    """Türkçe ondalık gösterim: 0.5 -> 0,50."""
    return f"{x:.{n}f}".replace(".", ",")


def renkli_mi(goruntu) -> bool:
    """Belirgin renkli girdi röntgen olmayabilir (alan dışı uyarısı için kaba kontrol)."""
    if not isinstance(goruntu, Image.Image) or goruntu.mode not in ("RGB", "RGBA"):
        return False
    a = np.asarray(goruntu.convert("RGB").resize((64, 64)), dtype=np.float32)
    return float(np.abs(a - a.mean(axis=2, keepdims=True)).mean()) > 12.0


def tahmin_et(goruntu) -> dict:
    """Fonksiyon düzeyinde tahmin (GUI ve testler bunu kullanır).

    goruntu: PIL.Image, numpy dizisi veya dosya yolu.
    """
    model, boyut, esik = model_al()
    if isinstance(goruntu, (str, Path)):
        goruntu = Image.open(goruntu)
    gri = goruntuyu_hazirla(goruntu, boyut)          # eğitimle AYNI ön işleme
    x = torch.from_numpy(normalize(gri)[None]).to(CIHAZ)  # (1,1,H,W)
    cam, olas = grad_cam(model, x)
    p = float(olas[1])
    sinif = int(p >= esik)
    dusuk = (DUSUK_GUVEN_ARALIGI[0] <= p <= DUSUK_GUVEN_ARALIGI[1]) or abs(p - esik) < 0.1
    return {
        "sinif": SINIF_ADLARI[sinif], "sinif_no": sinif, "p_zature": p,
        "olasiliklar": {SINIF_ADLARI[0]: 1 - p, SINIF_ADLARI[1]: p},
        "esik": esik, "boyut": boyut, "dusuk_guven": dusuk, "renkli": renkli_mi(goruntu),
        "girdi_gri": gri, "cam": cam, "cam_rgb": bindir(gri, cam),
    }


def arayuz(goruntu):
    if goruntu is None:
        return None, "Lütfen bir göğüs röntgeni yükleyin.", None, None
    r = tahmin_et(goruntu)
    satirlar = [f"### Tahmin: **{r['sinif']}**",
                f"Zatürre olasılığı: **{virgul(r['p_zature'], 3)}** · Kullanılan eşik: **{virgul(r['esik'], 2)}** "
                f"(doğrulama kümesinde MCC'yi en üst yapan eşik) · Girdi boyutu: {r['boyut']}×{r['boyut']}"]
    if r["dusuk_guven"]:
        satirlar.append("🟠 **Düşük güven:** olasılık belirsiz bölgede (0,4–0,6 ya da eşiğe çok yakın). "
                        "Sonuç güvenilir değildir.")
    if r["renkli"]:
        satirlar.append("🟠 **Uyarı:** görüntü renkli; göğüs röntgeni olmayabilir.")
    satirlar.append("ℹ️ Dışarıdan gelen röntgenler eğitim verisinden (çocuk hastalar, tek merkez, "
                    "düşük çözünürlük) farklı olabilir; bu *alan kayması* başarımı düşürebilir.")
    satirlar.append(UYARI)
    return (r["olasiliklar"], "\n\n".join(satirlar),
            Image.fromarray(r["cam_rgb"]).resize((256, 256), Image.Resampling.NEAREST),
            Image.fromarray(r["girdi_gri"]).resize((256, 256), Image.Resampling.NEAREST))


def arayuz_olustur():
    import gradio as gr
    ornekler = sorted((KOK / "demo_ornekler").glob("*.png"))
    with gr.Blocks(title="Zatürre Tespiti — YSA Projesi") as demo:
        gr.Markdown("# Göğüs Röntgeninden Zatürre Tespiti\n"
                    "Sıfırdan eğitilmiş evrişimli sinir ağı (PneumoniaMNIST). "
                    "Bir röntgeni sürükleyip bırakın veya tıklayıp seçin (PNG/JPG).")
        gr.Markdown(UYARI)
        with gr.Row():
            with gr.Column(scale=1):
                giris = gr.Image(type="pil", label="Röntgen yükle", sources=["upload", "clipboard"],
                                 height=320)
                dugme = gr.Button("Tahmin et", variant="primary")
            with gr.Column(scale=1):
                etiket = gr.Label(num_top_classes=2, label="Sınıf olasılıkları")
                metin = gr.Markdown()
        with gr.Row():
            isi = gr.Image(label="Grad-CAM ısı haritası (modelin odaklandığı bölgeler)", height=280)
            onislenmis = gr.Image(label="Modele giren görüntü (ön işleme sonrası)", height=280)
        if ornekler:
            gr.Examples([[str(p)] for p in ornekler], inputs=giris, label="Demo örnekleri (test kümesinden)",
                        examples_per_page=20)
        cikislar = [etiket, metin, isi, onislenmis]
        dugme.click(arayuz, giris, cikislar)
        giris.change(arayuz, giris, cikislar)
    return demo


if __name__ == "__main__":
    import gradio as gr
    arayuz_olustur().launch(server_name="127.0.0.1", server_port=7860,
                            theme=gr.themes.Soft(primary_hue="blue", secondary_hue="green"))
