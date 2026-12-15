"""GUI ekran görüntüsü: app.py'yi arka planda açar, bir demo röntgeni yükler, ekranı kaydeder.

Çalıştırma: python poster/ekran_goruntusu.py [demo_dosyasi.png]
"""
import subprocess
import sys
sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolunda Türkçe/simge
import time
import urllib.parse
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

KOK = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:7860"


def hazir_mi():
    try:
        urllib.request.urlopen(URL, timeout=2)
        return True
    except Exception:
        return False


def main():
    demo = KOK / "demo_ornekler" / (sys.argv[1] if len(sys.argv) > 1 else "demo_01.png")
    surec = subprocess.Popen([sys.executable, str(KOK / "app.py")], cwd=KOK)
    try:
        for _ in range(120):
            if hazir_mi():
                break
            time.sleep(1)
        else:
            raise RuntimeError("Arayüz açılmadı")
        with sync_playwright() as p:
            try:  # Playwright'ın kendi Chromium'u; yoksa kurulu Chrome (Chromium tabanlı)
                tarayici = p.chromium.launch()
            except Exception:
                tarayici = p.chromium.launch(channel="chrome")
            sayfa = tarayici.new_page(viewport={"width": 1280, "height": 1000}, device_scale_factor=2)
            sayfa.goto(URL)
            sayfa.wait_for_selector("input[type=file]", state="attached", timeout=60000)
            sayfa.set_input_files("input[type=file]", str(demo))
            sayfa.wait_for_selector("text=Tahmin:", timeout=60000)
            sayfa.wait_for_timeout(2500)
            hedef = KOK / "figures" / "gui_ekran.png"
            # Örnek galerisini dışarıda bırak: yalnız üst kısım (giriş, çıktı, ısı haritası)
            kutu = sayfa.locator("text=Demo örnekleri").first.bounding_box()
            yukseklik = int(kutu["y"]) - 10 if kutu else 1000
            sayfa.screenshot(path=str(hedef), clip={"x": 0, "y": 0, "width": 1280, "height": yukseklik})
            print("✓", hedef)
            # Poster için yalnız önemli kısımlar (A2 baskıda okunsun diye ayrı ayrı kırpılıp birleştirilir):
            # üstte tahmin + olasılık çubukları + eşik satırı, altta yüklenen röntgen | Grad-CAM.
            sayfa.set_viewport_size({"width": 1000, "height": 1000})
            # Yer kazanmak için etiket bileşeninin büyük başlığını ve bileşen etiketlerini gizle
            # (tahmin zaten "Tahmin: ..." satırında yazıyor)
            sayfa.add_style_tag(content="[data-testid=label-output-value], [data-testid=block-label] "
                                        "{display: none !important}")
            sayfa.wait_for_timeout(1500)
            parcalar = {  # metin parçaları öğe ekran görüntüsüyle, görüntüler GUI'nin sunduğu dosyadan alınır
                "etiket": sayfa.locator(".block", has_text="Sınıf olasılıkları").last,
                "tahmin": sayfa.get_by_text("Tahmin:", exact=False).first,
                "esik": sayfa.locator("p", has_text="Kullanılan eşik").first,
                "giris": sayfa.locator(".block", has_text="Röntgen yükle").last.locator("img").first,
                "cam": sayfa.locator(".block", has_text="Grad-CAM").last.locator("img").first,
            }
            from io import BytesIO
            from PIL import Image
            def al(ad, loc):
                if ad in ("giris", "cam"):  # görüntülerin kendisi (üstteki simge/başlık katmanları olmadan)
                    src = loc.get_attribute("src")
                    if src.startswith("data:"):
                        import base64
                        return Image.open(BytesIO(base64.b64decode(src.split(",", 1)[1]))).convert("RGB")
                    return Image.open(BytesIO(sayfa.request.get(urllib.parse.urljoin(URL + "/", src)).body())).convert("RGB")
                return Image.open(BytesIO(loc.screenshot())).convert("RGB")

            im = {ad: al(ad, loc) for ad, loc in parcalar.items()}
            tarayici.close()
            G = im["etiket"].width
            bosluk = 24
            # alt satırdaki iki görüntü yan yana sütun genişliğine sığacak ortak yükseklik
            h = int((G - bosluk) / sum(im[k].width / im[k].height for k in ("giris", "cam")))
            a, b = [im[k].resize((round(im[k].width * h / im[k].height), h), Image.LANCZOS) for k in ("giris", "cam")]
            ust = [im["etiket"], im["tahmin"], im["esik"]]
            son = Image.new("RGB", (G, sum(x.height for x in ust) + 3 * bosluk + h), "white")
            y = 0
            for x in ust:
                son.paste(x, (0, y)); y += x.height + (bosluk // 2)
            y += bosluk
            x0 = (G - a.width - b.width - bosluk) // 2
            son.paste(a, (x0, y)), son.paste(b, (x0 + a.width + bosluk, y))
            son = son.crop((0, 0, G, y + h))
            (KOK / "figures" / "poster").mkdir(parents=True, exist_ok=True)
            son.save(KOK / "figures" / "poster" / "gui.png")
            print("✓", KOK / "figures" / "poster" / "gui.png", son.size)
    finally:
        surec.terminate()
        surec.wait(timeout=20)


if __name__ == "__main__":
    main()
