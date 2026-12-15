"""Poster: results.json -> Jinja2 şablonu -> HTML -> Playwright (Chromium) A2 PDF -> pypdfium2 PNG.

Posterdeki TÜM sayılar results.json'dan gelir; şablonda elle sayı yazılmaz.
Çalıştırma: python poster/olustur.py
"""
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
import jinja2  # noqa: E402

KOK = Path(__file__).resolve().parents[1]
DIZIN = KOK / "poster"


# ------------------------------------------------------------------ biçimlendirme (Türkçe ondalık virgül)
def s(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


def pm(o, n=3):
    return f"{s(o['ort'], n)} ± {s(o['std'], n)}"


def yuzde(x, n=1):
    return "%" + s(100 * x, n)


def ga(aralik, n=3):
    return f"[{s(aralik[0], n)}; {s(aralik[1], n)}]"


def binlik(x):
    return f"{x:,}".replace(",", ".")


def kisa_param(n):
    # "B" milyar sanılabileceği için açık birimler: bin, mn (milyon)
    return f"{s(n / 1e6, 2)} mn" if n >= 1e6 else (f"{s(n / 1e3, 1)} bin" if n >= 1e3 else str(n))


def baglam(r: dict) -> dict:
    """Şablona giden tüm değerler."""
    d = r["deneyler"]
    v = r["veri"]["boyutlar"]["128"]
    sec = r["secimler"]
    f = r["final"]
    am = f["ana_model"]
    hp = d.get("hp_dogrulama", {})
    son = hp["optuna"] if sec.get("hiperparametre") else d["modeller"]["cnn_artirmali"]
    a = son["ayar"]
    modeller = []
    for k, ad in [("dummy", "Dummy"), ("lr", "Lojistik reg."), ("mlp", "MLP"),
                  ("cnn_artirmasiz", "CNN (artırmasız)"), ("cnn_artirmali", "CNN (artırmalı)")]:
        m = d["modeller"][k]
        modeller.append({"ad": ad, "param": kisa_param(m["parametre"]) if m["parametre"] else "–",
                         "mcc": pm(m["ozet"]["mcc"]), "f1": pm(m["ozet"]["f1"]),
                         "mcc_kisa": f'{s(m["ozet"]["mcc"]["ort"])}<small style="font-size:14pt"> ± '
                                     f'{s(m["ozet"]["mcc"]["std"])}</small>',
                         "auc": s(m["ozet"]["roc_auc"]["ort"])})
    if sec.get("hiperparametre"):
        modeller.append({"ad": "CNN, Optuna HP", "param": kisa_param(hp["optuna"]["parametre"]),
                         "mcc": pm(hp["optuna"]["ozet"]["mcc"]), "f1": pm(hp["optuna"]["ozet"]["f1"]),
                         "auc": s(hp["optuna"]["ozet"]["roc_auc"]["ort"])})
    coz = {b: {"mcc": pm(d["cozunurluk"][b]["ozet"]["mcc"]),
               "sure": f"{d['cozunurluk'][b]['ozet']['egitim_suresi_s']['ort']:.0f}"} for b in ("28", "64", "128")}
    den = {k: pm(d["dengesizlik"][k]["ozet"]["mcc"]) for k in ("yok", "agirlikli", "ornekleme")}
    t05, te = am["test_05"], am["test_esik"]
    op = d["optuna"]
    lr_mcc = d["modeller"]["lr"]["ozet"]["mcc"]["ort"]
    cnn_mcc = son["ozet"]["mcc"]["ort"]
    return {
        "n": {"train": binlik(v["train"]["n"]), "val": v["val"]["n"], "test": v["test"]["n"],
              "toplam": binlik(v["train"]["n"] + v["val"]["n"] + v["test"]["n"]),
              "tr_oran": yuzde(v["train"]["zature_orani"]), "va_oran": yuzde(v["val"]["zature_orani"]), "te_oran": yuzde(v["test"]["zature_orani"])},
        "mimari": "Conv" + "-".join(map(str, a["kanallar"])) + " → GAP → 2",
        "boyut": a["boyut"], "param": kisa_param(son["parametre"]),
        "lr": s(a["lr"], 4) if a["lr"] < 1e-3 else s(a["lr"], 3), "wd": f"{a['wd']:.0e}".replace("e-0", "e-"),
        "dropout": s(a["dropout"], 2), "batch": a["batch"], "aci": f"{a['aci']:.0f}",
        "cevirme": a["cevirme"], "dengesizlik": sec["dengesizlik"],
        "coz": coz, "den": den,
        "cev": {"yok": pm(d["cevirme"]["cevirmesiz"]["ozet"]["mcc"]),
                "var": pm(d["cevirme"]["cevirmeli"]["ozet"]["mcc"])},
        "modeller": modeller,
        "lr_mcc": s(lr_mcc), "cnn_mcc": s(cnn_mcc), "fark_lr": s(cnn_mcc - lr_mcc, 2),
        "optuna": {"n": op["deneme_sayisi"], "dk": f"{op['sure_dk']:.0f}", "benimsendi": bool(sec.get("hiperparametre")),
                   "en_iyi": s(op["en_iyi_deger"]),
                   "hp_mcc": pm(hp["optuna"]["ozet"]["mcc"]) if hp else "–",
                   "vars_mcc": pm(hp["varsayilan"]["ozet"]["mcc"]) if hp else "–"},
        "esik": {"deger": s(am["esik"], 2), "val05": pm(d["esik"]["ozet"]["val_05"]["mcc"]),
                 "valesik": pm(d["esik"]["ozet"]["val_esik"]["mcc"]),
                 "esikler": ", ".join(s(t["esik"], 2) for t in d["esik"]["tohumlar"])},
        "t05": {k: s(t05[k]) for k in ("mcc", "f1", "roc_auc", "pr_auc", "brier", "dengeli_dogruluk", "recall", "ozgulluk", "dogruluk", "precision")},
        "te": {k: s(te[k]) for k in ("mcc", "f1", "roc_auc", "pr_auc", "brier", "dengeli_dogruluk", "recall", "ozgulluk", "dogruluk", "precision")},
        "t05_yuzde": {k: yuzde(t05[k]) for k in ("dogruluk", "recall", "ozgulluk", "dengeli_dogruluk")},
        "te_yuzde": {k: yuzde(te[k]) for k in ("dogruluk", "recall", "ozgulluk", "dengeli_dogruluk")},
        "ga05": {k: ga(am["ga_05"][k]) for k in am["ga_05"]},
        "gaesik": {k: ga(am["ga_esik"][k]) for k in am["ga_esik"]},
        "km05": am["test_05"]["karisiklik"], "kmesik": am["test_esik"]["karisiklik"],
        "esik_test_iyi": te["mcc"] > t05["mcc"],
        "tohum_test": {"mcc05": pm(f["ozet_05"]["mcc"]), "mccesik": pm(f["ozet_esik"]["mcc"]),
                       "f105": pm(f["ozet_05"]["f1"]), "auc": pm(f["ozet_05"]["roc_auc"])},
        "val_test_dusus": s(son["ozet"]["mcc"]["ort"] - f["ozet_05"]["mcc"]["ort"], 2),
        "dummy_test": {"dogruluk": yuzde(f["dummy_referans"]["dogruluk"]), "f1": s(f["dummy_referans"]["f1"]),
                       "mcc": s(f["dummy_referans"]["mcc"])},
        "ana_tohum": am["tohum"],
        "km": dict(zip(("tn", "fp", "fn", "tp"), [x for satir in te["karisiklik"] for x in satir])),
        "n_normal_test": te["karisiklik"][0][0] + te["karisiklik"][0][1],
        "n_zature_test": te["karisiklik"][1][0] + te["karisiklik"][1][1],
        "tohum_ozg": pm(f["ozet_05"]["ozgulluk"], 3), "tohum_duy": pm(f["ozet_05"]["recall"], 3),
        "val_mcc_son": pm(son["ozet"]["mcc"]),
    }


def html_uret() -> Path:
    r = json.loads((KOK / "results.json").read_text(encoding="utf-8"))
    ortam = jinja2.Environment(loader=jinja2.FileSystemLoader(DIZIN), undefined=jinja2.StrictUndefined,
                               autoescape=False)
    html = ortam.get_template("sablon.html").render(**baglam(r), sekil=(KOK / "figures").as_uri())
    yol = DIZIN / "poster.html"
    yol.write_text(html, encoding="utf-8")
    return yol


# Şablonda bilerek yazılmış, results.json'dan gelmeyen sayılar (tasarım sabitleri / literatür bilgisi)
SABIT_SAYILAR = {
    "1", "2", "3", "4", "5", "6", "7", "8",  # bölüm, şekil, tablo ve kaynak numaraları; "3 tohum", "5 model"
    "95",  # "%95 GA" (güven aralığı düzeyi); "1–5 yaş" literatürden [2], 1 ve 5 yukarıda
}


def _sayilar(metin: str) -> list[str]:
    return re.findall(r"\d+(?:,\d+)?", metin.replace(".", ""))  # binlik noktası atılır: 5.856 → 5856


def sayi_karsilastir(poster_metni: str):
    """Posterde görünen her sayı results.json'dan türeyen bir değerle eşleşiyor mu? (kaynakça hariç)"""
    r = json.loads((KOK / "results.json").read_text(encoding="utf-8"))
    beklenen = set()

    def topla(x):
        if isinstance(x, dict):
            [topla(y) for y in x.values()]
        elif isinstance(x, (list, tuple)):
            [topla(y) for y in x]
        else:
            beklenen.update(_sayilar(str(x)))
    topla(baglam(r))
    gorulen = _sayilar(re.sub(r"\S+@\S+", "", poster_metni))  # e-posta adresindeki rakamlar sayı değildir
    eslesmeyen = sorted({x for x in gorulen if x not in beklenen and x not in SABIT_SAYILAR})
    print(f"Sayı karşılaştırması: posterde {len(gorulen)} sayı, results.json ile eşleşmeyen: "
          f"{eslesmeyen if eslesmeyen else 'yok'}")
    return eslesmeyen


def pdf_png(html_yolu: Path):
    from playwright.sync_api import sync_playwright
    import pypdfium2 as pdfium
    pdf = DIZIN / "poster.pdf"
    with sync_playwright() as p:
        try:  # Playwright'ın kendi Chromium'u; yoksa kurulu Chrome (Chromium tabanlı)
            t = p.chromium.launch()
        except Exception:
            t = p.chromium.launch(channel="chrome")
        sayfa = t.new_page()
        sayfa.goto(html_yolu.as_uri())
        sayfa.wait_for_load_state("networkidle")
        # Taşma denetimi: herhangi bir bölüm kutusu içeriğini aşıyor mu?
        tasan = sayfa.evaluate("""() => [...document.querySelectorAll('.sutun')].map(
            (c, i) => ({sutun: i + 1, fazla_px: c.scrollHeight - c.clientHeight}))""")
        print("Sütun taşma denetimi (px, >0 ise taşma):", tasan)
        h1 = sayfa.evaluate("""() => { const h = document.querySelector('h1');
            return Math.round(h.getBoundingClientRect().height / parseFloat(getComputedStyle(h).lineHeight)); }""")
        print("Başlık satır sayısı:", h1, "(en çok 2)" if h1 <= 2 else "→ 2'yi aşıyor!")
        # innerText canlı sayfadan alınır (hücreler sekmeyle ayrılır); kaynakça ve alt bilgi (tarih) çıkarılır
        sayi_karsilastir(sayfa.evaluate("""() => document.body.innerText
            .replace(document.querySelector('.kaynak').innerText, '')
            .replace(document.querySelector('footer').innerText, '')"""))
        sayfa.pdf(path=str(pdf), width="420mm", height="594mm", print_background=True,
                  margin={"top": "0", "right": "0", "bottom": "0", "left": "0"})
        t.close()
    belge = pdfium.PdfDocument(str(pdf))
    print("PDF sayfa sayısı:", len(belge), "boyut (pt):", belge[0].get_size())
    belge[0].render(scale=150 / 72).to_pil().save(DIZIN / "poster.png")  # 150 dpi önizleme
    print("✓", pdf, "\n✓", DIZIN / "poster.png")


if __name__ == "__main__":
    pdf_png(html_uret())
