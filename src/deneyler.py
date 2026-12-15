"""Tüm deneyler tek komut satırı aracından çalışır.

Kullanım:  python -m src.deneyler --adim veri|dengesizlik|cevirme|cozunurluk|modeller|optuna|hp_dogrula|esik
           python -m src.deneyler --final      (test kümesi; yalnız bir kez)

Seçimler (dengesizlik yöntemi, çevirme, çözünürlük, hiperparametre, eşik) YALNIZCA
train/val ile yapılır ve results.json -> "secimler" altına yazılır. Test kümesi
yalnızca --final adımında okunur.
"""
import argparse
import csv
import hashlib
import json
import time
import sys
sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolunda Türkçe/simge
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .egitim import CIHAZ, Ayar, egit, olasilik, tensor_veri
from .metrikler import bootstrap_ga, egriler, en_iyi_esik, ozetle, tum_metrikler
from .modeller import model_olustur
from .veri import KOK, SINIF_ADLARI, yukle

SONUC = KOK / "results.json"
GECMIS = KOK / "results" / "gecmis.json"
MODEL_DIZINI = KOK / "models"
TOHUMLAR = (0, 1, 2)
OZET_ANAHTAR = ["dogruluk", "dengeli_dogruluk", "precision", "recall", "ozgulluk", "f1", "mcc",
                "roc_auc", "pr_auc", "brier"]


# ---------------------------------------------------------------- results.json yardımcıları
def _jsonla(o):
    if isinstance(o, dict):
        return {str(k): _jsonla(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonla(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and (np.isnan(o) or np.isinf(o)):
        return None
    return o


def oku(yol=SONUC) -> dict:
    return json.loads(Path(yol).read_text(encoding="utf-8")) if Path(yol).exists() else {}


def guncelle(anahtar_yolu: list, deger, yol=SONUC):
    """results.json içinde iç içe anahtarı günceller (diğer alanlara dokunmaz)."""
    d = oku(yol)
    hedef = d
    for k in anahtar_yolu[:-1]:
        hedef = hedef.setdefault(k, {})
    hedef[anahtar_yolu[-1]] = _jsonla(deger)
    Path(yol).parent.mkdir(parents=True, exist_ok=True)
    Path(yol).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def secim(ad, varsayilan=None):
    return oku().get("secimler", {}).get(ad, varsayilan)


def temel_ayar(**kw) -> Ayar:
    """Önceki adımlarda val ile yapılmış seçimleri uygulayan temel CNN ayarı."""
    a = Ayar(dengesizlik=secim("dengesizlik", "agirlikli"), cevirme=secim("cevirme", False),
             boyut=secim("boyut", 64))
    hp = secim("hiperparametre")
    if hp:
        a = replace(a, **{k: (tuple(v) if k == "kanallar" else v) for k, v in hp.items()})
    return replace(a, **kw)


def ayar_kimligi(a: Ayar) -> str:
    d = a.sozluk()
    d.pop("not_", None)
    return hashlib.md5(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]


# ---------------------------------------------------------------- deney çalıştırıcı
_VERI_ONBELLEK = {}


def veri_al(boyut):
    if boyut not in _VERI_ONBELLEK:
        _VERI_ONBELLEK.clear()
        torch.cuda.empty_cache()
        _VERI_ONBELLEK[boyut] = {b: tensor_veri(boyut, b) for b in ("train", "val")}
    return _VERI_ONBELLEK[boyut]


def calistir(etiket: str, a: Ayar, tohumlar=TOHUMLAR) -> dict:
    """Aynı ayarı birkaç tohumla eğitir; val metriklerini ortalama ± std özetler."""
    kayitlar = []
    gecmisler = oku(GECMIS)
    for t in tohumlar:
        at = replace(a, tohum=t)
        kimlik = ayar_kimligi(at)
        model_yolu = MODEL_DIZINI / f"{kimlik}.pt"
        r = egit(at, veri_al(at.boyut))
        MODEL_DIZINI.mkdir(exist_ok=True)
        torch.save({"ayar": at.sozluk(), "durum": r["model"].state_dict()}, model_yolu)
        gecmisler[kimlik] = r["gecmis"]
        kayitlar.append({
            "tohum": t, "kimlik": kimlik, "model_yolu": str(model_yolu.relative_to(KOK)),
            "parametre": r["parametre"], "en_iyi_epoch": r["en_iyi_epoch"],
            "epoch_sayisi": r["epoch_sayisi"], "egitim_suresi_s": r["egitim_suresi_s"],
            "epoch_basi_s": r["epoch_basi_s"], "val": r["val"],
        })
        print(f"  [{etiket}] tohum={t} val MCC={r['val']['mcc']:.4f} F1={r['val']['f1']:.4f} "
              f"AUC={r['val']['roc_auc']:.4f} epoch={r['epoch_sayisi']} süre={r['egitim_suresi_s']:.0f}s",
              flush=True)
    GECMIS.parent.mkdir(exist_ok=True)
    GECMIS.write_text(json.dumps(_jsonla(gecmisler)), encoding="utf-8")
    ozet = ozetle([k["val"] for k in kayitlar], OZET_ANAHTAR)
    ozet.update(ozetle(kayitlar, ["egitim_suresi_s", "epoch_basi_s", "epoch_sayisi"]))
    a_kayit = a.sozluk()
    a_kayit.pop("tohum")
    return {"etiket": etiket, "ayar": a_kayit, "parametre": kayitlar[0]["parametre"],
            "tohumlar": kayitlar, "ozet": ozet}


def dummy_sonuc(boyut=64) -> dict:
    """En sık sınıf: her görüntüye eğitimdeki zatürre oranını olasılık olarak verir."""
    _, ytr = yukle(boyut, "train")
    _, yva = yukle(boyut, "val")
    p = np.full(len(yva), ytr.mean())
    m = tum_metrikler(yva, p)
    ozet = {k: {"ort": m[k], "std": 0.0} for k in OZET_ANAHTAR}
    return {"etiket": "Dummy (en sık sınıf)", "parametre": 0, "ozet": ozet, "onsel": float(ytr.mean()),
            "tohumlar": [{"tohum": t, "val": m} for t in TOHUMLAR]}


def en_iyiyi_sec(sonuclar: dict, metrik="mcc", kucuk_tercih=None) -> str:
    """Ortalama val metriği en yüksek olanı seçer. kucuk_tercih: fark 1 std'den
    küçükse tercih edilecek (daha basit/ucuz) adayların sırası."""
    en_iyi = max(sonuclar, key=lambda k: sonuclar[k]["ozet"][metrik]["ort"])
    if kucuk_tercih:
        e = sonuclar[en_iyi]["ozet"][metrik]
        for aday in kucuk_tercih:
            if aday == en_iyi:
                break
            if e["ort"] - sonuclar[aday]["ozet"][metrik]["ort"] < e["std"]:
                return aday
    return en_iyi


def log(s):
    print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)


# ---------------------------------------------------------------- adımlar
def adim_veri():
    rapor = {}
    for boyut in (28, 64, 128):
        r = {}
        for b in ("train", "val", "test"):
            x, y = yukle(boyut, b)
            r[b] = {"n": int(len(y)), "normal": int((y == 0).sum()), "zature": int((y == 1).sum()),
                    "zature_orani": float(y.mean()), "sekil": list(x.shape[1:]), "dtype": str(x.dtype)}
        rapor[str(boyut)] = r
    guncelle(["veri"], {"boyutlar": rapor, "sinif_adlari": SINIF_ADLARI, "lisans": "CC BY 4.0",
                        "kaynak": "MedMNIST v2 / MedMNIST+ PneumoniaMNIST (Kermany vd. 2018)"})
    # Demo örnekleri: testten tohumlu 10 normal + 10 zatürre (yalnız GUI denemesi için)
    x, y = yukle(128, "test")
    rng = np.random.default_rng(2026)
    secilen = np.concatenate([rng.choice(np.where(y == c)[0], 10, replace=False) for c in (0, 1)])
    rng.shuffle(secilen)
    from PIL import Image
    dz = KOK / "demo_ornekler"
    dz.mkdir(exist_ok=True)
    with open(dz / "etiketler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "test_indeksi", "etiket", "sinif"])
        for j, i in enumerate(secilen):
            ad = f"demo_{j + 1:02d}.png"
            Image.fromarray(x[i]).save(dz / ad)
            w.writerow([ad, int(i), int(y[i]), SINIF_ADLARI[y[i]]])
    log(json.dumps(rapor, indent=1))


def adim_dengesizlik():
    s = {}
    for yontem in ("yok", "agirlikli", "ornekleme"):
        log(f"dengesizlik={yontem}")
        s[yontem] = calistir(f"CNN64 {yontem}", Ayar(boyut=64, dengesizlik=yontem, cevirme=False))
        guncelle(["deneyler", "dengesizlik", yontem], s[yontem])
    sec = en_iyiyi_sec(s)
    guncelle(["secimler", "dengesizlik"], sec)
    log(f"seçilen dengesizlik yöntemi: {sec}")


def adim_cevirme():
    d = oku()["deneyler"]["dengesizlik"][secim("dengesizlik")]
    s = {"cevirmesiz": d}
    log("cevirme=True")
    s["cevirmeli"] = calistir("CNN64 çevirmeli", temel_ayar(boyut=64, cevirme=True))
    guncelle(["deneyler", "cevirme"], s)
    sec = en_iyiyi_sec(s, kucuk_tercih=["cevirmesiz"])  # fark std içindeyse anatomik olarak doğru olan
    guncelle(["secimler", "cevirme"], sec == "cevirmeli")
    log(f"çevirme seçimi: {sec}")


def adim_cozunurluk():
    s = {}
    for boyut in (28, 64, 128):
        log(f"boyut={boyut}")
        s[str(boyut)] = calistir(f"CNN{boyut}", temel_ayar(boyut=boyut))
        guncelle(["deneyler", "cozunurluk", str(boyut)], s[str(boyut)])
    sec = en_iyiyi_sec(s, kucuk_tercih=["28", "64"])
    guncelle(["secimler", "boyut"], int(sec))
    log(f"seçilen boyut: {sec}")


def adim_modeller():
    boyut = secim("boyut")
    s = {"dummy": dummy_sonuc(boyut)}
    guncelle(["deneyler", "modeller", "dummy"], s["dummy"])
    adaylar = {
        "lr": temel_ayar(model="lr", artirma=False, dropout=0.0, cevirme=False),
        "mlp": temel_ayar(model="mlp", artirma=False, cevirme=False),
        "cnn_artirmasiz": temel_ayar(artirma=False),
        "cnn_artirmali": temel_ayar(),
    }
    for ad, a in adaylar.items():
        log(f"model={ad}")
        s[ad] = calistir(ad, a)
        guncelle(["deneyler", "modeller", ad], s[ad])


def adim_optuna(sure_dk: float = 50):
    import optuna
    boyut = secim("boyut")
    veri = veri_al(boyut)

    def amac(deneme):
        taban = deneme.suggest_categorical("taban_kanal", [16, 24, 32, 48])
        a = temel_ayar(
            lr=deneme.suggest_float("lr", 1e-4, 3e-3, log=True),
            wd=deneme.suggest_float("wd", 1e-5, 1e-2, log=True),
            dropout=deneme.suggest_float("dropout", 0.0, 0.5),
            batch=deneme.suggest_categorical("batch", [32, 64, 128]),
            kanallar=(taban, taban * 2, taban * 4, taban * 8),
            aci=deneme.suggest_float("aci", 0.0, 15.0),
            tohum=100 + deneme.number,  # ana tohumlardan (0,1,2) farklı
        )
        r = egit(a, veri)
        deneme.set_user_attr("val_mcc", r["val"]["mcc"])
        deneme.set_user_attr("val_auc", r["val"]["roc_auc"])
        deneme.set_user_attr("sure_s", r["egitim_suresi_s"])
        return r["val"]["mcc"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    calisma = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    t0 = time.time()
    calisma.optimize(amac, timeout=sure_dk * 60,
                     callbacks=[lambda st, tr: log(f"deneme {tr.number}: MCC={tr.value:.4f} {tr.params}")])
    en = calisma.best_trial
    p = dict(en.params)
    taban = p.pop("taban_kanal")
    p["kanallar"] = [taban, taban * 2, taban * 4, taban * 8]
    guncelle(["deneyler", "optuna"], {
        "amac": "val MCC (eşik 0,5), tek tohum", "deneme_sayisi": len(calisma.trials),
        "sure_dk": (time.time() - t0) / 60, "en_iyi_deger": en.value, "en_iyi_parametreler": p,
        "denemeler": [{"no": t.number, "deger": t.value, "parametreler": t.params, **t.user_attrs}
                      for t in calisma.trials if t.value is not None],
    })
    log(f"Optuna en iyi: {en.value:.4f} {p}")


def adim_hp_dogrula():
    """Optuna'nın en iyisini 3 tohumla yeniden eğitir; varsayılanı geçerse benimser."""
    oz = oku()
    p = oz["deneyler"]["optuna"]["en_iyi_parametreler"]
    # Aynı ayar/tohumlar modeller adımında yeniden eğitildi ve model dosyaları güncellendi;
    # dosyalarla tutarlı olan en son kayıt kullanılır.
    varsayilan = oz["deneyler"]["modeller"]["cnn_artirmali"]
    log("Optuna en iyisi 3 tohumla")
    a = temel_ayar(**{k: (tuple(v) if k == "kanallar" else v) for k, v in p.items()})
    r = calistir("CNN optuna", a)
    guncelle(["deneyler", "hp_dogrulama"], {"varsayilan": varsayilan, "optuna": r})
    sec = en_iyiyi_sec({"varsayilan": varsayilan, "optuna": r}, kucuk_tercih=["varsayilan"])
    guncelle(["secimler", "hiperparametre"], p if sec == "optuna" else None)
    log(f"hiperparametre seçimi: {sec}")


def final_kurulum() -> dict:
    """Son seçimlerle eğitilmiş 3 tohumluk çalıştırma kaydı (val'de)."""
    oz = oku()
    if secim("hiperparametre"):
        return oz["deneyler"]["hp_dogrulama"]["optuna"]
    return oz["deneyler"]["modeller"]["cnn_artirmali"]  # model dosyalarıyla tutarlı son kayıt


def model_yukle(yol):
    k = torch.load(KOK / yol, map_location=CIHAZ, weights_only=False)
    a = k["ayar"]
    m = model_olustur(a["model"], a["boyut"], kanallar=tuple(a["kanallar"]), dropout=a["dropout"])
    m.load_state_dict(k["durum"])
    return m.to(CIHAZ).eval(), a


def adim_esik():
    """Varsayılan 0,5 ile val'de MCC'yi en üst yapan eşik (eşik YALNIZ val'de seçilir)."""
    kur = final_kurulum()
    xva, yva = veri_al(kur["ayar"]["boyut"])["val"]
    y = yva.cpu().numpy()
    kayit = []
    for t in kur["tohumlar"]:
        m, _ = model_yukle(t["model_yolu"])
        p = olasilik(m, xva)
        e = en_iyi_esik(y, p, "mcc")
        kayit.append({"tohum": t["tohum"], "model_yolu": t["model_yolu"], "esik": e,
                      "val_05": tum_metrikler(y, p, 0.5), "val_esik": tum_metrikler(y, p, e)})
    ozet = {"esik": ozetle(kayit, ["esik"])["esik"],
            "val_05": ozetle([k["val_05"] for k in kayit], OZET_ANAHTAR),
            "val_esik": ozetle([k["val_esik"] for k in kayit], OZET_ANAHTAR)}
    guncelle(["deneyler", "esik"], {"tohumlar": kayit, "ozet": ozet})
    # Ana (GUI) model: val MCC'si (eşik 0,5) en yüksek tohum; eşiği kendi val eşiği
    ana = max(kayit, key=lambda k: k["val_05"]["mcc"])
    guncelle(["secimler", "ana_model"], {"model_yolu": ana["model_yolu"], "tohum": ana["tohum"],
                                         "esik": ana["esik"]})
    k = torch.load(KOK / ana["model_yolu"], map_location="cpu", weights_only=False)
    k["esik"] = ana["esik"]
    torch.save(k, MODEL_DIZINI / "gui_model.pt")  # app.py bunu yükler
    log(f"eşikler: {[k['esik'] for k in kayit]}; ana model tohum={ana['tohum']} eşik={ana['esik']}")


def adim_final(zorla=False):
    bayrak = KOK / "results" / "FINAL_TEST_YAPILDI"
    if bayrak.exists() and not zorla:
        raise SystemExit("Test değerlendirmesi zaten yapıldı (tek sefer kuralı). Bayrak: " + str(bayrak))
    oz = oku()
    kur = final_kurulum()
    esikler = {k["model_yolu"]: k["esik"] for k in oz["deneyler"]["esik"]["tohumlar"]}
    boyut = kur["ayar"]["boyut"]
    x, y = yukle(boyut, "test")
    from .veri import onisle_toplu
    xte = torch.from_numpy(onisle_toplu(x, boyut)).to(CIHAZ)
    bayrak.parent.mkdir(exist_ok=True)
    bayrak.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
    tohum_kayit = []
    for t in kur["tohumlar"]:
        m, _ = model_yukle(t["model_yolu"])
        p = olasilik(m, xte)
        e = esikler[t["model_yolu"]]
        tohum_kayit.append({"tohum": t["tohum"], "esik": e, "test_05": tum_metrikler(y, p, 0.5),
                            "test_esik": tum_metrikler(y, p, e)})
    ana = secim("ana_model")
    m, a = model_yukle(ana["model_yolu"])
    p = olasilik(m, xte)
    np.save(KOK / "results" / "test_olasiliklari.npy", p)
    _, ytr = yukle(boyut, "train")
    dummy = tum_metrikler(y, np.full(len(y), ytr.mean()))
    sonuc = {
        "tarih": time.strftime("%Y-%m-%d %H:%M:%S"),
        "kurulum": kur["ayar"], "etiket": kur["etiket"], "n_test": int(len(y)),
        "test_zature_orani": float(y.mean()),
        "tohumlar": tohum_kayit,
        "ozet_05": ozetle([k["test_05"] for k in tohum_kayit], OZET_ANAHTAR),
        "ozet_esik": ozetle([k["test_esik"] for k in tohum_kayit], OZET_ANAHTAR),
        "ana_model": {"tohum": ana["tohum"], "model_yolu": ana["model_yolu"], "esik": ana["esik"],
                      "test_05": tum_metrikler(y, p, 0.5),
                      "test_esik": tum_metrikler(y, p, ana["esik"]),
                      "ga_05": bootstrap_ga(y, p, 0.5), "ga_esik": bootstrap_ga(y, p, ana["esik"]),
                      "egriler": egriler(y, p)},
        "dummy_referans": dummy,
    }
    guncelle(["final"], sonuc)
    log(json.dumps(_jsonla({"05": sonuc["ana_model"]["test_05"], "esik": sonuc["ana_model"]["test_esik"],
                            "ga": sonuc["ana_model"]["ga_esik"]}), ensure_ascii=False, indent=1))


ADIMLAR = {"veri": adim_veri, "dengesizlik": adim_dengesizlik, "cevirme": adim_cevirme,
           "cozunurluk": adim_cozunurluk, "modeller": adim_modeller, "optuna": adim_optuna,
           "hp_dogrula": adim_hp_dogrula, "esik": adim_esik}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adim", choices=list(ADIMLAR))
    ap.add_argument("--final", action="store_true", help="Resmi test kümesinde tek değerlendirme")
    ap.add_argument("--zorla", action="store_true")
    ap.add_argument("--sure_dk", type=float, default=50)
    g = ap.parse_args()
    if g.final:
        adim_final(g.zorla)
    elif g.adim == "optuna":
        adim_optuna(g.sure_dk)
    else:
        ADIMLAR[g.adim]()
