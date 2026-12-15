"""Poster grafikleri: 300 dpi, Türkçe etiketler, ondalık virgül. Tüm sayılar results.json'dan.

Kullanım: python -m src.grafikler            (var olan sonuçlarla çizilebilenlerin hepsi)
"""
import json
import sys
sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolunda Türkçe/simge

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter

from .veri import KOK, SINIF_ADLARI, yukle

SEKIL = KOK / "figures"
LACIVERT, YESIL, TURUNCU, GRI = "#3451b8", "#1b8a5a", "#e0892a", "#8a8f98"
METIN = "#1d2330"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "axes.edgecolor": "#9aa0a8", "axes.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": "#4a4f58", "ytick.color": "#4a4f58",
    "text.color": METIN, "axes.labelcolor": METIN, "grid.color": "#e3e6ea", "grid.linewidth": 0.7,
    "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False,
})


def v(x, n=3):
    """Ondalık virgüllü sayı."""
    return f"{x:.{n}f}".replace(".", ",")


def virgul_eksen(ax, eksen="y", n=2):
    # n yalnız geriye dönük uyumluluk için; gereksiz sıfırlar atılır, değer YUVARLANMAZ (0,25 -> "0,25")
    f = FuncFormatter(lambda x, _: f"{x:.4f}".rstrip("0").rstrip(".").replace(".", ",").replace("-", "−"))
    (ax.yaxis if eksen == "y" else ax.xaxis).set_major_formatter(f)


def kaydet(fig, ad):
    SEKIL.mkdir(exist_ok=True)
    fig.savefig(SEKIL / f"{ad}.png")
    plt.close(fig)
    print("  ✓", ad)


def oku():
    return json.loads((KOK / "results.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ veri grafikleri
def ornek_rontgenler():
    """Eğitim kümesinden 2 normal + 2 zatürre örneği (128 px), tek satır."""
    x, y = yukle(128, "train")
    rng = np.random.default_rng(7)
    fig, axs = plt.subplots(1, 4, figsize=(8.0, 2.35))
    secilen = [(c, i) for c in (0, 1) for i in rng.choice(np.where(y == c)[0], 2, replace=False)]
    for ax, (c, i) in zip(axs, secilen):
        ax.imshow(x[i], cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(SINIF_ADLARI[c], fontsize=13, color=[LACIVERT, YESIL][c], weight="bold")
    fig.subplots_adjust(wspace=0.04)
    kaydet(fig, "ornek_rontgenler")


def sinif_dagilimi(r):
    d = r["veri"]["boyutlar"]["28"]
    bolmeler = [("train", "Eğitim"), ("val", "Doğrulama"), ("test", "Test")]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    xs = np.arange(3)
    w = 0.38
    for k, (anahtar, renk, ad) in enumerate([("normal", LACIVERT, "Normal"), ("zature", YESIL, "Zatürre")]):
        deg = [d[b][anahtar] for b, _ in bolmeler]
        bar = ax.bar(xs + (k - 0.5) * (w + 0.02), deg, w, color=renk, label=ad)
        for b_, dd, (bk, _) in zip(bar, deg, bolmeler):
            ax.text(b_.get_x() + b_.get_width() / 2, dd + 40, f"{dd}\n(%{v(100 * dd / d[bk]['n'], 1)})",
                    ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xs, [f"{a}\n(n={d[b]['n']})" for b, a in bolmeler])
    ax.set_ylabel("Görüntü sayısı")
    ax.set_ylim(0, max(d["train"]["zature"], 1) * 1.25)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right")
    kaydet(fig, "sinif_dagilimi")


def mimari(r):
    """CNN mimari şeması (son seçilen kanallar ve boyutla)."""
    from .deneyler import final_kurulum
    a = final_kurulum()["ayar"]
    k, b = a["kanallar"], a["boyut"]
    fig, ax = plt.subplots(figsize=(8.6, 2.0))
    ax.set_xlim(-1.5, 101.5), ax.set_ylim(-1, 26), ax.axis("off")
    kutular = [("Girdi", f"1×{b}×{b}", "#e8ecf7", LACIVERT)]
    s = b
    for kk in k:
        s //= 2
        kutular.append((f"Conv{kk}", f"{kk}×{s}×{s}", "#dfe5f6", LACIVERT))
    kutular += [("GAP", f"{k[-1]}", "#e3f2ea", YESIL), ("Dropout", v(a["dropout"], 2), "#e3f2ea", YESIL),
                ("Çıkış", "2 (softmax)", "#e3f2ea", YESIL)]
    n = len(kutular)
    gen, bosluk = 11.2, (100 - 11.2 * n) / (n - 1)
    for i, (ad, alt, dolgu, cizgi) in enumerate(kutular):
        x0 = i * (gen + bosluk)
        yuk = 16 if ad.startswith("Conv") or ad == "Girdi" else 11
        y0 = 15 - yuk / 2
        ax.add_patch(FancyBboxPatch((x0, y0), gen, yuk, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc=dolgu, ec=cizgi, lw=1.4))
        ax.text(x0 + gen / 2, 15 + 1.8, ad, ha="center", va="center", fontsize=8.6, weight="bold", color=cizgi)
        ax.text(x0 + gen / 2, 15 - 2.4, alt, ha="center", va="center", fontsize=7.4)
        if i < n - 1:
            ax.annotate("", xy=(x0 + gen + bosluk - 0.3, 15), xytext=(x0 + gen + 0.4, 15),
                        arrowprops=dict(arrowstyle="-|>", color="#5a606b", lw=1.1))
    ax.text(50, 0.5, "Her Conv bloğu: [Conv3×3 → BatchNorm → ReLU] × 2 → MaxPool 2×2",
            ha="center", fontsize=9, color="#4a4f58")
    kaydet(fig, "mimari")


# ------------------------------------------------------------------ deney grafikleri
def cozunurluk(r):
    d = r["deneyler"]["cozunurluk"]
    boyutlar = [b for b in ("28", "64", "128") if b in d]
    xs = np.arange(len(boyutlar))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1.25, 1]})
    for k, (m, renk, ad, isaret) in enumerate([("mcc", LACIVERT, "MCC", "o"), ("f1", YESIL, "F1", "s")]):
        ort = [d[b]["ozet"][m]["ort"] for b in boyutlar]
        std = [d[b]["ozet"][m]["std"] for b in boyutlar]
        a1.errorbar(xs, ort, yerr=std, color=renk, marker=isaret, ms=7, lw=2, capsize=4, label=ad)
        a1.text(xs[-1] + 0.12, ort[-1], ad, color=METIN, va="center", fontsize=10)
    a1.set_xticks(xs, [f"{b}×{b}" for b in boyutlar])
    a1.set_xlim(-0.3, len(boyutlar) - 0.45)
    a1.set_ylabel("Doğrulama skoru")
    a1.grid(axis="y"), virgul_eksen(a1)
    sure = [d[b]["ozet"]["egitim_suresi_s"]["ort"] for b in boyutlar]
    sstd = [d[b]["ozet"]["egitim_suresi_s"]["std"] for b in boyutlar]
    bar = a2.bar(xs, sure, 0.55, yerr=sstd, color=GRI, capsize=3, error_kw={"lw": 1})
    for bb, s, sd in zip(bar, sure, sstd):
        a2.text(bb.get_x() + bb.get_width() / 2, s + sd + max(sure) * 0.03, f"{s:.0f} s", ha="center",
                fontsize=9)
    a2.set_xticks(xs, [f"{b}×{b}" for b in boyutlar])
    a2.set_ylabel("Eğitim süresi (s)")
    a2.set_ylim(0, max(sure) * 1.3)
    a2.grid(axis="y")
    a1.set_axisbelow(True), a2.set_axisbelow(True)
    fig.tight_layout(w_pad=2.5)
    kaydet(fig, "cozunurluk")


MODEL_ADLARI = {"dummy": "Dummy", "lr": "Lojistik\nregresyon", "mlp": "MLP",
                "cnn_artirmasiz": "CNN\n(artırmasız)", "cnn_artirmali": "CNN\n(artırmalı)"}


def model_karsilastirma(r):
    d = r["deneyler"]["modeller"]
    adlar = [k for k in MODEL_ADLARI if k in d]
    xs = np.arange(len(adlar))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    for k, (m, renk, ad) in enumerate([("f1", YESIL, "F1"), ("mcc", LACIVERT, "MCC")]):
        ort = [d[a]["ozet"][m]["ort"] for a in adlar]
        std = [d[a]["ozet"][m]["std"] for a in adlar]
        bar = ax.bar(xs + (k - 0.5) * (w + 0.03), ort, w, yerr=std, color=renk, label=ad, capsize=3,
                     error_kw={"lw": 1})
        for bb, o, sd in zip(bar, ort, std):
            ax.text(bb.get_x() + bb.get_width() / 2, max(o, 0) + sd + 0.02, v(o, 2), ha="center", fontsize=8.5)
    ax.set_xticks(xs, [MODEL_ADLARI[a] for a in adlar])
    ax.set_ylabel("Doğrulama skoru (eşik 0,5)")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y"), ax.set_axisbelow(True), virgul_eksen(ax, n=1)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    kaydet(fig, "model_karsilastirma")


def esik_egrisi(r):
    """Val'de eşiğe göre MCC/F1 (ana model). Eşik val'de seçildi."""
    from .deneyler import model_yukle, veri_al
    from .egitim import olasilik
    from .metrikler import tum_metrikler
    ana = r["secimler"]["ana_model"]
    m, a = model_yukle(ana["model_yolu"])
    xva, yva = veri_al(a["boyut"])["val"]
    p, y = olasilik(m, xva), yva.cpu().numpy()
    ts = np.round(np.arange(0.05, 0.951, 0.01), 2)
    mcc = [tum_metrikler(y, p, t)["mcc"] for t in ts]
    f1 = [tum_metrikler(y, p, t)["f1"] for t in ts]
    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    ax.plot(ts, mcc, color=LACIVERT, lw=2, label="MCC")
    ax.plot(ts, f1, color=YESIL, lw=2, label="F1")
    ax.axvline(0.5, color=GRI, ls="--", lw=1.2)
    if abs(ana["esik"] - 0.5) < 1e-9:
        ax.text(0.51, 0.81, "0,5 = val'de seçilen eşik", color=METIN, fontsize=9)
    else:
        ax.axvline(ana["esik"], color=TURUNCU, ls="-", lw=1.6)
        ax.text(0.51, 0.81, "0,5", color=METIN, fontsize=9)
        ax.text(ana["esik"] + 0.01, 0.79, f"seçilen {v(ana['esik'], 2)}", color=METIN, fontsize=9)
    ax.set_xlabel("Karar eşiği (zatürre olasılığı)")
    ax.set_ylabel("Doğrulama skoru")
    ax.set_ylim(0.78, 1.0)
    ax.grid(), virgul_eksen(ax), virgul_eksen(ax, "x", 1)
    ax.legend(loc="lower left", ncol=2)
    kaydet(fig, "esik_egrisi")


def kayip_egrisi(r):
    g = json.loads((KOK / "results" / "gecmis.json").read_text(encoding="utf-8"))
    ana = r["secimler"]["ana_model"]
    kimlik = ana["model_yolu"].split("/")[-1].split("\\")[-1].replace(".pt", "")
    h = g[kimlik]
    ep = np.arange(1, len(h["egitim_kaybi"]) + 1)
    en_iyi = int(np.argmin(h["val_kaybi"])) + 1
    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    ax.plot(ep, h["egitim_kaybi"], color=LACIVERT, lw=2, label="Eğitim kaybı")
    ax.plot(ep, h["val_kaybi"], color=YESIL, lw=2, label="Doğrulama kaybı")
    ax.axvline(en_iyi, color=GRI, ls="--", lw=1.2)
    ax.text(en_iyi - 0.6, ax.get_ylim()[1] * 0.55, f"en iyi epoch: {en_iyi}", fontsize=9, ha="right")
    ax.set_xlabel("Epoch"), ax.set_ylabel("Çapraz entropi")
    ax.grid(), virgul_eksen(ax)
    ax.legend(loc="upper center")
    kaydet(fig, "kayip_egrisi")


# ------------------------------------------------------------------ test grafikleri (yalnız --final sonrası)
def karisiklik(r):
    f = r["final"]["ana_model"]
    paneller = [("test_05", "Eşik 0,5"), ("test_esik", f"Eşik {v(f['esik'], 2)} (val'de seçilen)")]
    if abs(f["esik"] - 0.5) < 1e-9:  # val'de seçilen eşik varsayılanla aynıysa tek panel yeter
        paneller = [("test_esik", "Eşik 0,50 (val'de seçilen = varsayılan)")]
    fig, axs = plt.subplots(1, len(paneller), figsize=(3.6 * len(paneller), 3.3), squeeze=False)
    axs = axs[0]
    for ax, (anahtar, baslik) in zip(axs, paneller):
        cm = np.array(f[anahtar]["karisiklik"])
        oran = cm / cm.sum(1, keepdims=True)
        ax.imshow(oran, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n(%{v(100 * oran[i, j], 1)})", ha="center", va="center",
                        fontsize=11, color="white" if oran[i, j] > 0.55 else METIN)
        ax.set_xticks([0, 1], SINIF_ADLARI), ax.set_yticks([0, 1], SINIF_ADLARI)
        ax.set_xlabel("Tahmin"), ax.set_ylabel("Gerçek")
        ax.set_title(baslik, fontsize=11)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout(w_pad=3)
    kaydet(fig, "karisiklik")


def roc_pr(r):
    f = r["final"]["ana_model"]
    e = f["egriler"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.3))
    a1.plot(e["roc"]["fpr"], e["roc"]["tpr"], color=LACIVERT, lw=2)
    a1.plot([0, 1], [0, 1], color=GRI, ls="--", lw=1)
    a1.set_xlabel("1 − Özgüllük"), a1.set_ylabel("Duyarlılık")
    a1.set_title(f"ROC (AUC = {v(f['test_esik']['roc_auc'])})", fontsize=11)
    a2.plot(e["pr"]["recall"], e["pr"]["precision"], color=YESIL, lw=2)
    on = r["final"]["test_zature_orani"]
    a2.axhline(on, color=GRI, ls="--", lw=1)
    a2.text(0.02, on + 0.015, f"şans düzeyi ({v(on, 2)})", fontsize=8.5, color="#4a4f58")
    a2.set_xlabel("Duyarlılık (recall)"), a2.set_ylabel("Kesinlik (precision)")
    a2.set_title(f"PR (AP = {v(f['test_esik']['pr_auc'])})", fontsize=11)
    a2.set_ylim(min(on - 0.05, 0.55), 1.02)
    for ax in (a1, a2):
        ax.grid(), virgul_eksen(ax, n=1), virgul_eksen(ax, "x", 1)
    fig.tight_layout(w_pad=2.5)
    kaydet(fig, "roc_pr")


def kalibrasyon(r):
    f = r["final"]["ana_model"]
    k = f["egriler"]["kalibrasyon"]
    p = np.load(KOK / "results" / "test_olasiliklari.npy")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(4.4, 4.4), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    a1.plot([0, 1], [0, 1], color=GRI, ls="--", lw=1, label="Mükemmel kalibrasyon")
    a1.plot(k["tahmin"], k["gercek"], color=LACIVERT, marker="o", ms=7, lw=2, label="Model")
    a1.set_ylabel("Gerçek zatürre oranı")
    a1.set_title(f"Güvenilirlik diyagramı (Brier = {v(f['test_esik']['brier'])})", fontsize=11)
    a1.legend(loc="upper left"), a1.grid(), virgul_eksen(a1, n=1)
    a2.hist(p, bins=20, range=(0, 1), color=GRI, edgecolor="white", linewidth=1.5)
    a2.set_xlabel("Tahmin edilen zatürre olasılığı"), a2.set_ylabel("Adet")
    virgul_eksen(a2, "x", 1)
    fig.tight_layout(h_pad=0.6)
    kaydet(fig, "kalibrasyon")


def gradcam_ornekleri(r):
    """Test kümesinden doğru ve yanlış tahmin örnekleri (yalnız --final sonrası, görselleştirme)."""
    import torch
    from .deneyler import model_yukle
    from .egitim import CIHAZ
    from .gradcam import bindir, grad_cam
    from .veri import normalize
    f = r["final"]["ana_model"]
    m, a = model_yukle(f["model_yolu"])
    x, y = yukle(a["boyut"], "test")
    p = np.load(KOK / "results" / "test_olasiliklari.npy")
    yhat = (p >= f["esik"]).astype(int)
    rng = np.random.default_rng(3)
    gruplar = [("Doğru: Normal", (y == 0) & (yhat == 0)), ("Doğru: Zatürre", (y == 1) & (yhat == 1)),
               ("Yanlış: Normal→Zatürre", (y == 0) & (yhat == 1)), ("Yanlış: Zatürre→Normal", (y == 1) & (yhat == 0))]
    fig, axs = plt.subplots(2, 4, figsize=(8.4, 4.7))
    for j, (ad, maske) in enumerate(gruplar):
        idx = np.where(maske)[0]
        if len(idx) == 0:
            axs[0, j].axis("off"), axs[1, j].axis("off")
            continue
        i = rng.choice(idx)
        xt = torch.from_numpy(normalize(x[i])[None]).to(CIHAZ)
        cam, _ = grad_cam(m, xt)
        axs[0, j].imshow(x[i], cmap="gray")
        axs[1, j].imshow(bindir(x[i], cam))
        axs[0, j].set_title(f"{ad}\np(zatürre)={v(p[i], 2)}", fontsize=9,
                            color=YESIL if ad.startswith("Doğru") else "#b03a2e")
        for ax in axs[:, j]:
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
    axs[0, 0].set_ylabel("Röntgen"), axs[1, 0].set_ylabel("Grad-CAM")
    fig.tight_layout(w_pad=0.4, h_pad=0.4)
    kaydet(fig, "gradcam")


def hepsi():
    r = oku()
    islemler = [("ornek_rontgenler", lambda: ornek_rontgenler()), ("sinif_dagilimi", lambda: sinif_dagilimi(r)),
                ("mimari", lambda: mimari(r)), ("cozunurluk", lambda: cozunurluk(r)),
                ("model_karsilastirma", lambda: model_karsilastirma(r)), ("esik_egrisi", lambda: esik_egrisi(r)),
                ("kayip_egrisi", lambda: kayip_egrisi(r)), ("karisiklik", lambda: karisiklik(r)),
                ("roc_pr", lambda: roc_pr(r)), ("kalibrasyon", lambda: kalibrasyon(r)),
                ("gradcam", lambda: gradcam_ornekleri(r))]
    for ad, fn in islemler:
        try:
            fn()
        except KeyError as e:
            print(f"  – {ad}: veri yok ({e}), atlandı")


if __name__ == "__main__":
    hepsi()
