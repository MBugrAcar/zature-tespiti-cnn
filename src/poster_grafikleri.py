"""Postere özel grafikler: sütun genişliğinde (≈4,3 inç) çizilir, böylece posterde yazılar ~14-17 pt basılır.

Rapor grafikleri (figures/*.png) ayrı kalır; bunlar figures/poster/ altına yazılır.
Kullanım: python -m src.poster_grafikleri
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from .grafikler import GRI, LACIVERT, METIN, YESIL, v, virgul_eksen
from .veri import KOK, SINIF_ADLARI, yukle

sys.stdout.reconfigure(encoding="utf-8")
HEDEF = KOK / "figures" / "poster"
G = 4.3  # posterdeki sütun içeriği genişliği (inç)
plt.rcParams.update({"font.size": 16, "axes.labelsize": 16, "axes.titlesize": 16,
                     "xtick.labelsize": 14.5, "ytick.labelsize": 14.5, "legend.fontsize": 15,
                     "lines.linewidth": 2.6, "lines.markersize": 9})


def kaydet(fig, ad):
    HEDEF.mkdir(parents=True, exist_ok=True)
    fig.savefig(HEDEF / f"{ad}.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("  ✓ poster/", ad)


def ornek():
    x, y = yukle(128, "train")
    rng = np.random.default_rng(7)
    secilen = [(c, i) for c in (0, 1) for i in rng.choice(np.where(y == c)[0], 2, replace=False)]
    fig, axs = plt.subplots(1, 4, figsize=(G, 1.4))
    for ax, (c, i) in zip(axs, secilen):
        ax.imshow(x[i], cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(SINIF_ADLARI[c], color=[LACIVERT, YESIL][c], weight="bold", fontsize=15, pad=4)
    fig.subplots_adjust(wspace=0.05)
    kaydet(fig, "ornek")


def mimari(a):
    k, b = a["kanallar"], a["boyut"]
    kutular = [("Girdi", f"1 kanal\n{b}×{b}", LACIVERT)]
    s = b
    for kk in k:
        s //= 2
        kutular.append(("Conv", f"{kk} kanal\n{s}×{s}", LACIVERT))  # kanal sayısı ve çıkış boyutu alt satırda
    kutular += [("GAP", f"{k[-1]}", YESIL), ("Dropout", f"p = {v(a['dropout'], 1)}", YESIL), ("Çıkış", "2 sınıf", YESIL)]
    fig, ax = plt.subplots(figsize=(G, 2.2))
    fig.subplots_adjust(0, 0, 1, 1)  # eksen tüm genişliği kullansın (varsayılan kenar boşluğu kutuları daraltıyordu)
    ax.set_xlim(0, 4), ax.set_ylim(0, 2.4), ax.axis("off")
    w, h = 0.86, 0.82  # kutular arasında ok görünsün diye 0,14 boşluk
    for i, (ad, alt, renk) in enumerate(kutular):
        satir, sutun = divmod(i, 4)
        x0, y0 = sutun + 0.08, 1.45 - satir * 1.12
        dolgu = "#e3e8f7" if renk == LACIVERT else "#e2f1e8"
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=dolgu, ec=renk, lw=1.8))
        ax.text(x0 + w / 2, y0 + h * 0.74, ad, ha="center", va="center", fontsize=12, weight="bold", color=renk)
        ax.text(x0 + w / 2, y0 + h * 0.34, alt, ha="center", va="center", fontsize=11.5, color=METIN,
                linespacing=1.15)
        if sutun < 3:
            ax.annotate("", xy=(x0 + w + 0.135, y0 + h / 2), xytext=(x0 + w + 0.01, y0 + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color="#5a606b", lw=1.3, mutation_scale=12))
    # 1. satır sonundan 2. satır başına dönüş oku
    orta = 1.45 - (1.12 - h) / 2  # iki satır arasındaki boşluğun ortası
    ax.plot([3.08 + w / 2, 3.08 + w / 2, 0.08 + w / 2], [1.45, orta, orta], color="#5a606b", lw=1.3)
    ax.annotate("", xy=(0.08 + w / 2, 1.45 - 1.12 + h + 0.005), xytext=(0.08 + w / 2, orta),
                arrowprops=dict(arrowstyle="-|>", color="#5a606b", lw=1.3, mutation_scale=12))
    ax.text(2.0, 0.02, "Conv bloğu: (Conv3×3 → BN → ReLU) × 2 → MaxPool", ha="center", fontsize=12,
            color="#4a4f58")
    kaydet(fig, "mimari")


def cozunurluk(r):
    d = r["deneyler"]["cozunurluk"]
    bl = ["28", "64", "128"]
    xs = np.arange(3)
    ort = [d[b]["ozet"]["mcc"]["ort"] for b in bl]
    std = [d[b]["ozet"]["mcc"]["std"] for b in bl]
    sure = [d[b]["ozet"]["egitim_suresi_s"]["ort"] for b in bl]
    fig, ax = plt.subplots(figsize=(G, 2.6))
    ax.errorbar(xs, ort, yerr=std, color=LACIVERT, marker="o", capsize=5, lw=2.6)
    for x, o, sd, t in zip(xs, ort, std, sure):
        ax.text(x, o - sd - 0.002, f"{v(o, 3)}\n{t:.0f} s", va="top", ha="center", fontsize=13,
                linespacing=1.05)
    ax.set_xticks(xs, [f"{b} px" for b in bl])
    ax.set_xlim(-0.4, 2.4)
    ax.set_ylim(min(ort) - 0.024, max(ort) + 0.01)
    ax.set_ylabel("Doğrulama MCC")
    ax.grid(axis="y"), virgul_eksen(ax)
    kaydet(fig, "cozunurluk")


def test_ozet(r):
    f = r["final"]["ana_model"]
    cm = np.array(f["test_esik"]["karisiklik"])
    oran = cm / cm.sum(1, keepdims=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(G, 2.25), gridspec_kw={"width_ratios": [1, 1.05]})
    a1.imshow(oran, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            a1.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=16, weight="bold",
                    color="white" if oran[i, j] > 0.55 else METIN)
    a1.set_xticks([0, 1], ["N", "Z"]), a1.set_yticks([0, 1], ["N", "Z"])
    a1.set_xlabel("Tahmin"), a1.set_ylabel("Gerçek")
    for s in a1.spines.values():
        s.set_visible(False)
    e = f["egriler"]["roc"]
    a2.plot(e["fpr"], e["tpr"], color=LACIVERT)
    a2.plot([0, 1], [0, 1], color=GRI, ls="--", lw=1.2)
    a2.set_xlabel("1 − Özgüllük"), a2.set_ylabel("Duyarlılık")
    a2.set_xticks([0, 0.5, 1]), a2.set_yticks([0, 0.5, 1])
    a2.text(0.18, 0.1, f"AUC = {v(f['test_esik']['roc_auc'])}", fontsize=13.5)
    virgul_eksen(a2), virgul_eksen(a2, "x")
    a2.grid()
    fig.tight_layout(w_pad=1.2)
    kaydet(fig, "test")


def gradcam(r):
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
    rng = np.random.default_rng(3)  # rapor grafiğiyle aynı örnekler
    gruplar = [("Doğru\nN", (y == 0) & (yhat == 0)), ("Doğru\nZ", (y == 1) & (yhat == 1)),
               ("Yanlış\nN→Z", (y == 0) & (yhat == 1)), ("Yanlış\nZ→N", (y == 1) & (yhat == 0))]
    fig, axs = plt.subplots(2, 4, figsize=(G, 2.72))
    for j, (ad, maske) in enumerate(gruplar):
        i = rng.choice(np.where(maske)[0])
        cam, _ = grad_cam(m, torch.from_numpy(normalize(x[i])[None]).to(CIHAZ))
        axs[0, j].imshow(x[i], cmap="gray")
        axs[1, j].imshow(bindir(x[i], cam))
        axs[0, j].set_title(f"{ad}\n({v(p[i], 2)})", fontsize=12, linespacing=1.05,
                            color=YESIL if ad.startswith("Doğru") else "#b03a2e")
        for ax in axs[:, j]:
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.79, wspace=0.05, hspace=0.03)
    kaydet(fig, "gradcam")


def hepsi():
    r = json.loads((KOK / "results.json").read_text(encoding="utf-8"))
    from .deneyler import final_kurulum
    ornek()
    mimari(final_kurulum()["ayar"])
    cozunurluk(r)
    test_ozet(r)
    gradcam(r)


if __name__ == "__main__":
    hepsi()
