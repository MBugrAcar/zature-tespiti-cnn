"""İkili sınıflandırma metrikleri, eşik seçimi, kalibrasyon ve bootstrap GA."""
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, matthews_corrcoef, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)


def tum_metrikler(y, p, esik: float = 0.5) -> dict:
    """y: 0/1 gerçek, p: zatürre (sınıf 1) olasılığı. Pozitif sınıf = zatürre."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    yhat = (p >= esik).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    tek_sinif = len(np.unique(y)) < 2
    return {
        "esik": float(esik),
        "dogruluk": accuracy_score(y, yhat),
        "dengeli_dogruluk": balanced_accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),  # duyarlılık
        "ozgulluk": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": f1_score(y, yhat, zero_division=0),
        "mcc": matthews_corrcoef(y, yhat),
        "roc_auc": float("nan") if tek_sinif else roc_auc_score(y, p),
        "pr_auc": float("nan") if tek_sinif else average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "karisiklik": [[int(tn), int(fp)], [int(fn), int(tp)]],  # satır: gerçek, sütun: tahmin
    }


def en_iyi_esik(y, p, metrik: str = "mcc") -> float:
    """Eşiği YALNIZCA verilen (val) kümede, metriği en üst yapacak şekilde seçer."""
    y = np.asarray(y).astype(int)
    adaylar = np.round(np.arange(0.05, 0.951, 0.01), 2)
    fn = matthews_corrcoef if metrik == "mcc" else (lambda a, b: f1_score(a, b, zero_division=0))
    skorlar = [fn(y, (p >= t).astype(int)) for t in adaylar]
    # Eşitlikte 0,5'e en yakın eşik (gereksiz kaydırmayı önlemek için)
    en_iyi = max(skorlar)
    esitler = [t for t, s in zip(adaylar, skorlar) if s >= en_iyi - 1e-12]
    return float(min(esitler, key=lambda t: abs(t - 0.5)))


def bootstrap_ga(y, p, esik: float, n: int = 2000, tohum: int = 0, alfa: float = 0.05) -> dict:
    """Örnekleri yerine koyarak yeniden örnekleyip %95 yüzdelik güven aralığı."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    rng = np.random.default_rng(tohum)
    kayit = {k: [] for k in ("f1", "mcc", "roc_auc", "pr_auc", "dengeli_dogruluk")}
    N = len(y)
    for _ in range(n):
        i = rng.integers(0, N, N)
        yy, pp = y[i], p[i]
        if len(np.unique(yy)) < 2:
            continue
        yh = (pp >= esik).astype(int)
        kayit["f1"].append(f1_score(yy, yh, zero_division=0))
        kayit["mcc"].append(matthews_corrcoef(yy, yh))
        kayit["roc_auc"].append(roc_auc_score(yy, pp))
        kayit["pr_auc"].append(average_precision_score(yy, pp))
        kayit["dengeli_dogruluk"].append(balanced_accuracy_score(yy, yh))
    return {k: [float(np.quantile(v, alfa / 2)), float(np.quantile(v, 1 - alfa / 2))]
            for k, v in kayit.items()}


def egriler(y, p, n_kutu: int = 10) -> dict:
    """ROC, PR ve kalibrasyon eğrileri (grafikler için)."""
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    gercek_oran, tahmin_ort = calibration_curve(y, p, n_bins=n_kutu, strategy="uniform")
    return {
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr": {"precision": prec.tolist(), "recall": rec.tolist()},
        "kalibrasyon": {"tahmin": tahmin_ort.tolist(), "gercek": gercek_oran.tolist()},
    }


def ozetle(liste: list[dict], anahtarlar=None) -> dict:
    """Tohumlar arası ortalama ± std (örneklem std, ddof=1)."""
    anahtarlar = anahtarlar or [k for k, v in liste[0].items() if isinstance(v, (int, float))]
    out = {}
    for k in anahtarlar:
        v = np.array([d[k] for d in liste], dtype=float)
        out[k] = {"ort": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
    return out
