"""Eğitim döngüsü: veri artırma, sınıf dengesizliği, AdamW, LR zamanlayıcı, erken durdurma."""
import copy
import math
import random
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .metrikler import tum_metrikler
from .modeller import model_olustur, parametre_sayisi
from .veri import onisle_toplu, yukle

CIHAZ = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class Ayar:
    model: str = "cnn"            # cnn | mlp | lr
    boyut: int = 64               # 28 | 64 | 128
    kanallar: tuple = (32, 64, 128, 256)
    dropout: float = 0.3
    artirma: bool = True          # yalnız eğitimde
    cevirme: bool = False         # yatay çevirme (deneysel)
    dengesizlik: str = "agirlikli"  # yok | agirlikli | ornekleme
    lr: float = 1e-3
    wd: float = 1e-4
    batch: int = 64
    max_epoch: int = 60
    sabir: int = 12               # erken durdurma sabrı (val kaybı)
    tohum: int = 0
    # Artırma şiddetleri
    aci: float = 10.0             # derece
    oteleme: float = 0.08         # görüntü boyunun oranı
    olcek: float = 0.10
    parlaklik: float = 0.10
    kontrast: float = 0.20
    not_: str = field(default="", compare=False)

    def sozluk(self):
        d = asdict(self)
        d["kanallar"] = list(self.kanallar)
        return d


def tohum_ayarla(t: int):
    random.seed(t)
    np.random.seed(t)
    torch.manual_seed(t)
    torch.cuda.manual_seed_all(t)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def gpu_artir(x: torch.Tensor, a: Ayar) -> torch.Tensor:
    """GPU'da toplu rastgele afin dönüşüm + parlaklık/kontrast (+ isteğe bağlı çevirme).

    x: (B,1,H,W) [-1,1] aralığında. Döndürme ±aci, öteleme ±oteleme, ölçek 1±olcek.
    """
    B = x.shape[0]
    d = x.device
    r = lambda: torch.rand(B, device=d) * 2 - 1  # [-1, 1]
    teta = r() * math.radians(a.aci)
    s = 1 + r() * a.olcek
    tx, ty = r() * a.oteleme * 2, r() * a.oteleme * 2  # affine_grid koordinatı [-1,1] => x2
    cos, sin = torch.cos(teta) / s, torch.sin(teta) / s
    matris = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    izgara = F.affine_grid(matris, x.shape, align_corners=False)
    x = F.grid_sample(x, izgara, mode="bilinear", padding_mode="border", align_corners=False)
    if a.cevirme:
        maske = torch.rand(B, device=d) < 0.5
        x = torch.where(maske[:, None, None, None], x.flip(-1), x)
    # Parlaklık/kontrast [0,1] uzayında
    x01 = (x + 1) / 2
    ort = x01.mean(dim=(1, 2, 3), keepdim=True)
    c = 1 + r()[:, None, None, None] * a.kontrast
    b = r()[:, None, None, None] * a.parlaklik
    x01 = ((x01 - ort) * c + ort + b).clamp(0, 1)
    return x01 * 2 - 1


def tensor_veri(boyut: int, bolme: str):
    x, y = yukle(boyut, bolme)
    return (torch.from_numpy(onisle_toplu(x, boyut)).to(CIHAZ),
            torch.from_numpy(y).to(CIHAZ))


@torch.no_grad()
def olasilik(model, x: torch.Tensor, batch: int = 256) -> np.ndarray:
    """Zatürre (sınıf 1) olasılıkları."""
    model.eval()
    cikti = []
    for i in range(0, len(x), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=CIHAZ.type == "cuda"):
            z = model(x[i:i + batch])
        cikti.append(torch.softmax(z.float(), 1)[:, 1])
    return torch.cat(cikti).cpu().numpy()


def egit(a: Ayar, veri=None, ayrintili: bool = False) -> dict:
    """Bir modeli train'de eğitir, val kaybına göre en iyi ağırlıkları seçer.

    Test kümesi bu fonksiyonda KULLANILMAZ.
    """
    tohum_ayarla(a.tohum)
    if veri is None:
        veri = {b: tensor_veri(a.boyut, b) for b in ("train", "val")}
    xtr, ytr = veri["train"]
    xva, yva = veri["val"]

    model = model_olustur(a.model, a.boyut, kanallar=a.kanallar, dropout=a.dropout).to(CIHAZ)
    model = model.to(memory_format=torch.channels_last) if a.model == "cnn" else model

    sayim = torch.bincount(ytr, minlength=2).float()
    if a.dengesizlik == "agirlikli":
        # Ters sıklık ağırlığı, ortalaması 1 olacak şekilde
        w = (sayim.sum() / (2 * sayim))
        kayip_fn = torch.nn.CrossEntropyLoss(weight=w)
    else:
        kayip_fn = torch.nn.CrossEntropyLoss()
    ornek_agirlik = (1.0 / sayim)[ytr] if a.dengesizlik == "ornekleme" else None

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    zamanlayici = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)

    gecmis = {"egitim_kaybi": [], "val_kaybi": [], "val_mcc": [], "lr": []}
    en_iyi = {"val_kaybi": float("inf"), "epoch": -1, "durum": None}
    N = len(xtr)
    t0 = time.perf_counter()
    for ep in range(a.max_epoch):
        model.train()
        if ornek_agirlik is not None:
            sira = torch.multinomial(ornek_agirlik, N, replacement=True)
        else:
            sira = torch.randperm(N, device=CIHAZ)
        toplam, adet = 0.0, 0
        for i in range(0, N, a.batch):
            idx = sira[i:i + a.batch]
            if len(idx) < 2:  # BatchNorm tek örnekle çalışmaz
                continue
            xb, yb = xtr[idx], ytr[idx]
            if a.artirma:
                xb = gpu_artir(xb, a)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=CIHAZ.type == "cuda"):
                z = model(xb)
            kayip = kayip_fn(z.float(), yb)
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            opt.step()
            toplam += kayip.item() * len(idx)
            adet += len(idx)
        # Val: ağırlıksız çapraz entropi (karşılaştırılabilir olsun diye)
        p_va = olasilik(model, xva)
        p_t = torch.from_numpy(p_va).clamp(1e-6, 1 - 1e-6)
        y_t = yva.cpu().float()
        val_kaybi = float(F.binary_cross_entropy(p_t, y_t))
        val_mcc = tum_metrikler(yva.cpu().numpy(), p_va)["mcc"]
        gecmis["egitim_kaybi"].append(toplam / max(adet, 1))
        gecmis["val_kaybi"].append(val_kaybi)
        gecmis["val_mcc"].append(val_mcc)
        gecmis["lr"].append(opt.param_groups[0]["lr"])
        zamanlayici.step(val_kaybi)
        if val_kaybi < en_iyi["val_kaybi"] - 1e-4:
            en_iyi = {"val_kaybi": val_kaybi, "epoch": ep, "durum": copy.deepcopy(model.state_dict())}
        if ayrintili:
            print(f"ep{ep:3d} egitim={gecmis['egitim_kaybi'][-1]:.4f} val={val_kaybi:.4f} mcc={val_mcc:.3f}")
        if ep - en_iyi["epoch"] >= a.sabir:
            break
    if CIHAZ.type == "cuda":
        torch.cuda.synchronize()
    sure = time.perf_counter() - t0

    model.load_state_dict(en_iyi["durum"])
    p_va = olasilik(model, xva)
    return {
        "ayar": a.sozluk(),
        "model": model,
        "parametre": parametre_sayisi(model),
        "en_iyi_epoch": en_iyi["epoch"] + 1,
        "epoch_sayisi": len(gecmis["val_kaybi"]),
        "egitim_suresi_s": sure,
        "epoch_basi_s": sure / len(gecmis["val_kaybi"]),
        "gecmis": gecmis,
        "p_val": p_va,
        "y_val": yva.cpu().numpy(),
        "val": tum_metrikler(yva.cpu().numpy(), p_va),
    }
