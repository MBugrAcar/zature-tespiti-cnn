"""Sıfırdan PyTorch modelleri. Hazır mimari veya önceden eğitilmiş ağırlık YOK."""
import torch
import torch.nn as nn


class LojistikRegresyon(nn.Module):
    """Pikseller üzerinde lojistik regresyon: tek doğrusal katman (+ softmax kayıpta)."""

    def __init__(self, boyut: int):
        super().__init__()
        self.dogrusal = nn.Linear(boyut * boyut, 2)

    def forward(self, x):
        return self.dogrusal(x.flatten(1))


class MLP(nn.Module):
    """Pikseller üzerinde çok katmanlı algılayıcı: giriş -> 512 -> 128 -> 2."""

    def __init__(self, boyut: int, gizli=(512, 128), dropout: float = 0.3):
        super().__init__()
        katmanlar, onceki = [], boyut * boyut
        for g in gizli:
            katmanlar += [nn.Linear(onceki, g), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            onceki = g
        katmanlar.append(nn.Linear(onceki, 2))
        self.ag = nn.Sequential(*katmanlar)

    def forward(self, x):
        return self.ag(x.flatten(1))


def conv_blok(giris: int, cikis: int) -> nn.Sequential:
    """Conv3x3-BN-ReLU-Conv3x3-BN-ReLU-MaxPool2 bloğu."""
    return nn.Sequential(
        nn.Conv2d(giris, cikis, 3, padding=1, bias=False),
        nn.BatchNorm2d(cikis),
        nn.ReLU(inplace=True),
        nn.Conv2d(cikis, cikis, 3, padding=1, bias=False),
        nn.BatchNorm2d(cikis),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CNN(nn.Module):
    """Sıfırdan CNN: Conv bloklar -> Global Average Pooling -> Dropout -> 2 sınıf.

    Varsayılan gösterim: "Conv32-64-128-256 → GAP → 2".
    GAP sayesinde aynı mimari 28/64/128 piksel girdilerle çalışır.
    """

    def __init__(self, kanallar=(32, 64, 128, 256), dropout: float = 0.3):
        super().__init__()
        bloklar, onceki = [], 1
        for k in kanallar:
            bloklar.append(conv_blok(onceki, k))
            onceki = k
        self.ozellik = nn.Sequential(*bloklar)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.siniflandirici = nn.Linear(onceki, 2)
        self.kanallar = tuple(kanallar)

    def forward(self, x):
        h = self.ozellik(x)
        h = self.gap(h).flatten(1)
        return self.siniflandirici(self.dropout(h))

    @property
    def son_conv_blok(self):
        """Grad-CAM için hedef katman (son blok çıktısı)."""
        return self.ozellik[-1]

    def gosterim(self) -> str:
        return "Conv" + "-".join(map(str, self.kanallar)) + " → GAP → 2"


def model_olustur(tur: str, boyut: int, **kw) -> nn.Module:
    if tur == "lr":
        return LojistikRegresyon(boyut)
    if tur == "mlp":
        return MLP(boyut, dropout=kw.get("dropout", 0.3))
    if tur == "cnn":
        return CNN(kanallar=kw.get("kanallar", (32, 64, 128, 256)), dropout=kw.get("dropout", 0.3))
    raise ValueError(tur)


def parametre_sayisi(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
