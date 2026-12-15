"""Grad-CAM (Selvaraju vd., 2017) — kendi yazdığımız, harici kütüphane yok.

Hedef: son Conv bloğundaki son ReLU çıktısı (MaxPool'dan önce; 2 kat daha
yüksek uzamsal çözünürlük). Isı haritası = ReLU(Σ_k α_k A_k), α_k = ∂y_c/∂A_k'nın
uzamsal ortalaması.
"""
import numpy as np
import torch
import torch.nn.functional as F


def grad_cam(model, x: torch.Tensor, sinif: int | None = None):
    """x: (1,1,H,W). Döndürür: (cam [H,W] 0-1 aralığında numpy, olasılıklar numpy)."""
    model.eval()
    hedef = model.son_conv_blok[5]  # Conv-BN-ReLU-Conv-BN-[ReLU]-MaxPool
    eski_inplace = hedef.inplace
    hedef.inplace = False
    aktivasyon = {}

    def ileri_kanca(_m, _g, cikti):
        aktivasyon["A"] = cikti
        cikti.register_hook(lambda g: aktivasyon.__setitem__("dA", g))

    kanca = hedef.register_forward_hook(ileri_kanca)
    try:
        x = x.detach().clone().requires_grad_(False)
        with torch.enable_grad():
            z = model(x.float())
            olas = torch.softmax(z, 1)[0].detach().cpu().numpy()
            c = int(z.argmax(1)) if sinif is None else sinif
            model.zero_grad(set_to_none=True)
            z[0, c].backward()
        A, dA = aktivasyon["A"][0], aktivasyon["dA"][0]  # (K,h,w)
        alfa = dA.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((alfa * A).sum(0, keepdim=True))[None]
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        cam = cam / cam.max() if cam.max() > 0 else cam
    finally:
        kanca.remove()
        hedef.inplace = eski_inplace
    return cam.astype(np.float32), olas


def bindir(gri_uint8: np.ndarray, cam: np.ndarray, alfa: float = 0.45) -> np.ndarray:
    """Gri görüntünün üzerine 'jet' renk haritalı ısı haritası bindirir -> RGB uint8."""
    import matplotlib
    renk = matplotlib.colormaps["jet"](cam)[..., :3]
    gri = np.repeat(gri_uint8[..., None] / 255.0, 3, axis=2)
    return (np.clip((1 - alfa) * gri + alfa * renk, 0, 1) * 255).astype(np.uint8)
