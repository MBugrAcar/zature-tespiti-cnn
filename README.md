# Göğüs Röntgeninden Zatürre (Pnömoni) Tespiti: Sıfırdan Eğitilen CNN

PneumoniaMNIST (MedMNIST v2 / MedMNIST+) üzerinde PyTorch ile **sıfırdan** kurulmuş bir evrişimli
sinir ağı (CNN). Hazır mimari veya önceden eğitilmiş ağırlık kullanılmadı. Grad-CAM açıklamaları ve
Gradio ile canlı tahmin arayüzü içerir.

**Melih Buğra ACAR**, Bilgisayar Mühendisliği, Mühendislik Fakültesi, Bolu Abant İzzet Baysal
Üniversitesi. Yapay Sinir Ağları dersi projesi, Güz Dönemi 2026.

> ⚠️ **Bu bir teşhis aracı değildir.** Veri tek merkezden, 1–5 yaş çocuk hastalardan gelir.

<p align="center"><a href="poster/poster.pdf"><img src="poster/poster.png" width="520"
alt="Proje posteri"></a><br><sub>Poster (A2, PDF için tıklayın)</sub></p>

## Sonuçlar

| | Doğrulama (3 tohum) | Test (ana model, tek değerlendirme) |
|---|---|---|
| MCC | 0,968 ± 0,008 | 0,876 (%95 GA 0,839–0,911) |
| F1 | 0,992 ± 0,002 | 0,954 (%95 GA 0,939–0,968) |
| ROC-AUC | 0,999 | 0,992 (%95 GA 0,986–0,996) |
| Duyarlılık / Özgüllük | 0,991 / 0,978 | 0,995 / 0,850 |

Model zatürreyi neredeyse hiç kaçırmıyor (390 zatürre röntgeninden 2'si), ama test kümesindeki
234 normal röntgenin 35'ini zatürre sanıyor. "Zatürre" çıktısı bu yüzden temkinle yorumlanmalıdır.

Deneylerin özeti (doğrulama MCC'si, 3 tohum ortalaması):

- **Çözünürlük:** 28 px 0,931 · 64 px 0,959 · 128 px 0,968.
- **Modeller (128 px):** Dummy 0 · lojistik regresyon 0,877 · MLP 0,890 · CNN artırmasız 0,948 ·
  CNN artırmalı 0,968.
- **Eşik:** Doğrulamada seçilen eşik testte MCC'yi değiştirmedi; 0,50 kullanıldı.

Tüm sayılar `results.json` dosyasında; gerekçeli kararlar `KARARLAR.md`, saatli kayıt `DURUM.md`
dosyasında.

## Hızlı başlangıç: arayüzü çalıştırma

GUI modeli (`models/gui_model.pt`) repoda olduğu için arayüz için veri indirmek veya eğitim yapmak
gerekmez.

```powershell
git clone https://github.com/MBugrAcar/zature-tespiti-cnn.git
cd zature-tespiti-cnn
python -m venv .venv
.venv\Scripts\activate
pip install torch gradio matplotlib
python app.py
```

Tarayıcıda <http://127.0.0.1:7860> adresini açın ve bir röntgen yükleyin. Deneme görüntüleri
`demo_ornekler/` klasöründe, sayfanın altında da tıklanabilir örnek olarak duruyor.

## Klasör yapısı

| Yol | İçerik |
|---|---|
| `src/veri.py` | Veri yükleme ve **ortak ön işleme** (`onisle`; eğitim ve GUI aynı fonksiyonu kullanır) |
| `src/modeller.py` | Lojistik regresyon, MLP, CNN (sıfırdan) |
| `src/egitim.py` | Eğitim döngüsü, GPU veri artırma, dengesizlik seçenekleri, erken durdurma |
| `src/metrikler.py` | Metrikler, eşik seçimi, bootstrap güven aralığı, eğriler |
| `src/gradcam.py` | Kendi yazdığımız Grad-CAM |
| `src/deneyler.py` | Tüm deneyler (komut satırı) |
| `src/grafikler.py` | 300 dpi Türkçe grafikler → `figures/` |
| `src/poster_grafikleri.py` | Poster sütun genişliğinde, büyük yazılı grafikler → `figures/poster/` |
| `app.py` | Gradio arayüzü (canlı tahmin) |
| `test_app.py` | Arayüzün tarayıcısız testi |
| `poster/olustur.py` | Poster (HTML/CSS → Playwright → A2 PDF + PNG) |
| `results.json` | Tüm sayısal sonuçlar (poster buradan doldurulur) |
| `models/gui_model.pt` | Arayüzün kullandığı eğitilmiş model (eşik ve ayarlarla birlikte) |
| `DURUM.md`, `KARARLAR.md`, `KAYNAKLAR.md` | İlerleme kaydı, gerekçeli kararlar, kaynaklar |
| `demo_ornekler/` | GUI denemesi için testten 20 görüntü + `etiketler.csv` |

## Tam kurulum (eğitim ve poster için; Windows, Python 3.11)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install medmnist optuna gradio scikit-learn matplotlib jinja2 playwright pypdfium2 pillow
# medmnist CPU'lu torch kurabilir; CUDA'lı torch'u SONRA kurun:
pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available())"
playwright install chromium   # yalnız poster ve ekran görüntüsü için
```

CUDA yoksa kod CPU'da da çalışır (eğitim yavaşlar). Geliştirmede kullanılan sürümler: torch 2.11.0+cu128,
medmnist 3.0.2, gradio 6.33.0, optuna 5.1.0, scikit-learn 1.9.1, matplotlib 3.11.2.

## Veri

Veri repoda yok (`.gitignore`); eğitim, deneyler ve `test_app.py` için gerekir. `data/` altına
indirmek için bir kez çalıştırın:

```powershell
python -c "from medmnist import PneumoniaMNIST as P; [P(split=s, download=True, root='data', size=z) for z in (28,64,128) for s in ('train','val','test')]"
```

(Zenodo yavaşsa `curl -L -C - -o data/pneumoniamnist_128.npz "https://zenodo.org/records/10519652/files/pneumoniamnist_128.npz?download=1"`.)

## Eğitim ve deneyler (sırayla)

```powershell
python -m src.deneyler --adim veri          # boyut/sınıf raporu + demo_ornekler/
python -m src.deneyler --adim dengesizlik   # yok / ağırlıklı kayıp / dengeli örnekleme
python -m src.deneyler --adim cevirme       # yatay çevirme deneyi
python -m src.deneyler --adim cozunurluk    # Deney 1: 28 / 64 / 128 px
python -m src.deneyler --adim modeller      # Deney 2: Dummy, LR, MLP, CNN (artırmasız/artırmalı)
python -m src.deneyler --adim optuna        # sınırlı hiperparametre araması (~50 dk)
python -m src.deneyler --adim hp_dogrula    # Optuna en iyisini 3 tohumla doğrula
python -m src.deneyler --adim esik          # Deney 3: val'de eşik seçimi + GUI modeli
python -m src.deneyler --final              # resmi test kümesinde TEK değerlendirme
python -m src.grafikler                     # figures/ (300 dpi rapor grafikleri)
python -m src.poster_grafikleri             # figures/poster/ (poster boyutunda, büyük yazılı)
python test_app.py                          # arayüzün tarayıcısız testi
python poster/ekran_goruntusu.py demo_01.png  # figures/gui_ekran.png + figures/poster/gui.png
python poster/olustur.py                    # poster/poster.pdf (A2) + poster.png
```

Repoda yalnız GUI modeli var; diğer deney modelleri (`models/<kimlik>.pt`) bu adımlar çalışınca
yeniden üretilir. Tüm seçimler yalnız train/val ile yapılır; test kümesi yalnız `--final` adımında okunur ve adım
bir kez çalışır (`results/FINAL_TEST_YAPILDI` bayrağı).

## Arayüz (canlı test)

```powershell
python app.py
```

Tarayıcıda <http://127.0.0.1:7860> açılır. Röntgeni sürükleyip bırakın veya tıklayıp seçin
(PNG/JPG). Çıktılar: tahmin edilen sınıf, olasılık çubukları, kullanılan eşik, Grad-CAM ısı haritası,
modele giren ön işlenmiş görüntü, "düşük güven" ve "teşhis aracı değildir" uyarıları.

Ön işleme MedMNIST ile aynıdır: gri tonlama → merkezden kare kırpma → eğitim boyutuna bicubic
yeniden boyutlandırma → (x/255 − 0,5)/0,5.

### Demo adımları
1. `python app.py`
2. Sayfanın altındaki "Demo örnekleri"nden birine tıklayın veya `demo_ornekler/` içinden bir PNG
   sürükleyin. Gerçek etiketler `demo_ornekler/etiketler.csv` dosyasındadır.
3. Dışarıdan bir röntgeni aynı şekilde yükleyin. Olasılık 0,4–0,6 aralığında ya da eşiğe
   çok yakınsa arayüz "düşük güven" uyarısı gösterir.

Tarayıcısız test: `python test_app.py`.

## Lisans ve kaynaklar
Veri: MedMNIST (CC BY 4.0), kaynak veri Kermany vd. 2018 (CC BY 4.0). Ayrıntı: `KAYNAKLAR.md`.
Posterdeki üniversite logosu Bolu Abant İzzet Baysal Üniversitesi'ne aittir.

## İletişim
mbugra3418@gmail.com
