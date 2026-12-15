# DURUM — Göğüs röntgeninden zatürre tespiti (PneumoniaMNIST)

Saatli ilerleme kaydı. En yeni kayıt en altta.

## 2026-12-14 23:00 — Adım 0: Temizlik
- DENETIM.md yok, atlandı.
- Öksürük projesi dosyaları (DURUM.md, KARARLAR.md, KAYNAKLAR.md, data/, figures/, main.py, poster/, src/) `eski_oksuruk/` altına taşındı, silinmedi.
- .venv yeniden kullanıldı. GPU: RTX 3060 Laptop (6 GB), torch 2.11.0+cu128, `torch.cuda.is_available() = True`.
- Not: `pip install medmnist` torch'u CPU sürümüne (2.15.0+cpu) yükseltti; CUDA'lı torch 2.11.0+cu128 + torchvision 0.26.0+cu128 yeniden kuruldu, CUDA tekrar doğrulandı.
- Kurulanlar: medmnist 3.0.2, optuna 5.1.0, gradio 6.33.0.
- Sıradaki: Adım 1 (veri indirme), tahmini 10 dk.

## 2026-12-14 23:18 — Adım 1: Veri (devam ediyor)
- PneumoniaMNIST 28 ve 64 indirildi, MD5 doğrulandı (28: 28209eda…, 64: 8f4eceb4…).
- 128 dosyası Zenodo'dan yavaş/kesintili iniyor (75,5 MB); curl ile kaldığı yerden devam döngüsü çalışıyor.
- Bölmeler: train 4708 (%74,2 zatürre), val 524 (%74,2), test 624 (%62,5).
- Kod: src/veri.py (ortak ön işleme `onisle`), src/modeller.py, src/egitim.py, src/metrikler.py, src/deneyler.py. Duman testi geçti (CNN 64 px ≈1,1 s/epoch).

## 2026-12-14 23:19 — Adım 2a: Dengesizlik ve çevirme deneyleri başladı (64 px, 3 tohum)
- Tahmini süre: ~25 dk.

## 2026-12-14 23:26 — Adım 1 tamam, Adım 2a tamam
- 128 px dosyası tamamlandı, MD5 doğrulandı (05b46931…). Üç boyut da resmi bölmelerle hazır.
- Dengesizlik (CNN 64 px, artırmalı, 3 tohum, val MCC eşik 0,5): yok / ağırlıklı kayıp / dengeli örnekleme → **yok** seçildi (ayrıntı KARARLAR K6).
- Yatay çevirme: çevirmeli val MCC daha yüksek ve fark 1 std'den büyük → **çevirmeli** seçildi (anatomik tartışma K5/K6).
- 23:26: veri raporu + demo örnekleri, çözünürlük, model karşılaştırma, Optuna (≤50 dk), HP doğrulama, eşik adımları zincir olarak başladı. Tahmini süre ~80 dk.

## 2026-12-14 23:50 — Deney 1 ve 2 (val)
- Çözünürlük (CNN, val MCC): 28 → 0,931 ± 0,006 · 64 → 0,959 ± 0,011 · 128 → 0,969 ± 0,008. **128 seçildi.** Süre: 19 / 38 / 197 s.
- Modeller (128 px, val MCC): Dummy 0 · LR 0,877 · MLP 0,890 · CNN artırmasız 0,948 · CNN artırmalı (çalışıyor).
- Demo örnekleri: demo_ornekler/ 10 normal + 10 zatürre + etiketler.csv.
- Playwright Chromium indiriliyor (ağ yavaş).
- Sıradaki: Optuna (≤50 dk, ~00:45'e kadar), HP doğrulama (~10 dk), eşik.

## 2026-12-14 23:52 — Ara durum
- CNN artırmalı (128 px) yeniden eğitimi çözünürlük deneyindeki değerleri birebir verdi (tohum 0: 0,9601) → bu kurulumda GPU eğitimi tekrarlanabilir.
- Playwright'ın Chromium indirmesi çok yavaş (takılı görünüyor); poster ve ekran görüntüsü betiklerine kurulu Google Chrome'a (Chromium tabanlı, `channel="chrome"`) geri dönüş eklendi, çalıştığı doğrulandı.
- Yazılanlar: app.py (Gradio), test_app.py, src/grafikler.py, poster/olustur.py + sablon.html, poster/ekran_goruntusu.py, README.md, KAYNAKLAR.md (DOI/lisans doğrulama notlarıyla).
- Sıradaki: Optuna (~00:45'e kadar) → HP doğrulama → eşik → final test → grafikler → GUI testi → poster.

## 2026-12-15 00:58 — Optuna, HP doğrulama, eşik tamam
- Optuna: 17 deneme / 53 dk; en iyi tek tohum 0,980 → 3 tohumda 0,967 ± 0,003 < varsayılan 0,968 ± 0,008 → varsayılan korundu (K9).
- Eşik (val): 0,46 / 0,57 / 0,50; val MCC 0,969 → 0,975 (iyimser). Ana model: tohum 2, eşik 0,50. `models/gui_model.pt` yazıldı (geçici modelin yerine).
- DENETIM.md yok.
- Sıradaki: `--final` (tek test değerlendirmesi), ~1 dk.

## 2026-12-15 01:00 — FİNAL TEST (bir kez) tamam
- Ana model (CNN 128 px, Conv32-64-128-256 → GAP → 2, tohum 2, eşik 0,50), test n=624:
  MCC 0,876 [%95 GA 0,839–0,911], F1 0,954 [0,939–0,968], ROC-AUC 0,992 [0,986–0,996], PR-AUC 0,994,
  doğruluk %94,1, dengeli doğruluk %92,3, duyarlılık %99,5, özgüllük %85,0, Brier 0,050. Karışıklık: TN 199, FP 35, FN 2, TP 388.
- 3 tohum ortalaması (eşik 0,5): MCC 0,866 ± 0,023; val'de seçilen eşiklerle 0,866 ± 0,014 → eşik ayarı ortalamayı iyileştirmedi.
- Val→test düşüşü: MCC 0,969 → 0,866. Hataların neredeyse tamamı normal→zatürre (özgüllük %83,5 ± 3,1).
- Dummy referansı (testte): doğruluk %62,5, F1 0,769, MCC 0.
- Sıradaki: grafikler, GUI testi (gerçek model), ekran görüntüsü, poster. ~40 dk.

## 2026-12-15 01:05 — Grafikler, GUI testi, poster tamam
- `python -m src.grafikler`: 11 rapor grafiği (300 dpi, Türkçe, ondalık virgül) → figures/. Eksen biçimlendirici hatası (0,25 → "0,2") bulundu, düzeltildi.
- `python -m src.poster_grafikleri`: poster boyutunda 6 grafik → figures/poster/.
- GUI uçtan uca test (`python test_app.py`, gerçek GUI modeliyle): **BAŞARILI.** Ön işleme MedMNIST görüntülerinde birim dönüşüm (50/50); RGB/RGBA/16 bit/dikdörtgen/1024 px/float girdiler çalışıyor; GUI yolu ile toplu değerlendirme yolu arasındaki en büyük olasılık farkı 0,006 (bf16). **Demo: 18/20 doğru**; hatalar demo_05 (normal, p=0,996) ve demo_13 (normal, p=0,693), ikisi de normal→zatürre. Düşük güven uyarısı 20 örnekte tetiklenmedi (olasılıklar 0/1'e yakın). Sonuçlar: results/demo_test_sonuclari.csv, results.json → gui_demo.
- GUI ekran görüntüsü: figures/gui_ekran.png (Playwright, demo_01).
- Poster: poster/poster.pdf (A2 dikey, tek sayfa, 420×594 mm) + poster/poster.png (150 dpi). pypdfium2 ile PNG'ye çevrilip görsel olarak kontrol edildi; sütun taşma denetimi 0/0/0.

## 2026-12-15 01:07 — ÖZET (sabah için)
**Durum: tüm adımlar tamamlandı. BEKLİYOR durumunda adım yok.**
- Veri: PneumoniaMNIST 28/64/128, resmi bölmeler (4708/524/624), MD5'ler doğrulandı. Lisans CC BY 4.0.
- Seçimler (yalnız val, önceden yazılmış kurallarla): dengesizlik düzeltmesi YOK (ağırlıklı kayıp/örnekleme kazandırmadı), yatay çevirme VAR (sınırda), 128 px, varsayılan hiperparametreler (Optuna'nın en iyisi 3 tohumda geçemedi), eşik 0,50.
- Deney 1 (val MCC): 28 px 0,931 · 64 px 0,959 · 128 px 0,968; süre 19 / 38 / 197 s.
- Deney 2 (val MCC): Dummy 0 · LR 0,877 · MLP 0,890 · CNN artırmasız 0,948 · CNN artırmalı 0,968.
- Deney 3: val'de seçilen eşikler 0,46/0,57/0,50; testte ortalama MCC değişmedi (0,866 → 0,866).
- **Test (bir kez):** MCC 0,876 [0,839–0,911], F1 0,954, ROC-AUC 0,992, duyarlılık %99,5, özgüllük %85,0.
- Dikkat edilecekler (sunum için):
  1. Model normal röntgenleri sık zatürre sanıyor (testte 234 normalin 35'i). Canlı testte "Zatürre" çıktısını temkinle yorumlayın.
  2. Dış röntgenler (yetişkin, farklı hastane, yüksek çözünürlük) alan kayması yaratır; başarım düşebilir.
  3. Posterde logo, isimler, bölüm, e-posta, QR kodu ve alt bilgi (dönem/tarih/yer) yer tutucudur; doldurun.
  4. MedMNIST bölmesinin hasta düzeyinde olup olmadığı doğrulanmadı (K11).
- Çalıştırma: `python app.py` → http://127.0.0.1:7860. Ayrıntı README.md.

## 2026-12-15 09:09 — DENETIM.md (01:15) maddeleri uygulandı
1. **Şekil 1 (mimari):** Taşmanın nedeni matplotlib'in varsayılan kenar boşluğuydu; eksen yalnız ~%78 genişlik kullanıyordu. Eksen tüm genişliğe açıldı. Kutular 3 satıra çevrildi (ad / kanal / boyut: "Conv · 128 kanal · 16×16"), Dropout altına "p = 0,3" yazıldı. Kutular arası boşluk 0,14; oklar görünüyor. PNG'de kontrol edildi.
2. **Başlık:** "CNN Zatürreyi Neredeyse Hiç Kaçırmadı, Normal Röntgenleri Karıştırdı" (results.json ile uyumlu: FN 2 / FP 35). 40 pt'de 2 satır. Önerilen "Sıfırdan Eğitilen" öneki 2 satıra sığmadı; "hazır ağırlık olmadan" bilgisi Amaç'ta duruyor. `olustur.py` artık başlık satır sayısını da denetliyor.
3. **Şekil 2 (GUI):** `poster/ekran_goruntusu.py` tam ekran yerine yalnız önemli parçaları alıyor: olasılık çubukları, "Tahmin: …" satırı, olasılık/eşik satırı, altta yüklenen röntgen | Grad-CAM. Görüntüler GUI'nin sunduğu dosyalardan alınıyor; etiket bileşeninin büyük başlığı yer için gizlendi, çünkü tahmin zaten "Tahmin:" satırında yazıyor. Arayüz yazısı baskıda ~1,3 mm'den ~3 mm'ye çıktı (yaklaşık 2,4 kat).
4. **Tartışma:** K11'deki nedenler eklendi: doğrulama eğitimle aynı kaynaktan (hasta düzeyi bilinmiyor); test oranı farklı (%74,2 → %62,5); AUC 0,992 → sorun sıralama değil, eşik ve aşırı güven. Sayılar şablon değişkeninden geliyor.
5. **Birimler:** "32,8 B" → "32,8 bin", "M" → "mn". Tablo 1 başlığına "Param.: parametre sayısı (bin; mn = milyon)" notu eklendi.
6. **Yeniden üretim:** Yer açmak için Giriş, Amaç ve Yöntem maddeleri kısaltıldı. Sonuç'taki "doğrulama ve tek tohumlu sonuçlar iyimserdir" maddesi çıkarıldı; yerini Tartışma aldı. Kaynakça 12 → 11 pt.
   - Taşma denetimi: 0/0/0 px; PDF 1 sayfa, 1191×1684 pt.
   - Başlık: 2 satır.
   - **Sayı karşılaştırması** (yeni, `olustur.py::sayi_karsilastir`): posterde görünen 68 sayının (kaynakça hariç) hepsi results.json'dan türeyen değerlerle ya da şablondaki bilinçli sabitlerle eşleşiyor. Bu sabitler bölüm/şekil numaraları, "3 tohum", "%95 GA" ve "1–5 yaş [2]"; eşleşmeyen sayı **yok**.

## 2026-12-15 09:31 — Poster kimlik bilgileri (kullanıcı isteği)
- Başlık: "Sıfırdan Eğitilen CNN, Göğüs Röntgeninde Zatürreyi {duyarlılık} Duyarlılıkla Saptadı". Duyarlılık değeri (%99,5) results.json'dan geliyor.
- Logo: ornek_poster_ysa_a4.pdf'teki üniversite logosu, sayfadan yüksek çözünürlükle kırpıldı → poster/varliklar/logo.png.
- QR: kullanıcının eklediği qrcode_441669230_….png → poster/varliklar/qr.png (kopya, özgün dosya yerinde).
- Yazar ve kurum: Melih Buğra ACAR; Bilgisayar Mühendisliği, Mühendislik Fakültesi, Bolu Abant İzzet Baysal Üniversitesi; e-posta başlıkta ve İletişim'de.
- Denetim: taşma 0/0/0, başlık 2 satır, sayı karşılaştırmasında eşleşmeyen yok (e-posta adresindeki rakamlar sayı sayılmıyor).

## 2026-12-15 10:06 — QR kodu güncellendi
- Kullanıcının yenilediği QR dosyası poster/varliklar/qr.png'ye kopyalandı (yeni hedef: https://q.me-qr.com/75wju83c; eski: …/af717qy3). Poster yeniden üretildi; taşma 0/0/0.
