# KARARLAR — gerekçeleriyle

## K0. Ortam
- Önceki projenin .venv'i yeniden kullanıldı. medmnist kurulumu CPU torch getirdiği için CUDA'lı torch (cu128) sabitlendi. Kurulum talimatı README'de bu sırayla verilir.

## K1. Veri bölmeleri ve test koruması
- Resmi MedMNIST bölmeleri kullanıldı: train 4708, val 524, test 624. Val, kaynak eğitim kümesinden 9:1 ayrılmış; test, kaynağın ayrı test kümesi. Bu nedenle val zatürre oranı (%74,2) train ile aynı, test oranı (%62,5) farklıdır → val'de seçilen eşik testte birebir optimal olmayabilir (tartışmada ele alınacak).
- Test kümesi yalnızca `python -m src.deneyler --final` ile okunur; bu adım `results/FINAL_TEST_YAPILDI` bayrağı yazar ve ikinci çalıştırmayı reddeder.
- İstisna (talimat gereği): `demo_ornekler/` için testten tohumlu (2026) 10 normal + 10 zatürre görüntü PNG olarak kaydedildi. Bunlar hiçbir seçimde kullanılmaz; yalnız GUI denemesi içindir.

## K2. Ortak ön işleme
- `src/veri.py::goruntuyu_hazirla` → gri tonlama, merkezden kare kırpma, bicubic yeniden boyutlandırma; `normalize` → [0,1] → (x−0,5)/0,5. GUI (`app.py`) ve eğitim aynı fonksiyonları çağırır. MedMNIST görüntüleri zaten kare/doğru boyutta olduğundan eğitim verisi için kırpma/boyutlandırma birim dönüşümdür (test betiği bunu doğrular).
- Normalizasyon sabitleri veriden hesaplanmadı (0,5/0,5): istatistik sızıntısı yok, GUI'de ek dosya gerekmez.
- Dış görüntüler için: EXIF yön düzeltmesi, saydamlık siyah zemine, 16 bit görüntüler min-max ile 8 bite.

## K3. Modeller
- CNN: 4 blok (Conv3×3-BN-ReLU-Conv3×3-BN-ReLU-MaxPool2), kanallar 32-64-128-256, GAP, Dropout 0,3, Linear→2. Gösterim: "Conv32-64-128-256 → GAP → 2". GAP sayesinde aynı ağ 28/64/128 girdilerde parametre sayısı değişmeden çalışır (çözünürlük deneyi adil).
- LR: piksel → Linear(H·W, 2). MLP: piksel → 512 → 128 → 2 (ReLU, Dropout 0,3). Dummy: her örneğe eğitimdeki zatürre oranını olasılık olarak verir (en sık sınıf).
- Kayıp: çapraz entropi (2 logit, softmax). Optimizasyon: AdamW (lr 1e-3, wd 1e-4), batch 64, ReduceLROnPlateau (val kaybı, ×0,5, sabır 4), en fazla 60 epoch, erken durdurma sabrı 12 epoch; en iyi model = en düşük val kaybı (ağırlıksız çapraz entropi, tüm yöntemlerde karşılaştırılabilir ve uygun bir skor kuralı olduğu için; val MCC eşik 0,5'e bağlı ve 524 örnekte gürültülü).
- bf16 autocast (hız). Tohum sabit (random/numpy/torch, cudnn.deterministic). GPU'da bit düzeyinde tekrarlanabilirlik garanti değildir (grid_sample, atomik işlemler); bu yüzden her deney 3 tohumla (0,1,2) yapılıp ortalama ± std (ddof=1) raporlanır.

## K4. Önceden belirlenen seçim kuralları (sonuçlara bakmadan yazıldı)
- Birincil seçim metriği: **val MCC (eşik 0,5), 3 tohum ortalaması**. Gerekçe: sınıflar dengesiz (%74 zatürre); doğruluk ve F1 çoğunluk sınıfını ödüllendirir (Dummy F1≈0,85), MCC karışıklık matrisinin dört hücresini de kullanır (Chicco & Jurman 2020).
- Daha basit/ucuz/anatomik olarak doğru bir seçenek, en iyiden 1 std'den az geride ise o tercih edilir (çözünürlük: küçük boyut; çevirme: çevirmesiz; hiperparametre: varsayılan).
- Dengesizlik ve çevirme deneyleri hız için 64 px'te yapıldı; seçilenler çözünürlük deneyinde sabit tutuldu (sıralı seçim; etkileşim etkileri incelenmedi — sınırlılık).
- Eşik: yalnız val'de, MCC'yi en üst yapan eşik (0,05–0,95, adım 0,01; eşitlikte 0,5'e en yakın).
- GUI/ana model: son kurulumun 3 tohumundan val MCC'si en yüksek olanı (val'e göre seçim, testten bağımsız).

## K5. Veri artırma (yalnız eğitim, GPU'da)
- Döndürme ±10°, öteleme ±%8, ölçek 0,9–1,1, parlaklık ±0,1, kontrast ×(0,8–1,2); kenar dolgusu "border" (siyah/gri bant yapay kenar oluşturmasın diye).
- Yatay çevirme: varsayılan KAPALI, deneysel olarak denendi. Anatomik gerekçe: göğüs asimetriktir — kalp gölgesi solda (situs solitus), sağ hemidiyafram daha yüksek, aort kavsi solda, mide gazı solda. Çevrilmiş görüntü dekstrokardi gibi gerçekte nadir bir anatomi üretir; model sol/sağ ipuçlarını (ör. "L" işaretçisi, kalp konumu) kullanıyorsa çevirme bu bilgiyi bozar. Öte yandan pnömoni her iki akciğerde de görülebildiği için etiket çevirmeyle değişmez; düzenlileştirici etki sağlayabilir. Karar val verisine bırakıldı; fark 1 std içindeyse anatomik olarak doğru olan (çevirmesiz) seçilir.

## K6. Dengesizlik ve çevirme sonuçları (val, CNN 64 px, 3 tohum)
| Kurulum | val MCC | val F1 | ROC-AUC | Dengeli doğr. | Brier |
|---|---|---|---|---|---|
| Dengesizlik: yok | 0,945 ± 0,013 | 0,986 ± 0,003 | 0,998 | 0,973 | 0,016 |
| Ağırlıklı kayıp | 0,943 ± 0,011 | 0,985 ± 0,003 | 0,998 | 0,975 | 0,017 |
| Dengeli örnekleme | 0,931 ± 0,017 | 0,982 ± 0,005 | 0,995 | 0,970 | 0,020 |
| + yatay çevirme | 0,959 ± 0,011 | 0,989 ± 0,003 | 0,999 | 0,981 | 0,012 |
- **Dengesizlik: "yok" seçildi.** Üç yöntem arasındaki farklar 1 std içinde; ağırlıklı kayıp dengeli doğruluğu çok az artırdı ama MCC'yi artırmadı; dengeli örnekleme AUC ve Brier'ı kötüleştirdi (azınlık sınıfı tekrar tekrar örneklenince aşırı öğrenme). %74/%26 oran ağır bir dengesizlik değil ve dengesizlik etkisi ayrıca val'de seçilen eşikle (Deney 3) giderilebiliyor; kayıp ağırlığı olasılıkları da kaydırıp kalibrasyonu bozar. İşe yaramayan iyileştirme olarak tabloda tutuldu.
- **Yatay çevirme: seçildi, ama sınırda.** Fark (+0,0134 MCC) çevirmesizin std'sine (0,0133) neredeyse eşit; önceden belirlenen kurala göre seçildi. Çevirmeli modeller daha uzun eğitildi (ort. 40 vs 30 epoch) → etkinin bir kısmı düzenlileştirme ile erken durdurmanın daha geç tetiklenmesinden gelebilir. Anatomik sakınca (K5) geçerliliğini korur: model sağ/sol asimetrisinden yararlanamaz hâle gelir; ancak pnömoni tanısı için belirleyici bulgu (konsolidasyon/infiltrasyon) iki akciğerde de görülebildiğinden etiket korunur. Gerçek röntgenlerde (alan kayması) çevirmenin model sağlamlığına etkisi bu veriyle ölçülemez.

## K7. Çözünürlük (Deney 1) ve modeller (Deney 2) — val, 3 tohum
- 28 px: MCC 0,931 ± 0,006 (19 s); 64 px: 0,959 ± 0,011 (38 s); 128 px: 0,969 ± 0,008 (197 s). 128 ile 64 farkı (0,010) 128'in std'sinden (0,008) büyük → kurala göre **128 px seçildi**. Bedeli: epoch başına ~3,5× süre.
- 128 px'te 3 tohumdan 2'si 60 epoch üst sınırına ulaştı (erken durdurma tetiklenmedi); daha uzun eğitim biraz daha kazandırabilir. Tüm boyutlarda üst sınır aynı tutuldu (adil karşılaştırma), süre bütçesi nedeniyle artırılmadı.
- Model karşılaştırması 128 px'te yapıldı (LR ve MLP: artırmasız, çevirmesiz; MLP 8,5 M parametre). Bir tutarlılık notu: "CNN (artırmalı)" çözünürlük deneyindeki CNN128 ile aynı ayar/tohumlarla yeniden eğitildi ve model dosyalarının üzerine yazdı; GPU'da bit düzeyinde tekrarlanabilirlik olmadığından sayılar çok az farklı olabilir. Sonraki adımlar (HP doğrulama, eşik, final) model dosyalarıyla tutarlı olan `deneyler.modeller.cnn_artirmali` kaydını kullanır.

## K8. GUI'nin erken (geçici modelle) hata ayıklaması — şeffaflık notu
- 2026-12-15 00:02: Optuna çalışırken arayüz kodunu sınamak için `models/gui_model.pt` geçici olarak CNN artırmalı tohum 0 modeli + eşik 0,5 ile oluşturuldu ve `test_app.py` demo örnekleriyle (testten 20 görüntü) çalıştırıldı: 17/20 doğru, 3 hata normal→zatürre.
- Bu bilgi hiçbir seçimde kullanılmadı: dengesizlik/çevirme/boyut/HP/eşik/ana model seçimleri `src/deneyler.py` içinde önceden yazılmış kurallarla, yalnız val metrikleriyle otomatik yapılır. Geçici dosya eşik adımında asıl GUI modeliyle değiştirildi.

## K9. Optuna, hiperparametre doğrulama ve eşik (Deney 3)
- Optuna (TPE, tohum 0; 128 px; amaç: tek tohumla val MCC, eşik 0,5): 17 deneme, 53 dk (her deneme ~3 dk olduğundan ~1 saat bütçede bu kadar). Arama uzayı: lr 1e-4–3e-3 (log), wd 1e-5–1e-2 (log), dropout 0–0,5, taban kanal {16,24,32,48}, batch {32,64,128}, döndürme açısı 0–15°.
- En iyi deneme (no 12) tek tohumda val MCC 0,980 verdi; aynı ayar 3 tohumla yeniden eğitilince 0,967 ± 0,003'e indi; varsayılan ayar 0,968 ± 0,008. **Varsayılan korundu.** Bu, küçük doğrulama kümesinde (524 görüntü, 135 normal) çok sayıda deneme arasından en iyisini seçmenin iyimser sapmasını (kazananın laneti) gösterir; tek tohumlu HP sonuçları güvenilir değildir.
- Eşik (son kurulumun 3 tohumu, her biri kendi val'inde): seçilen eşikler 0,46 / 0,57 / 0,50 (ort. 0,51 ± 0,06). Val MCC 0,969 ± 0,008 → 0,975 ± 0,010. Bu artış iyimserdir çünkü eşik aynı kümede seçilip ölçüldü; gerçek etki testte görülecek.
- **Ana (GUI) model:** val MCC'si (eşik 0,5) en yüksek tohum = tohum 2; onun val'de seçilen eşiği 0,50 (eşitlikte 0,5'e en yakın kuralıyla). Yani ana model için eşik ayarı varsayılanı değiştirmedi; Deney 3'ün etkisi diğer tohumlarda ve tohum ortalamasında raporlanır.

## K10. Tekrarlanabilirlik doğrulaması
- K7'deki çekince gereksiz çıktı: "CNN artırmalı" yeniden eğitimi, çözünürlük deneyindeki CNN128 değerlerini 3 tohumda da birebir verdi (0,9601 / 0,9700 / 0,9753). cudnn.deterministic + sabit tohumlar bu donanımda tekrarlanabilir sonuç veriyor.

## K11. Final test yorumu
- Test MCC (0,876) val'den (0,969) belirgin düşük. Nedenler (olası): (1) val, eğitimle aynı kaynak kümeden rastgele ayrıldı — aynı hastanın birden çok görüntüsü hem train hem val'de olabilir (MedMNIST bölmesi hasta düzeyinde mi bilinmiyor, doğrulanmadı); test ise kaynağın ayrı test kümesi. (2) Sınıf oranı farkı (%74 → %62,5). (3) Hatalar tek yönlü: 35 normal→zatürre, 2 zatürre→normal. ROC-AUC yüksek (0,992) olduğundan sıralama iyi, sorun eşik/kalibrasyon: olasılıklar 0 ve 1'e yığılıyor (aşırı güven; güvenilirlik diyagramı `figures/kalibrasyon.png`).
- Testte daha yüksek eşik özgüllüğü artırırdı; ancak eşik test kümesinde seçilemez (sızıntı). Val'de seçilen eşikler testte MCC'yi değiştirmedi (0,866 → 0,866, 3 tohum ort.). Bu sonuç olduğu gibi raporlandı.

## K12. Poster
- Gövde 26 pt, A2 dikey, 3 sütun; bu yazı boyutunda sütun başına ~24 karakter sığdığından metin örnek posterdeki yoğunluğa indirildi; ayrıntılar README/KARARLAR'da.
- 300 dpi rapor grafikleri posterde ~6 pt'ye küçüldüğü için `src/poster_grafikleri.py` ile sütun genişliğinde (4,3 inç), 12–16 pt yazılı ayrı bir set üretildi. Örnek röntgen, sınıf dağılımı, kalibrasyon, eşik ve kayıp eğrisi grafikleri yer nedeniyle posterde yok, `figures/` içinde var.
- Posterdeki tüm sayılar `poster/olustur.py::baglam` ile results.json'dan gelir. Kurum logosu, isimler, e-posta ve QR kodu için yer tutucu bırakıldı (gerçek kurum logosu kopyalanmadı).
- Ekran görüntüsü için doğru sınıflanan demo_01 seçildi (görsel amaçlı; seçim değil).
- (09:09, DENETIM sonrası) Başlık bulgu cümlesi oldu; 2 satır sınırı için "Sıfırdan Eğitilen" öneki çıkarıldı. Parametre birimi "bin"/"mn" yazılıyor ("B" milyar sanılabilir). GUI şekli tam ekran yerine önemli parçalardan birleştiriliyor. Yer için kısaltılan metinler, gerekçeleriyle birlikte DURUM'da.
