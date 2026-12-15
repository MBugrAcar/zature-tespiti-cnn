# DENETIM

Gece denetiminin notları. Her madde tarih-saatli. Uygulanan maddeleri DURUM.md'ye yaz.

## 2026-12-15 01:15 — Poster düzeltmeleri (kurallarda ihlal yok, iş iyi)

Bilimsel taraf temiz: test tek kez açılmış, seçimler önceden yazılmış kurallarla
val'de yapılmış, sızıntı yok, hazır ağırlık yok. Aşağıdakiler yalnız poster ve
sunum kalitesiyle ilgili. Hiçbiri yeni deney veya test kümesine yeniden erişim
gerektirmez; sayıları yine yalnız results.json'dan al.

1. **Şekil 1 (mimari şeması) taşıyor.** "Conv128", "Conv256", "Dropout"
   kutularında yazı kutu kenarına taşıyor/kesiliyor. Kutuları genişlet ya da
   yazıyı küçült; oklar kutuların arasında görünsün. PNG'de tekrar kontrol et.

2. **Başlık bulguyu söylemiyor.** Örnek posterdeki gibi bulgu cümlesi olsun.
   Öneri: "Sıfırdan Eğitilen CNN Zatürreyi Neredeyse Hiç Kaçırmadı,
   Normal Röntgenleri Karıştırdı" (veya benzeri, results.json'la uyumlu,
   2 satırı geçmeyen bir cümle).

3. **Şekil 2 (GUI ekran görüntüsü) okunamıyor.** A2 baskıda yazılar ~2 mm.
   Ekran görüntüsünü yalnız önemli kısma kırp (yüklenen röntgen + tahmin +
   olasılık çubuğu + Grad-CAM) ya da tarayıcı yakınlaştırması ~150–200% ile
   yeniden al. Gerekirse Şekil 2'yi biraz büyüt.

4. **Tartışma çok kısa, val→test düşüşünün nedeni yok.** K11'deki nedenleri
   1–2 cümleyle ekle: val eğitimle aynı kaynaktan ayrıldı (hasta düzeyinde
   ayrım doğrulanamadı), test ayrı kaynak kümesi ve sınıf oranı farklı
   (%74 → %62,5); ROC-AUC 0,992 yüksek olduğundan sıralama iyi, sorun
   aşırı güven/kalibrasyon ve eşik. Kaynaklar kutusunun altında boşluk var,
   sütunu dengelemek için kullanılabilir.

5. "Lojistik reg. 32,8 B" → "32,8 bin" yaz (B, milyar sanılabilir).
   MLP ve CNN için "M" yerine "mn" ya da tablo altına "B: bin, M: milyon"
   notu ekle.

6. Değişikliklerden sonra poster.pdf ve poster.png'yi yeniden üret, taşma
   denetimini ve sayı karşılaştırmasını yeniden çalıştır, DURUM.md'ye yaz.
