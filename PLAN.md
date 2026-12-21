---
proje: VLA_Desicion
amac: Jetson Orin Nano'da gerçek zamanlı çalışan, basit ve anlaşılır bir görüntüden iniş yeri seçme (Visual Action Decision) modeli için baseline ve karşılaştırma çalışması
tur: kod
son_guncelleme: 2026-12-21
surum: 2
---

# VLA_Desicion · PLAN

> Çerçeve: Öğrenme odaklı, teslim tarihi yok. Çılgın mimari yok; anlaşılır yöntemlerle önce baseline.
> Görev: İniş yeri seçimi (Ay ortamı örnek, tek senaryo değil). Veri: mevcut simülasyon. Cihaz: Jetson Orin Nano.
> Ekip: 4 kişi (roller A veri · B baseline · C karşılaştırma · D Jetson/rapor). Ayrıntı: docs/ILERLEME_PLANI.md
> Büyük VLA'lar (OpenVLA, RT-2 vb.) kapsam dışı; yalnızca raporda "neden yok" notu.

## F0 Problem tanımı (hedef: esnek)
> özet: Girdi, çıktı, ölçütler ve gecikme bütçesi yazılı ve sabit
- [ ] F0.1 Formülasyonu seç [S] kabul: aday seçenekler karşılaştırılıp biri kilitlendi. A) Görüntüyü NxN ızgaraya böl, en güvenli hücreyi seç (sınıflandırma). B) Yama başına güvenli/güvensiz puanı, en yüksek puanlı yama seçilir
- [ ] F0.2 Güvenlik etiketi tanımı [S] kabul: "güvenli iniş yeri" kuralı yazılı (eğim, kaya yoğunluğu, krater, gölge). Simülasyondan otomatik üretilebiliyor
- [ ] F0.3 Ölçütler ve bütçe [S] kabul: doğruluk/top-k, güvenli seçim oranı; Jetson'da hedef gecikme ve FPS sayısal olarak yazıldı
- [x] F0.4 Öğrenme defterleri (00-04) [L] ✓2026-12-21 kanıt: notebooks/ (çıktılarıyla çalıştırıldı, hata 0)
- [x] F0.5 4 kişilik ilerleme planı [M] ✓2026-12-21 kanıt: docs/ILERLEME_PLANI.md
- [x] F0.6 README [M] ✓2026-12-21 kanıt: README.md
- [ ] F0.7 Herkes defterleri çalıştırıp kontrol listesini yanıtladı [M] kabul: docs/ILERLEME_PLANI.md §9, dört kişide de işaretli

## F1 Veri ve simülasyon (hedef: esnek)
> özet: Etiketli, bölünmüş ve tekrarlanabilir veri seti
- [ ] F1.1 Simülasyon ortamını incele [S] kabul: hangi simülatör, hangi sensörler, hangi çıktılar not edildi · sorumlu: A
- [ ] F1.2 Veri toplama betiği [M] kabul: tek komutla N örnek üretiyor, tohum sabit · sorumlu: A
- [ ] F1.3 Etiketleme ve bölme [M] kabul: train/val/test ayrımı, test setinde farklı arazi/ışık var · sorumlu: A
- [ ] F1.4 Veri kontrolü [S] kabul: sınıf dağılımı ve örnek görseller bir sayfada · sorumlu: A

## F2 Baseline merdiveni (hedef: esnek)
> özet: Basitten karmaşığa 4 basamak, hepsi aynı veri ve ölçütle
- [ ] F2.1 Trivial baseline: rastgele ve çoğunluk [S] kabul: test skoru kaydedildi · sorumlu: B
- [ ] F2.2 Klasik: düşük çözünürlük piksel/HOG + lojistik regresyon veya rastgele orman [M] kabul: test skoru kaydedildi · sorumlu: B
- [ ] F2.3 Sıfırdan küçük CNN [M] kabul: eğitim eğrisi ve test skoru kaydedildi (Colab) · sorumlu: B
- [ ] F2.4 Önceden eğitilmiş küçük omurga + MLP kafa (dondurulmuş, sonra ince ayar) [M] kabul: iki varyantın skoru kaydedildi (Colab) · sorumlu: B

## F3 Karşılaştırma modelleri (hedef: esnek)
> özet: Adil koşullarda 5-6 model, tek tablo
- [ ] F3.1 Model listesini kilitle [S] kabul: önerilen liste (küçük CNN, ResNet18, MobileNetV3-Small, EfficientNet-B0, kare yığınlı CNN, opsiyonel MobileViT) onaylandı · sorumlu: C
- [ ] F3.2 Ortak eğitim/değerlendirme hattı [M] kabul: aynı bölme, aynı bütçe, aynı tohum sayısı · sorumlu: C
- [ ] F3.3 Tüm modelleri eğit ve değerlendir [L] kabul: sonuç tablosu results/ altında · sorumlu: C
- [ ] F3.4 Hata analizi [M] kabul: en sık hata türleri ve örnekleri yazıldı · sorumlu: B

## F4 Jetson Orin Nano ölçümü (hedef: esnek)
> özet: Doğruluk-hız dengesi grafiği
- [ ] F4.1 ONNX dışa aktarım [S] kabul: tüm modeller ONNX'e aktı, çıktıları PyTorch ile uyuşuyor · sorumlu: D
- [ ] F4.2 TensorRT FP16 (ve mümkünse INT8) [M] kabul: motorlar Jetson'da derlendi · sorumlu: D
- [ ] F4.3 Gecikme/FPS/bellek/güç ölçümü [M] kabul: her model için ölçüm tablosu, ısınma sonrası ortalama · sorumlu: D
- [ ] F4.4 Doğruluk-hız grafiği [S] kabul: tek grafikte tüm modeller · sorumlu: D

## F5 Rapor (hedef: esnek)
> özet: Ne öğrendik, sonraki adım ne
- [ ] F5.1 Sonuç raporu [M] kabul: baseline'a göre kazanç, öneri ve sınırlar yazıldı · sorumlu: D
- [ ] F5.2 Sonraki adım önerisi [S] kabul: 3 maddelik, kanıta dayalı · sorumlu: D

## Açık kararlar
- Simülatörün adı ve çıktıları (F1.1'de netleşecek)
- Formülasyon A mı B mi (F0.1)
- Jetson'a erişim: gerçek cihaz var mı, JetPack sürümü (F4 öncesi)

## Günlük
- 2026-12-21 · Plan oluşturuldu
- 2026-12-21 · Öğrenme defterleri 00-04, vad_lib, scripts/jetson_benchmark.py, README ve 4 kişilik plan hazırlandı. Defterlerdeki baseline/karşılaştırma sayıları SENTETİK veridendir ve F2/F3 kabul kanıtı DEĞİLDİR (gerçek simülasyon verisi yok). Jetson ölçümü yapılmadı. Kanıt: results/baseline_results.json, results/comparison_results.json
- 2026-12-21 · Bulgu: torchvision MobileNet/EfficientNet BatchNorm momentum=0.01 kısa eğitimde eval modunda çöküyor; vad_lib/models.py'de 0.1'e çekildi

## Değişiklik Kaydı
- 2026-12-21 · s1 · İlk plan
- 2026-12-21 · s2 · F0.4-F0.7 eklendi (öğrenme materyali, ekip planı, README); görevlere sorumlu rolleri (A-D) atandı; F3.4 sorumlusu B (hata analizi)
