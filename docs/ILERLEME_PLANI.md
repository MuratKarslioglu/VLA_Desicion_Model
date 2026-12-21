# 4 Kişilik İlerleme Planı

> Çerçeve: Öğrenme odaklı, teslim tarihi yok. Plan **8 hafta** sürecek şekilde yazıldı; başlangıç
> haftasını takım seçer (örnek: 4 Ocak 2027). Görev ayrıntıları ve kabul ölçütleri için
> [PLAN.md](../PLAN.md), Jetson Orin Nano üzerinde çalışan basit bir "görüntüden iniş yeri seçme"
> modeli hedefi için [README.md](../README.md).

## 1. Roller

Dört rol var. Roller **sahiplik** demektir, "yalnız o yapar" demek değil: herkes bir başkasının işini
gözden geçirir (bkz. 5. Çalışma kuralları).

| Rol | Kişi | Sahip olduğu faz | Ana çıktı |
|---|---|---|---|
| **A · Veri ve Simülasyon** | _isim yaz_ | F1 | Etiketli, bölünmüş, tekrarlanabilir veri seti |
| **B · Baseline ve Klasik ML** | _isim yaz_ | F2 | Baseline merdiveni (B0–B3) sonuçları |
| **C · Derin Modeller ve Karşılaştırma** | _isim yaz_ | F3 | 5–6 modelin adil karşılaştırma tablosu |
| **D · Jetson, Dağıtım ve Rapor** | _isim yaz_ | F4, F5, entegrasyon | Jetson ölçümleri, nihai rapor, tekrarlanabilirlik |

Ek sorumluluklar (rotasyonlu olabilir): **toplantı notları** ve **PLAN.md güncelliği** (haftalık
dönüşümlü).

## 2. Bağımlılık haritası

```
Hafta 1 (herkes: öğrenme + F0) ──► A: veri ──► B: baseline ──► C: karşılaştırma ──► D: Jetson ──► rapor
                                      │                                                ▲
                                      └───── D: ONNX/TensorRT hattını sentetik veriyle önceden hazırlar ─┘
```

**Kritik kural:** D, A'nın gerçek verisini beklemez. D, defter 04'teki ONNX hattını ve
`scripts/jetson_benchmark.py`'yi **sentetik veriyle** erkenden Jetson'da dener. Böylece donanım
sorunları (JetPack, TensorRT sürümü, güç modu) 6. haftada değil 2. haftada ortaya çıkar.

## 3. Haftalık plan

Her hafta sonunda bir **çıktı** (artifact) vardır. Çıktısı olmayan hafta tamamlanmış sayılmaz.

### Hafta 1 · Ortak öğrenme ve problem tanımı (herkes)
| Kim | İş | Çıktı |
|---|---|---|
| Herkes | `notebooks/00`–`04`'ü sırayla çalış, "Kendini sına" sorularını yanıtla | Herkesin 1 sayfalık özet notu |
| Herkes | **F0.1–F0.3**: formülasyon (A/B), güvenlik tanımı, ölçütler ve gecikme bütçesi kararı | `PLAN.md`'de kilitlenmiş kararlar |
| D | Jetson'a erişimi doğrula (JetPack sürümü, `trtexec`, `tegrastats`) | Cihaz bilgi notu |

**Toplantı (90 dk):** herkes defterlerden bir kavramı 5 dakikada anlatır. Açık kararlar kapanır.

### Hafta 2 · Veri hattı ve Jetson ön hazırlığı
| Kim | İş | Çıktı |
|---|---|---|
| A | **F1.1** Simülasyon çıktılarını incele, defter 01 §8 tablosunu doldur; **F1.2** veri toplama betiği | `scripts/` altında tek komutla çalışan toplayıcı |
| B | Defter 02'yi gerçek veri biçimine uyarla (`cell_features`, yükleyiciler) | Yükleyici + birim testleri (sentetik veriyle) |
| C | Defter 03'ü `PRETRAINED=True` ile Colab'da dene (`/colab`); eğitim betiğini `scripts/` altına çıkar | Colab'da çalışan eğitim betiği |
| D | Sentetik modellerle ONNX → TensorRT FP16 → `jetson_benchmark.py` zincirini Jetson'da çalıştır | `results/jetson_results.json` (sentetik model, *dış ön deneme* olarak etiketli) |

### Hafta 3 · Veri tamamlanır
| Kim | İş | Çıktı |
|---|---|---|
| A | **F1.3** etiketleme + sahne bazlı bölme (sızıntısız), **F1.4** veri kontrol sayfası | `data/` + `docs/veri_raporu.md` |
| B | B0/B1 baseline'ları gerçek veriyle | tablo satırları |
| C | Model kodunu gerçek veri boyutlarına uyarla, hızlı deneme koşusu | çalışan hat |
| D | INT8 kalibrasyon hattını sentetik veriyle dene | not: INT8 doğruluk kaybı |

**Kapı 1 (hafta sonu):** veri raporu herkesçe onaylandı mı? Onaylanmadan B ve C gerçek veriyle sonuç üretmez.

### Hafta 4 · Baseline merdiveni
| Kim | İş | Çıktı |
|---|---|---|
| B | **F2.1–F2.4**: B0, B1, B2 (Ridge/Orman), B3 (küçük CNN) | `results/baseline_results.json` + defter |
| A | Veri artırma (ayna dahil, etiket çevrilerek), sahne çeşitliliği (ışık/doku) | artırma modülü + test |
| C | Önceden eğitilmiş omurga denemeleri (dondurulmuş vs ince ayar) | ön sonuçlar |
| D | Ön işleme + uçtan uca gecikme ölçümü (model + normalize) | ölçüm notu |

**Kapı 2:** Baseline tablosu paylaşıldı. Üst basamak alttakini geçmiyorsa C'nin işi gözden geçirilir (defter 02 kuralı).

### Hafta 5–6 · Karşılaştırma
| Kim | İş | Çıktı |
|---|---|---|
| C | **F3.2–F3.3**: tüm modeller, 3 tohum, aynı bütçe | `results/comparison_results.json` |
| B | **F3.4** hata analizi: en kötü kararlar, hata kategorileri | `docs/hata_analizi.md` |
| A | Zor senaryo test seti (alacakaranlık, çok kaya, derin krater) | ikinci test seti |
| D | Eğitilmiş ağırlıkları ONNX'e aktar, tüm modelleri Jetson'da FP32/FP16 ölç | `results/jetson_results.json` |

**Kapı 3:** Model listesi donduruldu. Bundan sonra yeni model eklenmez.

### Hafta 7 · Dağıtım ve doğruluk-hız dengesi
| Kim | İş | Çıktı |
|---|---|---|
| D | **F4.2–F4.4**: INT8 (gerekirse), güç/sıcaklık kaydı, doğruluk-hız grafiği | grafik + tablo |
| C | INT8/FP16 sonrası doğruluğu yeniden ölç | doğruluk kaybı tablosu |
| A, B | Rapor bölümleri: veri, baseline, hata analizi | bölüm taslakları |

### Hafta 8 · Rapor ve kapanış
| Kim | İş | Çıktı |
|---|---|---|
| D | **F5.1** nihai rapor entegrasyonu, **F5.2** sonraki adım önerisi | rapor |
| Herkes | Çapraz gözden geçirme, tekrarlanabilirlik denemesi (temiz kurulumla bir sonucu yeniden üret) | onay listesi |
| Herkes | Retrospektif (ne öğrendik, neyi farklı yapardık) | `docs/retro.md` |

## 4. Toplantı düzeni

| Toplantı | Süre | Sıklık | İçerik |
|---|---|---|---|
| Haftalık senkron | 30 dk | haftada 1 | Herkes: bu hafta bitirdim / sıradaki / **engel**. PLAN.md güncellenir |
| Kapı toplantısı | 45 dk | 3 kez (hafta 3, 4, 6 sonu) | Çıktıyı göster, onayla veya geri gönder |
| Mini anlatım | 15 dk | haftada 1 (rotasyon) | Biri öğrendiği bir şeyi anlatır (öğrenme amacı) |

## 5. Çalışma kuralları

1. **Tek doğruluk kaynağı:** `PLAN.md`. Bir görevi bitirince kutuyu `[x]` yap ve kanıt yolunu yaz
   (`✓YYYY-MM-DD kanıt: results/...`). Kanıt yoksa `[>]` kalır.
2. **Test setine dokunma.** Model seçimi doğrulama setiyle yapılır. Test yalnızca nihai tablo içindir.
3. **Aynı protokol:** Aynı veri bölmesi, aynı ölçütler (`vad_lib/train.py: decision_metrics`),
   en az 3 tohum. Tek tohumla "A, B'den iyi" denmez.
4. **Her sonuç bir dosyadır:** `results/*.json` içine yazılır. Ekran görüntüsü kanıt sayılmaz.
5. **Çapraz inceleme:** Her çıktıyı, sahibi dışında bir kişi gözden geçirir. Rotasyon: A→B, B→C, C→D, D→A.
6. **Colab:** Eğitim `/colab` ile Colab'da yapılır; Mac'te GPU işi yapılmaz. Bitince çalışma zamanını kapat.
7. **Uydurma sayı yok.** Jetson ölçümü yoksa tablo "ölçülmedi" der.
8. **Engel 24 saatten uzun sürerse** haftalık toplantıyı bekleme, takıma yaz.

## 6. Arayüz sözleşmeleri (kişiler arası "tak-çalıştır")

| Kimden → Kime | Sözleşme |
|---|---|
| A → B, C | `X` (n,3,96,96) float32 [0,1], `hazards` (n,9) float32, `y` (n,) int64. Bölme: sahne bazlı train/val/test |
| B, C → D | `state_dict` dosyası + `vad_lib.models.build_model(name)` adı. D bu çiftle ONNX'e aktarır |
| C, D → rapor | Sonuç JSON şeması: `model`, `precision`, `median_ms`, `p95_ms`, `fps`, `test_top1`, `test_regret`, `test_safe_rate` |

Sözleşme değişecekse **önce takıma yazılır**, sonra kod değişir.

## 7. Riskler

| Risk | Olasılık | Etki | Önlem |
|---|---|---|---|
| Jetson'a erişim gecikir | orta | yüksek | D, hafta 1–2'de erişimi doğrular; yedek: `trtexec` komutlarını ve betiği önceden hazır tut |
| Simülasyon çıktıları beklenenden farklı | orta | yüksek | A, hafta 2'de çıktı tablosunu yazar; formülasyon (A/B) o zaman kesinleşir |
| Veri sızıntısı | düşük | çok yüksek | Sahne bazlı bölme, A'nın veri raporunda açıkça belgelenir |
| Tek tohumla yanlış sonuç | yüksek | orta | Kural 3; 3 tohum zorunlu |
| INT8 doğruluğu çöker | orta | orta | Önce FP16; INT8'de temsili kalibrasyon verisi, sonrasında yeniden ölçüm |
| Bir kişi bloklanır | orta | orta | Kural 8; çapraz inceleme sayesinde herkes birbirinin işini bilir |
| BatchNorm/eval gibi sessiz eğitim hataları | orta | orta | Defter 03'teki dersi oku; "eğitim kaybı düşüyor, doğrulama sabit" ise önce BN'den şüphelen |

## 8. Bitti tanımı (Definition of Done)

Bir iş şunların **hepsi** doğruysa biter:

- [ ] Kod çalışıyor ve temiz kurulumda yeniden çalıştırılabiliyor
- [ ] Sonuç `results/` altında bir dosya olarak duruyor
- [ ] Tohum/ayar bilgisi dosyanın içinde kayıtlı
- [ ] Bir başka kişi gözden geçirdi
- [ ] `PLAN.md` kutusu kanıtla işaretlendi

## 9. Hafta 1 öğrenme kontrol listesi

Her kişi bu soruları yazılı yanıtlayabiliyor olmalı (defterlerdeki "Kendini sına" bölümlerinden):

- [ ] Algı → karar → eylem döngüsünü çizebiliyorum (00)
- [ ] `top1` ile `regret` farkını ve neden ikisine de baktığımızı açıklayabiliyorum (00, 02)
- [ ] Etiketin neden görüntüden değil gizli haritadan geldiğini söyleyebiliyorum (01)
- [ ] Veri sızıntısını ve bu projede nasıl önlendiğini anlatabiliyorum (01)
- [ ] Baseline merdiveninin neden önemli olduğunu savunabiliyorum (02)
- [ ] Adil karşılaştırma protokolünü sayabiliyorum (03)
- [ ] ONNX → TensorRT akışını ve ölçüm kurallarını (ısınma, batch=1, p95) biliyorum (04)
