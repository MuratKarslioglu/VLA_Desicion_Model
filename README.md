# VLA_Desicion · Jetson için Basit Görsel Karar Modeli (Visual Action Decision)

**Soru:** Karmaşık yöntemlere girmeden, görüntüden bir eylem kararı (burada: *Ay'da iniş yeri seçimi*)
veren küçük bir model **Jetson Orin Nano'da** ne kadar iyi ve ne kadar hızlı çalışır? Önce sade bir
**baseline** bulur, sonra karşılaştırma modellerini aynı koşullarda ölçeriz.

> **Durum:** Öğrenme defterleri ve sentetik arazi üzerinde ilk baseline çalışıyor.
> **Henüz yapılmadı:** gerçek simülasyon verisi ile eğitim ve **Jetson ölçümü**. Bu README'deki
> sayılar sentetik veriden gelir ve *kanıt değil, hazırlıktır* (bkz. [Sonuçlar](#sonuçlar)).

## İçindekiler
1. [Problem ve kapsam](#problem-ve-kapsam)
2. [Hızlı başlangıç](#hızlı-başlangıç)
3. [Öğrenme yolu (defterler)](#öğrenme-yolu-defterler)
4. [Klasör yapısı](#klasör-yapısı)
5. [Yöntem](#yöntem)
6. [Sonuçlar](#sonuçlar)
7. [Colab ve Jetson'da çalıştırma](#colab-ve-jetsonda-çalıştırma)
8. [Ekip çalışması](#ekip-çalışması)
9. [Tekrarlanabilirlik](#tekrarlanabilirlik)
10. [Sık sorulanlar](#sık-sorulanlar)

## Problem ve kapsam

| | |
|---|---|
| **Görev** | Arazi görüntüsünden en güvenli iniş yerini seçmek |
| **Girdi** | Tek kare, 96×96 RGB (şimdilik sentetik; sonra simülatör karesi) |
| **Çıktı** | 3×3 ızgaranın 9 hücresinden biri |
| **Güvenlik tanımı** | hücre tehlikesi = 0,45·eğim + 0,35·kaya oranı + 0,20·krater oranı; `< 0.30` güvenli |
| **Hedef cihaz** | NVIDIA Jetson Orin Nano |
| **Kapsam dışı** | Büyük VLA'lar (OpenVLA, RT-2…), dil komutu, pekiştirmeli öğrenme, çok kareli planlama |
| **İlke** | Çılgın mimari yok. Anlaşılır yöntem, adil karşılaştırma, dürüst ölçüm |

Ay yalnızca örnek senaryodur; aynı çerçeve başka görsel karar görevlerine taşınabilir.

## Hızlı başlangıç

```bash
cd VLA_Desicion
python3.12 -m venv .venv && source .venv/bin/activate     # veya: uv venv --python 3.12 .venv
pip install -r requirements.txt
python -m ipykernel install --user --name vad --display-name "VAD (Python 3)"
jupyter lab notebooks/
```

Defterleri **sırayla** aç: `00` → `04`. Hepsi CPU'da (Mac'te MPS'te) birkaç dakikada çalışır; GPU gerekmez.

## Öğrenme yolu (defterler)

| Defter | Konu | Çıktı / ne öğrenilir | Süre |
|---|---|---|---|
| [00 giriş](notebooks/00_giris_karar_modelleri.ipynb) | Karar modeli nedir, VLA'dan farkı, model aileleri, formülasyon A/B, ölçütler | Akış şemaları; `top1`/`regret` farkı | ~45 dk |
| [01 veri ve etiket](notebooks/01_veri_ve_etiket.ipynb) | Sentetik arazi, gizli harita → görüntü, etiket nasıl üretilir, sızıntı, doğru veri artırma | Veri üretimi ve bölme mantığı | ~60 dk |
| [02 baseline merdiveni](notebooks/02_baseline_merdiveni.ipynb) | Rastgele → kural → klasik ML → küçük CNN, aşırı öğrenme, hata analizi | `results/baseline_results.json` | ~75 dk |
| [03 karşılaştırma](notebooks/03_karsilastirma_modelleri.ipynb) | SmallCNN, MobileNetV3, EfficientNet-B0, ResNet18; adil protokol, Pareto | `results/comparison_results.json` | ~75 dk |
| [04 Jetson dağıtımı](notebooks/04_jetson_dagitim.ipynb) | ONNX, TensorRT FP16/INT8, ölçüm protokolü | `results/onnx/*.onnx` (defter çalışınca üretilir, eğitilmemiş ağırlık), Jetson komutları | ~60 dk |

Her defterin sonunda **Kendini sına** ve **Alıştırmalar** vardır. Öğrenme orada olur.

## Klasör yapısı

```
VLA_Desicion/
├── README.md                  bu dosya
├── PLAN.md                    görev planı (tek doğruluk kaynağı, /rapor ile okunur)
├── requirements.txt
├── notebooks/                 00–04 öğrenme defterleri (çıktılarıyla birlikte)
├── vad_lib/                   ortak kütüphane
│   ├── terrain.py             sentetik arazi, tehlike ve etiket
│   ├── models.py              SmallCNN, torchvision omurgaları, ızgara kafası
│   ├── train.py               eğitim, ölçütler (decision_metrics), gecikme ölçümü
│   └── diagrams.py            akış diyagramı ve ızgara çizicileri
├── scripts/
│   └── jetson_benchmark.py    Jetson'da ONNX/TensorRT gecikme ölçümü (JSON'a yazar)
├── docs/
│   └── ILERLEME_PLANI.md      4 kişilik 8 haftalık plan, roller, kurallar
└── results/                   baseline_results.json, comparison_results.json, onnx/, jetson_results.json
```

## Yöntem

**Izgara kafası.** Her model aynı çıktıyı verir: omurga → 3×3 havuz → 1×1 evrişim → 9 puan.
Yalnızca omurga değişir, bu da karşılaştırmayı adil kılar.

**Baseline merdiveni.** Her basamak bir öncekini *anlamlı biçimde* geçmiyorsa üst basamağa çıkılmaz:

| Basamak | Yöntem |
|---|---|
| B0 | rastgele, çoğunluk hücresi |
| B1 | kural: en az kenar enerjili hücre (öğrenme yok) |
| B2 | hücre özellikleri + Ridge / Rastgele Orman (yama puanlama) |
| B3 | sıfırdan küçük CNN (çapraz entropi ve yumuşak hedef) |
| Karşılaştırma | MobileNetV3-Small, EfficientNet-B0, ResNet18 (± önceden eğitilmiş) |

**Ölçütler** (`vad_lib.train.decision_metrics`)

| Ölçüt | Anlamı | İyi yön |
|---|---|---|
| `top1` | tam en iyi hücreyi seçti | yüksek |
| `top2` | en iyi hücre ilk iki seçimde | yüksek |
| `regret` | seçilen − en iyi hücre tehlikesi | düşük |
| `safe_rate` | seçilen hücre güvenli eşiğin altında | yüksek (tavan ≈ 0,95; sahnelerin ~%5'inde güvenli hücre yok) |
| `median_ms`, `p95_ms`, `fps` | Jetson çıkarım gecikmesi (batch=1, ısınma sonrası) | düşük / yüksek |

Aynı sahnede iki hücre neredeyse eşit güvenli olabildiği için `top1` tek başına yanıltıcıdır; bu yüzden
`regret` ve `safe_rate` birlikte raporlanır.

## Sonuçlar

> ⚠️ **Kapsam uyarısı.** Aşağıdaki tüm sayılar **sentetik arazi**, **tek tohum**, **sıfırdan eğitim**
> (önceden eğitilmiş ağırlık yok) ve kısa eğitimle elde edildi. Gecikme bu geliştirme makinesinin
> CPU'sundadır, **Jetson değildir**. Sıralamalar küçük veri ve tek tohumla gürültülü olabilir.
> Gerçek bulgular F1–F4 tamamlanınca bu bölümde değiştirilecek.

**Baseline merdiveni** (test, 500 sahne, `results/baseline_results.json`)

| Basamak | top1 | top2 | regret ↓ | safe_rate |
|---|---|---|---|---|
| B0 rastgele | 0,100 | 0,210 | 0,156 | 0,506 |
| B0 çoğunluk | 0,110 | 0,248 | 0,144 | 0,498 |
| B1 kural (öğrenme yok) | 0,692 | 0,880 | 0,006 | 0,916 |
| B2 Ridge | 0,742 | 0,900 | 0,004 | 0,922 |
| B2 Rastgele Orman | 0,684 | 0,886 | 0,006 | 0,922 |
| B3 küçük CNN (CE) | 0,686 | 0,876 | 0,008 | 0,906 |
| B3 küçük CNN (yumuşak hedef) | **0,752** | **0,914** | **0,003** | **0,926** |

**Karşılaştırma** (test, `results/comparison_results.json`)

| Model | Parametre | CPU ms | top1 | regret ↓ | safe_rate |
|---|---|---|---|---|---|
| small_cnn | 0,14 M | 0,57 | 0,744 | 0,003 | 0,930 |
| resnet18 | 11,2 M | 3,02 | 0,706 | 0,004 | 0,920 |
| efficientnet_b0 | 4,0 M | 3,65 | 0,584 | 0,012 | 0,902 |
| mobilenet_v3_small | 0,9 M | 1,90 | 0,542 | 0,015 | 0,884 |

**Bu sayılardan çıkarılabilecekler (ve çıkarılamayacaklar)**

- Hiç öğrenmeyen basit bir kural bile tabanın çok üzerinde (top1 ≈ 0,69). Görüntüde basit ve gerçek bir
  sinyal var; baseline'ın yüksek olması *sentetik verinin kolaylığını* da yansıtır.
- Ridge, kural ve yumuşak hedefli CNN **birbirine yakın**. Bu veride CNN'in avantajı küçük; bu bir
  hipotezdir ve gerçek simülasyonda test edilecek.
- Yumuşak hedef (hücre tehlikelerinden üretilen dağılım), çapraz entropiye göre belirgin iyileşme
  sağladı. Etiket gürültüsü olan karar problemlerinde denemeye değer.
- Büyük omurgalar (özellikle önceden eğitilmemiş) burada küçük CNN'i geçemedi. Bu **"büyük kötüdür"
  anlamına gelmez**: önceden eğitilmiş ağırlıkla ve daha fazla veriyle sonuç değişebilir (Colab'da
  `PRETRAINED=True`).
- **Jetson hakkında hiçbir şey söylenemez.** Ölçüm F4.3'te yapılacak.

## Colab ve Jetson'da çalıştırma

**Eğitim (Colab, GPU).** Mac'te GPU işi çalıştırılmaz. Projeyi Colab'a göndermek için Claude Code içinde:

```
/colab /Users/mrt44/Desktop/VLA_Desicion
```

Defter 03'te `PRETRAINED = True`, `EPOCHS = 15`, `SEEDS = [0, 1, 2]` yap. Bittiğinde çalışma zamanını kapat.

**Jetson Orin Nano.**

```bash
sudo nvpmodel -m 0 && sudo jetson_clocks                  # güç modunu ve saatleri sabitle
python3 scripts/jetson_benchmark.py --onnx results/onnx/small_cnn.onnx --provider tensorrt --fp16
python3 scripts/jetson_benchmark.py --onnx results/onnx/small_cnn.onnx --provider cuda
tegrastats --interval 500 --logfile results/tegrastats_small_cnn.log   # ayrı terminalde
```

Sonuçlar `results/jetson_results.json` dosyasına eklenir; defter 04 §5 grafiği bu dosyadan çizer.

## Ekip çalışması

4 kişilik, 8 haftalık plan, roller (A veri, B baseline, C karşılaştırma, D Jetson/rapor), kapı
toplantıları ve çalışma kuralları: [docs/ILERLEME_PLANI.md](docs/ILERLEME_PLANI.md).
Görevler ve kabul ölçütleri: [PLAN.md](PLAN.md).

Özet kurallar: test setine dokunma · en az 3 tohum · her sonuç `results/` altında bir dosya ·
her çıktıyı başkası inceler · Jetson ölçümü yoksa "ölçülmedi" yaz.

## Tekrarlanabilirlik

- Veri tohumları sabit: eğitim `seed=1`, doğrulama `seed=2`, test `seed=3` (`vad_lib.terrain.make_dataset`).
- Bölme **sahne bazlıdır**; aynı sahnenin kopyaları farklı bölmelere düşmez.
- Eğitim tohumu `fit(..., seed=)` ile verilir. MPS/CUDA'da bit düzeyinde aynı sonuç garanti edilmez;
  küçük farklar beklenir, bu yüzden en az 3 tohum raporlanır.
- Defterler çıktılarıyla birlikte saklanır; temiz kurulumda baştan çalıştırıp aynı şekilleri
  üretebilmelisin (Bitti Tanımı, `docs/ILERLEME_PLANI.md` §8).

## Sık sorulanlar

**Neden gerçek simülasyon yerine sentetik arazi?** Mantığı (etiket üretimi, sızıntı, ölçütler,
Jetson hattı) simülasyon gelmeden öğrenmek ve hattı uçtan uca denemek için. Gerçek veri gelince
`make_scene` yerine simülatör çıktısı girer (bkz. defter 01 §8).

**Neden büyük bir VLA yok?** Hedef cihaz Jetson Orin Nano ve amaç anlaşılır baseline. Karmaşık
yöntemin değeri ancak sade yöntemin tavanı bilindiğinde ölçülebilir.

**`top1` düşük görünüyor, kötü mü?** Hayır. İki hücre sıklıkla neredeyse eşit güvenlidir; `regret` ve
`safe_rate`'e bak (defter 00 §5, defter 01 §5).

**Eğitim kaybı düşüyor ama doğrulama sabit.** Önce BatchNorm/`eval()` sorununu şüphelen (defter 03'teki
"BatchNorm tuzağı").

**Jetson'da `pip install torch` çalışmıyor.** JetPack'in kendi PyTorch/TensorRT paketlerini kullan;
`requirements.txt` yalnızca Mac/Colab içindir.
