# AGENTS — Sepsis-Son Proje Konsepti ve Temel Kurallar

Bu dosya, `sepsis-son` repo'sunda calisan AI agent'lari icin proje konseptini ve degismez kurallari tanimlar. Tum oturumlarda otomatik olarak okunur.

## Proje Vizyonu

PhysioNet 2019 ICU veri seti uzerinde sepsis erken tahmin sistemi: 9 fazlik bir surec, 9 model (5 ML + 3 DL + 1 Transformer), interaktif frontend demo (snapshot + window inference + canli SHAP top-5) ve research-grade tez ciktisi.

Detayli planlar:
- [`PLAN_Genel.md`](PLAN_Genel.md) — 9-faz yol haritasi
- [`IMPLEMENTATION_TRACKER.md`](IMPLEMENTATION_TRACKER.md) — faz bazli takip
- [`phases/`](phases/) — ana fazlar `faz_01`–`faz_09`; gelecekteki paralel deney taslaklari [`phases/parallel_future/`](phases/parallel_future/) (`faz_A1`–`faz_A5`), uygulama baslayinca cikti `adim_A*_YYYY-MM-DD/`

## Iletisim Dili

- **Tum yanitlar Turkce** yazilir (kullanici tercihi).
- Kod degiskenleri, fonksiyon isimleri, dosya isimleri **Ingilizce**.
- Yorum ve docstring **Turkce** (her fonksiyon icin docstring zorunlu — kullanici kurali).
- Dosya iclerindeki rapor (`rapor.md`, tezde yer alacak metinler) **Turkce**.

## Veri ve Kapsam

- **Veri seti**: PhysioNet 2019 (`data/raw/training_setA/B`). MIMIC-III/IV kapsam disi.
- **Model seti**: 9 model
  - ML: Logistic Regression + Random Forest + XGBoost + GradientBoosting + GaussianNB
  - DL: LSTM + GRU + BiGRU+Attention
  - Transformer: Temporal Transformer
- **Kapsam disi**: GA/PSO optimizasyon, Kalibrasyon (DCA/PR-CI/stabilite), LightGBM, CatBoost, Stacking, SMOTE.
- **GridSearchCV**: yalniz XGBoost icin minimal grid (3×2=6 kombinasyon).
- **Horizon**: Ana production ufku **h=6 saat** (`HorizonLabel`, backend `snapshot_*.pkl`). **h=0** (anlik `SepsisLabel`, Faz 4.5/4.7, backend `current_*.pkl`) ve **h=24** (Faz 4.7, `processed_setAB_h24.csv`, backend `horizon24_*.pkl`) karsilastirma icin egitildi. **Window**: 24. **Stride**: 6. **Feature sayisi**: 18 (`feature_stats.json`'da tanimli).

## Kaynak Kod ve Varlik Politikasi

`sepsis-final/` altindaki onceki calismalar **referans havuzu**dur; dogrudan bagimlilik degildir.

- `sepsis-final/src/`, `sepsis-final/experiments/`, `sepsis-final/scripts/` dosyalari **degistirilmez**.
- `sepsis-son` icinden bu modullere runtime import/cagri yapilmaz.
- Hazir bir cozum dogruysa:
  1. once incelenir,
  2. sonra `sepsis-son` altina kopyalanir/uyarlanir,
  3. proje kurallarina gore sadeleştirilir,
  4. `rapor.md` icinde kaynagi not edilir.
- Dogru degilse veya kurallarla celisiyorsa sifirdan `sepsis-son` icinde yazilir.

Planli backend gelistirmeleri `sepsis-son/backend/` icinde yapilir (Faz 5, 7, 8).
Yeni faz kodlari **`sepsis-son/adim_X_YYYY-MM-DD/kod/`** altina yazilir.

## Yeniden Kullanim ve Karsilastirilabilirlik

- Daha once uretilmis hazir varliklar (islenmis veri, split, model `.pkl`/`.pt`) uygunluk kontrolunden sonra tekrar kullanilabilir.
- Tekrar kullanimdan once en az su dogrulamalar yapilir:
  - veri kaynagi PhysioNet 2019 mu,
  - feature sirasi 18-feature standardiyla uyumlu mu,
  - split stratejisi patient-stratified mi,
  - modelin olusturulma yontemi izlenebilir mi (provenance/log/not).
- Karsilastirma adaleti icin tum yeni testler ayni secili veri split'i uzerinde yapilir.

## Cikti Standardi (Her Faz Icin)

```text
sepsis-son/adim_X_YYYY-MM-DD/
  kod/                    # mevcut kodu cagiran wrapper script(ler)
  rapor.md                # 6-bolum Turkce: Amac/Yontem/Bulgular/Sorunlar/Kararlar/Tezde Karsiligi
  grafik_diagramlar/      # PNG 300dpi + .mmd kaynak
  ciktilar/               # JSON/CSV ham sonuclar (opsiyonel)
```

## Faz Calisma Akisi

1. Faz baslatmadan **once** `phases/faz_XX_detay.md` dosyasini oku.
2. `start-phase` skill'i ile klasor iskeletini olustur.
3. Bolum 3 (Teknik Adimlar) sirasiyla uygula.
4. Bolum 9 (Dogrulama Kriteri) checklist'ini doldur (`verify-phase` skill).
5. `IMPLEMENTATION_TRACKER.md`'de durum `DONE`, "Son Guncelleme" tarihi gir.

## Kompaktlik Ilkesi (No Over-Engineering)

- Hedef: universite bitirme tezi seviyesi, hizli ve dogru sonuc.
- Gereksiz yeni katman, framework, mikro-servis, asiri soyutlama eklenmez.
- En kisa calisir yol tercih edilir: az dosya, net sorumluluk, tekrar kullanilabilir sade kod.
- Her fazda "minimum gerekli cikti" once tamamlanir, sonra iyilestirme yapilir.

## Calisma Ortami (macOS)

Backend baslatirken **zorunlu** env:

```bash
KMP_DUPLICATE_LIB_OK=TRUE \
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
uvicorn backend.app.main:app --port 8000
```

Bu env yoksa libomp segfault olur.

## Frontend Demo Hedefi

Backend ozellikleri frontend'te interaktif olarak gosterilebilir olmalidir:
- `/simulator` — 5 ML snapshot + 4 DL window (canli)
- `/aciklanabilirlik` — SHAP global + attention heatmap + LIME embed
- `/predict/snapshot` her cevapta canli `shap_top5` (XGBoost TreeExplainer)
- `/predict/window` 4 DL modeli (sentetik 24h tile) + BiGRU attention agirliklari

## Daha Fazlasi

- Detayli kategorize kurallar: [`.cursor/rules/`](.cursor/rules/)
- Yeniden kullanilabilir is akislari: [`.cursor/skills/`](.cursor/skills/)
