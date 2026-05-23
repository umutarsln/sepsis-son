# Sepsis-Son Faz Detay Dokumanlari

Bu klasor, [`../IMPLEMENTATION_TRACKER.md`](../IMPLEMENTATION_TRACKER.md) icindeki **9 ana faz** ile birlikte, **ileride uygulanabilecek paralel deney planlari** icin [`parallel_future/`](parallel_future/) alt klasorunu referans alir. Her dosya, ilgili fazin **ne yapacagini, hangi mevcut kodu kullanacagini, hangi yeni kodu/endpoint'i ekleyecegini, ne uretecegini** tek bir referans noktasinda tanimlar.

## Klasor Icerigi

| Dosya | Faz | Konu |
|---|---|---|
| [`faz_01_detay.md`](faz_01_detay.md) | 1 | Kapsam + Altyapi + Literatur Ozeti |
| [`faz_02_detay.md`](faz_02_detay.md) | 2 | EDA (PhysioNet 2019) |
| [`faz_03_detay.md`](faz_03_detay.md) | 3 | Preprocessing Pipeline |
| [`faz_04_detay.md`](faz_04_detay.md) | 4 | Baseline ML (5 model) |
| [`faz_05_detay.md`](faz_05_detay.md) | 5 | DL (LSTM/GRU/BiGRU) + Window Inference |
| [`faz_06_detay.md`](faz_06_detay.md) | 6 | Transformer + Karsilastirma + Lead-time |
| [`faz_07_detay.md`](faz_07_detay.md) | 7 | Explainability + Canli SHAP |
| [`faz_08_detay.md`](faz_08_detay.md) | 8 | Kod Finalizasyon + Tez Derleme |
| [`faz_09_detay.md`](faz_09_detay.md) | 9 | Teslim + Sunum |

### A Serisi — Paralel deneyler (ileride uygulanacak planlar)

Detay dosyalari [`parallel_future/`](parallel_future/) alt klasorunde tutulur; henuz implementasyon kapsaminda degildir. Ozet: [`parallel_future/README.md`](parallel_future/README.md).

| Dosya | ID | Konu |
|---|---|---|
| [`parallel_future/faz_A1_detay.md`](parallel_future/faz_A1_detay.md) | A1 | Ozellik muhendisligi genisletme (18f → 24–32f) |
| [`parallel_future/faz_A2_detay.md`](parallel_future/faz_A2_detay.md) | A2 | ML kalibrasyon |
| [`parallel_future/faz_A3_detay.md`](parallel_future/faz_A3_detay.md) | A3 | Set-B dis dogrulama |
| [`parallel_future/faz_A4_detay.md`](parallel_future/faz_A4_detay.md) | A4 | Transformer standard/thorough |
| [`parallel_future/faz_A5_detay.md`](parallel_future/faz_A5_detay.md) | A5 | DL focal loss (GRU) |

Cikti klasoru (uygulama baslayinca): `adim_A1_YYYY-MM-DD` … `adim_A5_YYYY-MM-DD` (Faz 9 `adim_9_*` ile karismaz).

Paralel **Adim 10** (frozen split'e dokunmadan v2 on-isleme + SMOTETomek ML yan hatti): ana rapor repo kokunde [`../adim_10_2026-05-23/rapor.md`](../adim_10_2026-05-23/rapor.md).

## Standart Detay Dosyasi Iskeleti (9 Bolum)

Her `faz_XX_detay.md` su sabit yapiyi izler:

1. **Amac** — 1-2 cumle: bu fazda hangi soruyu cevapliyoruz
2. **Girdi & Cikti** — onceki fazdan gelen artifact + bu fazda uretilecek dosyalar
3. **Teknik Adimlar** — calistirilabilir komut seviyesinde numarali liste
4. **Kullanilacak Mevcut Kod** — `path::ClassName.method` referans tablosu (degistirilmez, yalniz cagirilir)
5. **Yeni Eklenecek Kod** — wrapper script imzalari + (varsa) yeni endpoint
6. **Backend Entegrasyonu** — endpoint tablosu veya "Bu fazda backend degisikligi yok" notu
7. **Grafik/Diagram Listesi** — `Dosya | Format | Kaynak | Tezde nereye girer`
8. **rapor.md Iskeleti** — 6 sabit Turkce baslik (Amac, Yontem, Bulgular, Sorunlar, Kararlar, Tezde Karsiligi)
9. **Dogrulama Kriteri** — DONE icin checklist

## Faz Cikti Klasor Standardi

Her faz calistirildiginda asagidaki yapida bir klasor uretilir (`adim_X` yerine paralel deneyler icin `adim_A1` … `adim_A5`):

```text
sepsis-son/adim_X_YYYY-MM-DD/
  kod/                      # mevcut kodu cagiran wrapper script(ler)
    run_<faz_adi>.py
    config.yaml             # opsiyonel parametreler
  rapor.md                  # 6-bolumlu Turkce rapor
  grafik_diagramlar/        # tez grafikleri
    <grafik>.png            # 300dpi
    <diagram>.mmd           # mermaid kaynak
    <diagram>.png           # mermaid render
  ciktilar/                 # ham sayisal sonuclar
    metrics_<model>.json
    summary_<faz>.csv
```

### Cikti Uzanti Standardi

| Tip | Uzanti | Aciklama |
|---|---|---|
| Python script | `.py` | snake_case, `run_<faz>.py` veya `analyze_<konu>.py` |
| Markdown rapor | `.md` | UTF-8, Turkce, baslik seviyeleri standart |
| Grafik | `.png` | 300dpi zorunlu (matplotlib `savefig(dpi=300, bbox_inches='tight')`) |
| Vektorel grafik | `.svg` | opsiyonel (yayin icin) |
| Diagram kaynak | `.mmd` | mermaid metin |
| Diagram render | `.png` | mermaid CLI `mmdc -i x.mmd -o x.png` |
| Sayisal sonuc | `.json` | yapilandirilmis (model metrikleri, parametreler) |
| Tablo | `.csv` | duz tablo (karsilastirma matrisi vb.) |
| Interaktif | `.html` | LIME ciktilari |
| Model | `.pkl` / `.pt` | `artifacts/models/` altinda (klasor disinda) |

## Kullanim Akisi

1. Faz baslamadan once ilgili `faz_XX_detay.md` dosyasinin **tum 9 bolumunu** oku.
2. Bolum 4'teki mevcut kod referanslarini kontrol et (kullanilan modul/sinif var mi).
3. Bolum 3'teki teknik adimlari sirayla uygula.
4. Cikti klasorunu (`sepsis-son/adim_X_YYYY-MM-DD/`) yukaridaki standarda gore olustur.
5. Bolum 9'daki dogrulama checklist'ini doldur.
6. [`../IMPLEMENTATION_TRACKER.md`](../IMPLEMENTATION_TRACKER.md) Global Takip Tablosu'nda durumu **DONE** yap, "Son Guncelleme" tarihini gir.

## Onemli Notlar

- **Veri seti**: Sadece **PhysioNet 2019** (training_setA/B). MIMIC-IV bu fazda kapsam disi.
- **Mevcut kod**: `src/`, `experiments/`, `api/`, `scripts/` altindaki kod **degistirilmez**, yalniz wrapper'larla cagirilir.
- **Backend kapsami**: Faz 4, 5, 6, 7, 8'de backend degisikligi var; Faz 1, 2, 3, 9'da yok.
- **Frontend demo amaciyla**: Faz 5 DL window inference + Faz 7 canli SHAP top-5 ozellikle frontend'te interaktif gosterim icin tasarlandi.
- **Rapor dili**: rapor.md Turkce yazilir; THESIS_DOCUMENT.md hizalamasi Bolum 8 (rapor.md "Tezde Karsiligi" basligi) ile saglanir.
