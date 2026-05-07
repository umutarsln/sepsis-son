# Adim 2 Raporu — EDA (PhysioNet 2019)

## Amac

PhysioNet 2019 Sepsis Challenge veri setinin (setA + setB, toplam 40336 hasta, 1552210 satir)
yapisal profilini cikarmak: eksik veri orani, zaman serisi uzunluk dagilimi, sepsis etiket dengesi
ve outlier varligini sayisal olarak belgeleyerek Faz 3 (Preprocessing) kararlarinin veri-temelli
olmasini saglamak.

## Yontem

- **Veri kaynagi:** `data/raw/training_setA/` (20336 PSV) + `data/raw/training_setB/` (20000 PSV)
- **Veri yukleme:** `load_psv_set(psv_dir, set_label)` — `sepsis-final/src/data/loaders.py::load_kaggle_sepsis_psv_files`
  mantigi uyarlanmis; `rich`/`tqdm` kaldirilmis, `set_label` parametresi eklenmis.
- **Provenance:** Analiz fonksiyonlari `sepsis-final/src/data/eda.py`'den kopyala-uyarla yontemiyle alinmis;
  `rich.Table`/`console.print` → `logging`; onset saati hesabi yeni ekleme.
  Grafik fonksiyonu sifirdan yazildi (referansta 4 grafik vardi; seaborn darkgrid yerine standart rcParams).
- **Parametreler:** `n_patients=None` (tam veri); Python 3.11, pandas 2.x, matplotlib 3.x, seaborn 0.13.x.
- **Calisma suresi:** ~95 saniye (40336 hasta, MacBook; tek process).

## Bulgular

### Kohort Ozeti

| Metrik | Deger |
|---|---|
| Toplam hasta | 40336 (setA: 20336, setB: 20000) |
| Toplam satir | 1552210 |
| Sepsis pozitif hasta | 2932 |
| Sepsis hasta orani | %7.27 (belirgin sinif dengesizligi) |
| Sepsis pozitif satir | 27916 (%1.80 tum satirlarin) |
| TS uzunluk medyani | 38 saat (IQR: 24–47) |
| TS uzunluk p5 / p95 | 14 / 58 saat |
| TS uzunluk min / max | 8 / 336 saat |
| Sepsis onset medyani | ICU basvurusu + 29 saat |

### En Yuksek Missing Oranli 10 Feature

| Sira | Feature | Kategori | % Missing |
|---|---|---|---|
| 1 | Bilirubin_direct | lab | 99.8 |
| 2 | Fibrinogen | lab | 99.3 |
| 3 | TroponinI | lab | 99.0 |
| 4 | Bilirubin_total | lab | 98.5 |
| 5 | Alkalinephos | lab | 98.4 |
| 6 | AST | lab | 98.4 |
| 7 | Lactate | lab | 97.3 |
| 8 | PTT | lab | 97.1 |
| 9 | SaO2 | lab | 96.5 |
| 10 | EtCO2 | vital | 96.3 |

Toplam 27 feature %80 ustu eksiklik iceriyor (41 analiz edilen feature uzerinden).

### Grafikler

| Dosya | Aciklama |
|---|---|
| `grafik_diagramlar/missing_heatmap.png` | Feature × ornek hasta eksik orani isisi haritasi |
| `grafik_diagramlar/missing_bar.png` | Feature bazli sirali eksik yuzde cubuk grafigi (kirmizi: >%80 esigi) |
| `grafik_diagramlar/length_dist.png` | ICU saat sayisi dagilimi (medyan=38h, P5=14h, P95=58h) |
| `grafik_diagramlar/label_balance.png` | Sepsis dengesi (2932 pos / 37404 neg) + onset histogrami |
| `grafik_diagramlar/vital_boxplots.png` | Vital bulgular sepsis-pos vs neg kutu grafigi |
| `grafik_diagramlar/lab_boxplots.png` | Lab degerleri (en az missing 14 feature) sepsis-pos vs neg |

## Sorunlar / Cozumler

- **Yuksek missing (>%80):** 27 feature; `Bilirubin_direct` (%99.8), `Fibrinogen` (%99.3),
  `TroponinI` (%99.0) basi cekiyor. Bu feature'lar Faz 3'te eleme esigine gore dusurulecek.
- **Outlier:** IQR bazli clip sinirlarinda `HR` icin negatif alt sinir gozlendi (Q1-1.5*IQR < 0);
  Faz 3'te fizyolojik sinirlar (HR: [0, 300], Temp: [25, 45] vb.) esas alinacak.
- **rsync uyumluluğu:** macOS rsync 2.6.9'da `--info=progress2` desteklenmediği icin `-av` ile
  kopyalama yapildi; dosya sayilari kontrol edildi (setA: 20336, setB: 20000) — tum dosyalar eksiksiz.
- **set_label sutunu:** `set_label` (A/B) veriyi kaynak setine gore isaretlemek icin eklendi;
  modelleme asamasinda kullanilmayacak (data leakage riski).

## Kararlar

- **Feature eleme esigi Faz 3'te:** `>%80` missing olan feature'lar dusurulecek
  (27 feature; kalan: HR, O2Sat, Temp, SBP, MAP, DBP, Resp, Age, Gender, Glucose, Potassium, vb.).
- **log1p donusumu adaylari:** `Lactate`, `Creatinine`, `WBC`, `Bilirubin_total`, `TroponinI`
  (yuksek carpiklik beklentisi — kutu grafikleri ile dogrulandi).
- **Imputation stratejisi:** Forward-fill (hasta bazli, max gap siniri yok) → kalan NaN → kolon medianiyla.
- **set_label:** Modellemeye dahil edilmeyecek; split'te katmanlandirma amaciyla kullanilabilir.
- **Sinif dengesizligi stratejisi (Faz 4'e not):** `%7.27` sepsis orani; AUROC yaninda
  AUPRC ve hassas pozitif sinif threshold secimi gerekecek.

## Tezde Karsiligi

- **Bolum 3.1** (Veri Seti Tanimi): Tablo 3.1 (kohort ozeti), PSV format aciklamasi.
- **Bolum 3.2** (Veri Kalitesi): Tablo 3.2 (missing profili), Sekil 3.1 (missing_bar),
  Sekil 3.2 (missing_heatmap), outlier bulgulari.
- **Bolum 3.3** (Veri Dagilimi): Sekil 3.3 (length_dist), Sekil 3.4 (label_balance),
  Sekil 3.5 (vital_boxplots), Sekil 3.6 (lab_boxplots).
