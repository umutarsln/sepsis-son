# Faz 2 — EDA (PhysioNet 2019)

## 1. Amac

PhysioNet 2019 veri setinin yapisini, eksik veri profilini, sepsis etiket dengesini ve zaman serisi uzunluk dagilimini analiz ederek preprocessing kararlarinin (Faz 3) veri-temelli olmasini saglamak.

## 2. Girdi & Cikti

**Girdi:**
- `data/raw/training_setA/` (~20336 PSV)
- `data/raw/training_setB/` (~20000 PSV)

**Cikti** (`sepsis-son/adim_2_YYYY-MM-DD/`):
- `kod/run_eda.py` (wrapper: `src.data.eda.run_eda`)
- `rapor.md` (6 bolum + EDA bulgu tablosu)
- `grafik_diagramlar/`:
  - `missing_heatmap.png`
  - `missing_bar.png`
  - `length_dist.png`
  - `label_balance.png`
  - `vital_boxplots.png`
  - `lab_boxplots.png`
- `ciktilar/eda_summary.json` (her feature icin missing %, label oran, ts uzunluk istatistikleri)

## 3. Teknik Adimlar

1. **PSV dosyalarini yukle**
   ```python
   from src.data.loaders import load_kaggle_sepsis_psv_files
   df = load_kaggle_sepsis_psv_files(
       set_a_dir="data/raw/training_setA",
       set_b_dir="data/raw/training_setB",
   )
   ```
2. **Feature kategorisi (vital / lab / demografi)**
   ```python
   from src.data.eda import categorize_features
   categories = categorize_features(df.columns)
   ```
3. **Eksik veri analizi**
   - Her feature icin `% missing` (toplam ve sepsis pozitif/negatif gruplara gore)
   - >%80 missing olan feature listesi (Faz 3'te dusurulecek)
4. **Zaman serisi uzunluk dagilimi**
   - Hasta basina saat sayisi (`groupby('patient_id').size()`)
   - Median, IQR, min, max, percentiles (5, 25, 50, 75, 95)
5. **Sepsis etiket dengesi**
   - Pozitif/negatif hasta orani
   - Sepsis baslangic saati histogrami (ICU admit sonrasi)
6. **Outlier kontrolu** — IQR yontemi (Q1 - 1.5×IQR, Q3 + 1.5×IQR)
7. **Tum analizleri tek seferde calistir**
   ```python
   from src.data.eda import run_eda
   run_eda(
       df=df,
       output_dir="sepsis-son/adim_2_YYYY-MM-DD/grafik_diagramlar",
       summary_path="sepsis-son/adim_2_YYYY-MM-DD/ciktilar/eda_summary.json",
   )
   ```

## 4. Kullanilacak Mevcut Kod

| Modul | Fonksiyon/Sinif | Bu fazdaki kullanim |
|---|---|---|
| [`src/data/eda.py`](../../src/data/eda.py) | `run_eda` | tum EDA pipeline |
| [`src/data/eda.py`](../../src/data/eda.py) | `categorize_features` | vital/lab/demografi ayrimi |
| [`src/data/eda.py`](../../src/data/eda.py) | `analyze_missing_data` | eksik veri tablosu |
| [`src/data/eda.py`](../../src/data/eda.py) | `analyze_timeseries_lengths` | ts uzunluk istatistikleri |
| [`src/data/eda.py`](../../src/data/eda.py) | `analyze_sepsis_label` | label dengesi + onset saati |
| [`src/data/eda.py`](../../src/data/eda.py) | `create_visualizations` | 6 grafik uretimi |
| [`src/data/loaders.py`](../../src/data/loaders.py) | `load_kaggle_sepsis_psv_files` | PSV yukleme |
| [`src/data/loaders.py`](../../src/data/loaders.py) | `extract_icu_cohort` | (opsiyonel) cohort filtreleme |

## 5. Yeni Eklenecek Kod

`sepsis-son/adim_2_*/kod/run_eda.py`:
```python
"""Faz 2 EDA wrapper — src.data.eda.run_eda cagrir."""
def main(set_a_dir: str, set_b_dir: str, output_dir: str) -> None:
    """PhysioNet 2019 PSV'lerini yukler ve EDA pipeline'i calistirir.

    Args:
        set_a_dir: training_setA klasor yolu
        set_b_dir: training_setB klasor yolu
        output_dir: ciktilar (grafik + json) icin hedef klasor
    """
```

## 6. Backend Entegrasyonu

**Bu fazda backend degisikligi yok.**

Mevcut `/preprocessing/feature-stats` endpoint'i Faz 3 sonrasinda EDA'dan turetilmis `feature_stats.json` dosyasini serve eder. Faz 2'de yeni endpoint eklenmez.

## 7. Grafik/Diagram Listesi

| Dosya | Format | Kaynak | Tezde Yer |
|---|---|---|---|
| `missing_heatmap.png` | PNG 300dpi | `create_visualizations` | Bolum 3 (Veri) — Tablo 3.X |
| `missing_bar.png` | PNG 300dpi | `create_visualizations` | Bolum 3 — Sekil 3.X |
| `length_dist.png` | PNG 300dpi | `analyze_timeseries_lengths` | Bolum 3 — TS Uzunluk |
| `label_balance.png` | PNG 300dpi | `analyze_sepsis_label` | Bolum 3 — Etiket Dengesi |
| `vital_boxplots.png` | PNG 300dpi | `create_visualizations` | Bolum 3 — Vital Dagilim |
| `lab_boxplots.png` | PNG 300dpi | `create_visualizations` | Bolum 3 — Lab Dagilim |

## 8. rapor.md Iskeleti

```markdown
# Adim 2 Raporu — EDA

## Amac
PhysioNet 2019 verisinin profilini cikarmak ve preprocessing kararlarinin veri-temelli olmasini saglamak.

## Yontem
- Veri yukleme: src.data.loaders.load_kaggle_sepsis_psv_files
- EDA pipeline: src.data.eda.run_eda
- Olcumler: missing %, ts uzunluk, label dengesi, IQR outlier

## Bulgular
- Toplam hasta: ... (setA=..., setB=...)
- Sepsis pozitif orani: %... (severe class imbalance)
- En yuksek missing: <feature_list> (>%80)
- TS uzunluk medyani: ... saat (IQR ...)
- Sepsis onset median: ICU admit + ... saat

## Sorunlar / Cozumler
- Cok yuksek missing (>%80) feature: dusurulecek (Faz 3)
- Outlier (HR>250 vb.): clipping (Faz 3)

## Kararlar
- Faz 3'te >%80 missing feature dusurulecek
- log1p uygulanacak feature'lar: laktat, kreatinin, WBC
- Forward fill (hasta bazli) uygulanacak

## Tezde Karsiligi
- Bolum 3 (Veri Seti): EDA bulgulari, tablolar, grafikler
- Bolum 3.2 (Veri Kalitesi): missing profili
```

## 9. Dogrulama Kriteri

- [ ] `kod/run_eda.py` calisir
- [ ] `rapor.md` 6 bolum dolu, sayisal degerler dolu (... yerine gercek sayilar)
- [ ] `grafik_diagramlar/` altinda 6 PNG var, hepsi 300dpi
- [ ] `ciktilar/eda_summary.json` icinde her feature icin missing % ve label oran var
- [ ] `IMPLEMENTATION_TRACKER.md` Faz 2 durumu DONE
