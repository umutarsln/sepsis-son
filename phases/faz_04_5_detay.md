# Faz 4.5 — Mevcut Sepsis Tespiti (h=0) + Horizon Karsilastirmasi

## 1. Amac

Faz 4'teki ayni 5 ML modeli (LR, RF, XGB, GB, NB) ve ayni frozen splits uzerinde
`SepsisLabel` (anlik tespit, h=0) hedef degiskeniyle yeniden egiterek:
- Sepsis-early-detection projesiyle kiyaslanabilir AUROC (~0.93-0.95) elde etmek
- h=0 ve h=6 tanimlari arasindaki performans farkini tek bir karsilastirma grafiginde gostermek
- "Biz de anlık tespiti yapabiliyoruz; h=6 kasitli olarak daha zor bir problem" argümanini
  sayisal olarak kanitlamak

Bu faz **tamamen akademik/demonstratif** olup backend'e herhangi bir degisiklik yapmaz.

## 2. Girdi & Cikti

**Girdi:**
- `data/processed/processed_setAB.csv` — `SepsisLabel` sutunu zaten mevcut
- `adim_3_2026-05-07/ciktilar/splits.json` — frozen patient split
- `adim_3_2026-05-07/ciktilar/feature_stats.json` — 18 feature sirasi
- `adim_4_2026-05-07/ciktilar/metrics_5_models.json` — h=6 referans metrikleri

**Cikti** (`adim_4_5_2026-05-07/`):
- `kod/`:
  - `train_current_detection.py` — SepsisLabel hedefli egitim, 4 PNG + JSON
  - `compare_horizons.py` — h=0 vs h=6 karsilastirma grafigi
- `ciktilar/`:
  - `metrics_5_models_h0.json`
- `grafik_diagramlar/`:
  - `roc_5_models_h0.png`
  - `pr_5_models_h0.png`
  - `metric_bar_h0.png`
  - `confusion_matrix_h0.png`
  - `horizon_comparison.png` (EN ONEMLI)
- `rapor.md`

## 3. Teknik Adimlar

### 3.A. `train_current_detection.py`

Faz 4'ten `train_5_models.py` kopyala-uyarla:

1. `label_col = "SepsisLabel"` (tek kritik degisiklik; HorizonLabel yerine)
2. Pozitif oran h=6'da `%2.71`, h=0'da `~%7.27` — `scale_pos_weight` otomatik hesaplanir
3. XGB grid search atla; Faz 4 best params kullan (`max_depth=4, lr=0.05`)
4. 5 model egit, threshold hesapla (Spec=0.85 uzerinden), metrik hesapla
5. `metrics_5_models_h0.json` kaydet (JSON formatı Faz 4 ile ayni)
6. 4 PNG uret:
   - `roc_5_models_h0.png`
   - `pr_5_models_h0.png`
   - `metric_bar_h0.png`
   - `confusion_matrix_h0.png`
7. **pkl kaydetme yok** — sadece analitik

### 3.B. `compare_horizons.py`

1. `metrics_5_models.json` (h=6) ve `metrics_5_models_h0.json` (h=0) yukle
2. Grouped bar chart: 5 model × 2 horizon
   - h=0: mavi tonu, h=6: turuncu tonu
   - Ust panel: AUROC, alt panel: AUPRC
3. `horizon_comparison.png` kaydet

## 4. Kullanilacak Mevcut Kod

| Modul (kaynak) | Karar | Bu fazdaki kullanim |
|---|---|---|
| `adim_4_2026-05-07/kod/train_5_models.py` | **kopyala-uyarla** | label_col degistir; XGB grid; pkl kayit kaldir |
| `adim_4_2026-05-07/ciktilar/metrics_5_models.json` | **al-kullan** | h=6 referans metrikleri |
| `adim_3_2026-05-07/ciktilar/splits.json` | **al-kullan** | ayni frozen split |
| `adim_3_2026-05-07/ciktilar/feature_stats.json` | **al-kullan** | ayni feature sirasi |

## 5. Grafik/Diagram Listesi

| Dosya | Format | Kaynak | Tezde Yer |
|---|---|---|---|
| `roc_5_models_h0.png` | PNG 300dpi | matplotlib | Bolum 5 (Karsilastirma) — ROC h=0 |
| `pr_5_models_h0.png` | PNG 300dpi | matplotlib | Bolum 5 — PR h=0 |
| `metric_bar_h0.png` | PNG 300dpi | matplotlib | Bolum 5 — Metric bar h=0 |
| `confusion_matrix_h0.png` | PNG 300dpi | sklearn `ConfusionMatrixDisplay` | Bolum 5 — CM h=0 |
| `horizon_comparison.png` | PNG 300dpi | matplotlib grouped bar | Bolum 5 — **Ana karsilastirma** |

## 6. rapor.md Iskeleti

```markdown
# Adim 4.5 Raporu — Mevcut Sepsis Tespiti (h=0) + Horizon Karsilastirmasi

## Amac

## Yontem

## Bulgular

### h=0 Sonuclari (Anlik Tespit)
| Model | AUROC | AUPRC | Sens@Spec=0.85 | F1 |
|---|---|---|---|---|
| ... | ... | ... | ... | ... |

### h=0 vs h=6 Karsilastirmasi
| Model | AUROC h=0 | AUROC h=6 | Fark |
|---|---|---|---|
| ... | ... | ... | ... |

## Sorunlar / Cozumler

## Kararlar

## Tezde Karsiligi
```

## 7. Dogrulama Kriterleri

- [ ] `metrics_5_models_h0.json` uretildi; XGB AUROC > 0.90
- [ ] `horizon_comparison.png` h=0 vs h=6 AUROC/AUPRC grouped bar iceriyor
- [ ] Toplam 5 PNG `grafik_diagramlar/` altinda mevcut
- [ ] `rapor.md` h=0 vs h=6 karsilastirma tablosu iceriyor
- [ ] Backend degisikligi yok (pkl kayit yok)
- [ ] `IMPLEMENTATION_TRACKER.md` Faz 4.5 satiri eklendi
