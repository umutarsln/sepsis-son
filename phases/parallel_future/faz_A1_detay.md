# Faz A1 — Paralel Deney: Ozellik Muhendisligi Genisletme (18f → 24–32f)

**Baglantili ana faz:** Faz 3 (Preprocessing) + Faz 4 (Baseline ML)  
**Deney turu:** Yan deney; ana pipeline (`splits.json` frozen hasta listesi) korunur; genisletilmis sutunlar CSV ve ayri scaler ile kaydedilir.

## 1. Amac

Baseline 18 ozellige temporal turetilmis ozellikler (egim, rolling std) ve opsiyonel missingness bayraklari ekleyerek literaturdeki "feature extraction" eksenini test etmek; XGBoost ve RF uzerinde AUROC/AUPRC/F1 karsilastirmasi yapmak. Kazanim esigi karsilanirsa backend'e `version=extended` snapshot yolu ile opsiyonel entegrasyon.

## 2. Girdi & Cikti

**Girdi:**
- Faz 3 ciktilari: `processed_setAB.csv`, `splits.json` (frozen hasta ID listeleri — **yeniden bolme yok**)
- Ham PSV (opsiyonel missingness icin): `data/raw/training_setA/`, `data/raw/training_setB/` — `Lactate`, `FiO2` ham eksiklik bayraklari icin
- Referans metrikler: Faz 4 XGB AUROC ≈ 0.822; Adim 7.5 24f slope ≈ 0.824

**Cikti** (`sepsis-son/adim_A1_YYYY-MM-DD/`):
- `kod/`:
  - `build_extended_features.py` — CSV + opsiyonel PSV join ile genisletilmis tablo
  - `train_extended_ml.py` — XGB + RF (Faz 4 hiperparametreleri ile uyumlu minimal tekrar)
- `rapor.md` (6 bolum)
- `grafik_diagramlar/`:
  - `feature_importance_comparison_18vs24f.png`
  - `auroc_delta_by_feature_group.png`
  - `slope_missing_vif_table.png` (veya `.csv` render + PNG)
- `ciktilar/`:
  - `processed_setAB_ext.csv` (veya `processed_setAB_ext24.csv` / `_ext28.csv`)
  - `feature_stats_ext.json` (train-only fit istatistikleri)
  - `feature_order_ext.json` (sira sabitleme)
  - `metrics_extended_xgb_rf.json`
  - `vif_extended.csv` (VIF tablosu)

## 3. Teknik Adimlar

1. **Temel tabloyu yukle** — `processed_setAB.csv`; `Patient_ID` + zaman indeksi ile hasta bazli `sort_values`.
2. **Temporal turetilmis (24f temel genisleme)** — hasta grubunda:
   - `HR_slope6h`, `Temp_slope6h`, `MAP_slope6h`: `(x - x.shift(6)) / 6`; ilk 6 saat NaN → `fillna(0)` ("degisim yok" semantigi; Adim 7.5 ile ayni mantik).
   - `HR_std6h`, `Temp_std6h`, `MAP_std6h`: rolling std `window=6`, min_periods=1; kalan NaN → `fillna(0)`.
3. **Opsiyonel missingness (28f)** — ham PSV'den satir bazinda Lactate/FiO2 missing → hasta-saat ile merge; **bayraklar yalnizca ffill oncesi ham eksiklikten** uretilir (sizinti riski: train median ile ikinci bir kontrol).
4. **Genisletilmis sutunlar icin scaler** — `StandardScaler` **yalniz train hasta satirlari** uzerinde fit; log1p gerektiren yeni numerikler varsa Faz 3 ile ayni liste politikasi.
5. **Etiket** — `HorizonLabel` (h=6) mevcut sutundan degismeden kullanilir.
6. **Modeller** — XGB (Faz 4 best: max_depth=4, lr=0.05, scale_pos_weight ayni); RF (300 estimator, balanced). Val AUROC ile sanity check.
7. **Test metrikleri** — AUROC, AUPRC, Sens@Spec=0.85, F1, Brier; 18f baseline ile ayni test hasta maskesi.
8. **VIF** — genisletilmis numerik alt kume uzerinde (MAP/SBP benzeri eklenmediyse MAP tek basina); LR yorumu icin not.
9. **Backend karar** — Test AUROC iyilesmesi **> +0.003** ise Bolum 6'daki kosullu entegrasyonu uygula; aksi halde sadece rapor.

## 4. Kullanilacak Mevcut Kod

| Kaynak | Karar | Kullanim |
|---|---|---|
| `sepsis-son/adim_3_*/ciktilar/splits.json` | dogrudan oku | Train/val/test hasta listesi |
| `sepsis-son/adim_4_*/kod/train_5_models.py` | **kopya-uyarla** | XGB/RF egitim mantigi (18f → ext f) |
| `sepsis-son/adim_7_5_*/kod/` (varsa slope script) | referans | slope/std hesaplama ile tutarlilik |
| `sepsis-final/` | **import yok** | AGENTS.md politikasi |

## 5. Yeni Eklenecek Kod

`build_extended_features.py`:
```python
def main(
    processed_csv: str,
    splits_json: str,
    raw_psv_dirs: list[str] | None,
    output_csv: str,
    include_missing_flags: bool,
) -> None:
    """Genisletilmis ozellikli CSV ve sutun listesi metadata uretir."""
```

`train_extended_ml.py`:
```python
def main(processed_ext_csv: str, splits_json: str, feature_order_json: str, out_metrics: str) -> dict:
    """XGB ve RF icin test metrikleri; baseline 18f JSON ile karsilastirma."""
```

## 6. Backend Entegrasyonu

**Kosullu** (AUROC delta test > +0.003):

| Degisiklik | Aciklama |
|---|---|
| `artifacts/models/feature_stats_ext.json` | Train-fit scaler + feature sirasi |
| `artifacts/models/snapshot_xgboost_ext.pkl`, `snapshot_random_forest_ext.pkl` | Genisletilmis giris |
| `POST /predict/snapshot?version=extended` | Opsiyonel query param; varsayilan `version=baseline` mevcut davranis |
| `GET /models/descriptors` | `feature_variant: baseline \| extended` alani |

**Frontend (kosullu):** `/simulator` — "Genisletilmis ozellikler" toggle; API `version=extended` gonderir.

## 7. Grafik/Diagram Listesi

| Dosya | Format | Kaynak | Tezde Yer |
|---|---|---|---|
| `feature_importance_comparison_18vs24f.png` | PNG 300dpi | XGB gain yan yana | Deneyler / Ozellik mühendisligi |
| `auroc_delta_by_feature_group.png` | PNG 300dpi | Bar: temporal vs missing vs baseline | Tartisma |
| `slope_missing_vif_table.png` | PNG 300dpi | VIF tablosu heatmap veya tablo | Metodoloji |

## 8. rapor.md Iskeleti

```markdown
# Adim A1 Raporu — Ozellik Muhendisligi Genisletme

## Amac
18 → 24(+/-4) ozellik ile temporal ve missingness sinyallerinin erken sepsis tahminine etkisi.

## Yontem
splits frozen; train-only scaler; XGB/RF; metrikler Faz 4 ile hizali.

## Bulgular
| Versiyon | AUROC | AUPRC | Sens@Spec=0.85 |
|---|---|---|---|
| 18f (ref) | ... | ... | ... |
| 24f ext | ... | ... | ... |

## Sorunlar / Cozumler
setB join eksikligi; VIF (Hct/Hgb).

## Kararlar
Backend entegrasyonu: evet/hayir (+ gerekce).

## Tezde Karsiligi
Literatur (scoping review) ile ozellik mühendisligi bolumu.
```

## 9. Dogrulama Kriteri

- [ ] `processed_setAB_ext*.csv` train/test hasta sayisi Faz 3 ile uyumlu
- [ ] Scaler yalniz train'de fit — leakage kontrol notu raporda
- [ ] `metrics_extended_xgb_rf.json` baseline rakamlariyla karsilastirmali
- [ ] VIF tablosu uretildi
- [ ] AUROC delta ve backend karar tek cumle ozeti raporda
- [ ] `grafik_diagramlar/` altinda en az 3 PNG
- [ ] `IMPLEMENTATION_TRACKER.md` A1 satiri guncellendi
