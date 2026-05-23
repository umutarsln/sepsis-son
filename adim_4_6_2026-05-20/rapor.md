# Adim 4.6 Raporu — h=6 Optuna Iyilestirmesi (early-detection Uyarlamasi)

## Amac

`sepsis-early-detection` calismasindaki **guvenli ve erken teshise uygun** teknikleri h=6
horizon protokolune tasimak; anlik tespit (h=0) ve veri sizintisi riski tasiyan yontemleri
bilincli olarak dislamak.

## Yontem

### Alinan teknikler (early-detection'dan)
- **Optuna** ile Bayesian hiperparametre arama (XGB + RF)
- **metadata.json** ile model versiyonlama
- Val AUROC ile parametre secimi

### Alinmayan teknikler (erken teshis icin uygun degil)
- SMOTEENN 1:1 (hasta-bazli split ile yapay metrik sismesi — Faz 4.5'te kanitlandi)
- `SepsisLabel` / anlik tespit hedefi
- `Patient_ID`, `Hour`, `Unit1/2` feature olarak
- Satir-bazli `cross_validate` (hasta ici sizinti)

### Protokol (Faz 4 ile uyumlu)
- Hedef: **HorizonLabel (h=6)**
- Feature: **18** (frozen `feature_stats.json`)
- Split: hasta-bazli frozen `splits.json`
- Denge: `scale_pos_weight` (XGB) / `class_weight=balanced` (RF) — **SMOTE yok**
- Optuna: XGB 20 trial, RF 8 trial (RF `n_estimators` max 250 — model boyutu kontrolu)
- Esik: val setinde Spec>=0.85
- Rapor: **test seti**

## Bulgular

### Test Seti Karsilastirmasi

| Model | Faz 4 AUROC | Faz 4.6 AUROC | Δ AUROC | Faz 4 AUPRC | Faz 4.6 AUPRC | Δ AUPRC |
|---|---|---|---|---|---|---|
| XGBoost | 0.8220 | **0.8257** | +0.0037 | 0.1769 | **0.1775** | +0.0006 |
| Random Forest | 0.7980 | **0.8149** | **+0.0169** | 0.1449 | **0.1555** | +0.0106 |

### Optuna En Iyi Parametreler

**XGB:** n_estimators=362, max_depth=6, lr=0.017, subsample=0.83, colsample_bytree=0.60
(val AUROC=0.8150 — Faz 4 grid best val=0.8092)

**RF:** n_estimators=106, max_depth=9, min_samples_split=8, min_samples_leaf=7, max_features=sqrt
(val AUROC=0.8037 — Faz 4 sabit RF val daha dusuk)

### early-detection ile Karsilastirma

| Calisma | Gorev | XGB AUROC | RF AUROC | Not |
|---|---|---|---|---|
| sepsis-early-detection | Anlik (h=0), val, SMOTEENN | ~0.958 | ~0.972 | metadata.json |
| sepsis-son Faz 4 | h=6, test, grid | 0.822 | 0.798 | baseline |
| **sepsis-son Faz 4.6** | **h=6, test, Optuna** | **0.826** | **0.815** | bu calisma |

Optuna ile RF'de anlamli iyilesme (+0.017); XGB'de kucuk ama tutarli iyilesme (+0.004).
early-detection'in ~0.16 AUROC farki SMOTEENN + farkli gorev tanimi + genis feature setinden
kaynaklaniyor; ayni Optuna teknikleri hasta-bazli h=6'da makul kazanc sagliyor.

## Kararlar

- [x] Optuna h=6 XGB ve RF backend snapshot'larina yazildi (`--update-backend`)
- [x] SMOTE/SMOTEENN h=6 pipeline'a **eklenmedi** (Faz 4.5 bulgusu)
- [x] `methodology_adoptions.json` ile alinan/alinmayan teknikler belgelendi
- [x] Tez Bolum 2.4 ve 4.4 guncellendi

## Ciktilar

- `ciktilar/metrics_optuna_h6.json`
- `ciktilar/metadata_xgboost_h6.json`, `metadata_random_forest_h6.json`
- `ciktilar/methodology_adoptions.json`
- `grafik_diagramlar/baseline_vs_optuna_h6.png`

## Kod

`kod/train_optuna_h6.py`
