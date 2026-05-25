# Adim 10 Raporu — Olcum Yogunlugu + IterativeImputer (v2) + SMOTETomek ML

## Amac

1. **PhysioNet 2019 kohortunun** Zhao et al. ile karsilanabilir bir paraleli olarak **olcum yogunlugu ozelliklerini** modele dahil etmek (`total_obs_count`, `inspection_freq`).
2. **Forward-fill** sonrasında kalan laboratuvar boşluklarını **yalnızca train hasta satırlarında fit sklearn `IterativeImputer`** (MICE-benzeri) ile doldurmak; canlı çıkarımda ayrı tasarım gerekir (bkz. [§6](#6-sinirliklar-ve-gelecek)).
3. Dengesiz veri ile **imblearn `SMOTETomek`** — yalnizca **train** satirları — kombinasyonu ile Faz 4'ten farklı bir dengesizlik stratejisini güvenlikle (train/test leakage olmadan) karsılastırmalı denemeye acmak.

**Canonical artefaktlara dokunulmaz:** `adim_3_2026-05-07/ciktilar/splits.json` ve `processed_setAB.csv` dondurulmuş protokolle aynıdır. Adim 10, `frozen` split'i **yedek olarak kopyalar** ve yan üretim olarak `*_v2`/`snapshot_smote_*` dosyalarını uretir.

## Yöntem

### 10.1 Veri kaynagi ve kod

| Bilesen | Yol |
|--------|-----|
| Genisletilmis preprocessing | [`kod/enhance_preprocessing.py`](kod/enhance_preprocessing.py) |
| SMOTE egitimi | [`kod/train_smote_models.py`](kod/train_smote_models.py) |
| Faz 3 referans (reuse) | `adim_3/kod/run_preprocessing.py` — `load_and_merge`, `create_horizon_labels`, `build_windows`, `make_figures` |

### 10.2 Olcum yogunlugu

Her saat satirinde, tabloda mevcut **vital + lab kanallarinda** (drop oncesi, or. PTT, SaO2, FiO2, Lactate dâhil ham kolon kümesinden) bos olmayan alan sayısı ile **o ana kadarki kümülatif ölçüm sayısı** (`total_obs_count`) ve Zhao et al.`in formülü uyarınca `inspection_freq = total_obs_count / ICULOS` hesaplanir. Bu özellikler **StandardScaler** ile ölçeklenir (`feature_stats_v2.json` içinde mean/std saklanır).

### 10.3 IterativeImputer

`ffill` / `bfill` (hasta içi, Faz 3 ile aynı) sonrasında hedef sutun kümesinde: `BUN, Chloride, Creatinine, Glucose, Hct, Hgb, WBC, Platelets` üzerinde `max_iter=8` ile imputation; **fit yalnizca train hasta satırlarında**, val/test sadece `transform`. Artefakt: `ciktilar/iterative_imputer_train.pkl`.

### 10.4 Ozellik sırası (20)

`HR … Platelets`, ardından `total_obs_count`, `inspection_freq`, sonra `Age, HospAdmTime, ICULOS, Gender_0, Gender_1` — **`feature_stats_v2.json`**: `feature_order`.

### 10.5 SMOTETomek ile ML

`train_smote_models.py`: train matrisinde `SMOTETomek.fit_resample`; sonra Faz 4′e paralel bes-model egitimi. **LR/RF:** SMOTE ile birlikte `class_weight=None` (cift-cezalandirilmama). **XGB:** `scale_pos_weight` yeniden hesaplanir (yeniden dengelenmis train neg/pos orani). Threshold: validation üzerinden **Spec≥0.85**.

## Calistirma (tam kohort — ornek komutlar)

```bash
cd sepsis-son

PYTHONPATH=. python adim_10_2026-05-23/kod/enhance_preprocessing.py \
  --set-a data/raw/training_setA \
  --set-b data/raw/training_setB \
  --output-dir data/processed \
  --figure-dir adim_10_2026-05-23/grafik_diagramlar \
  --feature-stats adim_10_2026-05-23/ciktilar/feature_stats_v2.json \
  --splits-copy adim_10_2026-05-23/ciktilar/splits.json

python adim_10_2026-05-23/kod/train_smote_models.py \
  --csv data/processed/processed_setAB_v2.csv \
  --splits adim_10_2026-05-23/ciktilar/splits.json \
  --feature-stats adim_10_2026-05-23/ciktilar/feature_stats_v2.json \
  --out-dir adim_10_2026-05-23/ciktilar \
  --fig-dir adim_10_2026-05-23/grafik_diagramlar \
  --models-dir backend/artifacts/models \
  --max-train-rows-before-smote 400000   # OPSIYonel: RAM/137 icin stratified SMOTE onc cap
```

**Uyari:** Küçük `n_patients` veya küçük kesişim (split-ID vs yüklenen dosyalar) ile elde edilen metrikler **istatistiksel olarak güvenilir değildir**; tablo/report icin tam 40336 kohort gereklidir.

## Bulgular (beklenen cikti dosyalari)

| Dosya | Aciklama |
|-------|-----------|
| `data/processed/processed_setAB_v2.csv` | 20 ozellik + meta + HorizonLabel |
| `data/processed/windows_train_v2.npz` | Opsiyonel DL yeniden egitimi (`input_dim=20`); ana `.pt` dosyalari bu fazda guncellenmedi |
| `adim_10_2026-05-23/ciktilar/feature_stats_v2.json` | Olcek + feature_order |
| `adim_10_2026-05-23/ciktilar/metrics_5_models_smote_v2.json` | Test metrikleri |
| `adim_10_2026-05-23/grafik_diagramlar/` | `measurement_total_obs_dist.png`, Faz 3'ten uyumlu 4 grafik (+ROC/metric bar SMOTE) |

**Not:** Bu repoda teslim tarihinde tam kohort yeniden işlemi zaman/makine gerektirdiğinden kanonik rakamlar Faz 3–7 raporlarındaki değerlerdir; tam koşunu tamamlayınca `metrics_5_models_smote_v2.json` Faz 4 tablosu ile yan yana karsılastırılmalıdır.

## Zincirleme yeniden kosum

| Degisiklik | Zorunlu downstream |
|-----------|---------------------|
| v2 preprocessing | Bu adimin `train_smote_models`; isteğe bağlı olarak Optuna (`adim_4_6`) ve DL (`train_dl_models` için yeni NPZ ile `input_dim=20`). |
| Sadece SMOTE `.pkl` | Backend'e entegrasyon ayrı tasarım (şu varsayılan davranış 18f). |

## Sorunlar / Cozumler

1. **IterativeImputer import:** Bazı sklearn sürümlerinde önce `from sklearn.experimental import enable_iterative_imputer` gerekir; `enhance_preprocessing.py` bu bağımlılığı dosya başında yükler (`# noqa: F401`).
2. **`ConvergenceWarning`:** İterasyon sınırı (8); tam kohort için `max_iter` artırılabilir.
3. **SMOTE zaman serisi riski:** Saat sırasını bozacak bloklar yoktur (satır-bağımsız sampling); yine de biyolojik tutarsız sentetik örnek riski için Faz 4 ağırlıklı yaklaşımı referans kabul etmek daha güvenli olabilir.
4. **RAM / `exit_code=137` (SIGKILL):** Tam train × SMOTE matrisleri büyük; işletim sistemi süreci öldürürse **`--max-train-rows-before-smote 400000`** (veya daha düşük) ile SMOTE öncesi train’i strata koruyarak küçült; metrikleri “alt-örnek + SMOTE” deneyi diye raporla.

## Sinirliklar ve gelecek

- **HTTP snapshot / InferenceRegistry**: Varsayılan tahmin uc noktalari **18 ozelliktir**. v2 kullanımı icin ortam/profile veya iki set `pkl` secimi gerektirir (`feature_stats_v2.json` ile senkron).
- **DL modeller**: Mevcut `.pt` dosyalari `input_dim=18`; v2 kullanimi gerektiren tam pipeline `windows_train_v2.npz` + yeniden egitimi kapsam disi olarak not edildi (`THESIS`/Faz11 adayı).
- **miceforest**: Zhao et al. orijinali; buyuk kohort için maliyet yuksek tutulmasından dolayı bu fazda sklearn iteratif yaklaşım tercih edildi.

## Tez ile karsilastirma

Bu adım Zhao et al. çalışmasındaki *measurement intensity* ve gelişmiş dolum yaklaşımına yaklaşır; hasta bazlı frozen split ve **h=6 `HorizonLabel`** ile **sepsis-son ana protokolü** korunur (dolayısıyla literatür AUROC rakamları birebir kıyasta kullanılmamalıdır).

## Kod standart dokümantasyonu

Tüm `@kod/` Python fonksiyonları docstring tasir (kullanıcı kuralına uygun).
