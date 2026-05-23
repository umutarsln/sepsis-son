# Adim 3 Raporu — Preprocessing Pipeline

## Amac

PhysioNet 2019 setA+B ham PSV verilerini (40336 hasta, 1552210 satir) 8 adimli pipeline ile
ML/DL modellerinin tukettigi temiz, normallestirilmis ve hasta bazli bolunmus formata
donusturmek; data leakage'i hasta bazli stratified split ile engellemek ve
Faz 4–7 boyunca sabit kalacak `splits.json` ile `feature_stats.json` referans dosyalarini
uretmek.

## Yontem

**8 Adimli Pipeline:**

1. Ham PSV yukleme (adim_2 `load_psv_set` uyarlamasi; setA+B birlesik)
2. Gereksiz/yuksek-missing sutun eleme (22 sutun; `common.py::_COLUMNS_TO_DROP + _HIGH_MISSING_COLUMNS`)
3. Forward-fill + back-fill (hasta bazli `groupby.transform(ffill/bfill)`, pandas 2.x uyumlu)
4. log1p donusumu: MAP, BUN, Creatinine, Glucose, WBC, Platelets
5. StandardScaler fit (YALNIZ train split; val/test yalniz transform — leakage onleme)
6. Gender one-hot encoding (Gender → Gender_0, Gender_1)
7. Horizon=6 etiket: `HorizonLabel` = 6 saat sonraki sepsis durumu
8. Sliding window: W=24, stride=6 → `windows_train.npz`

**Kod Provenance:**
- `load_and_merge`: adim_2/kod/run_eda.py::load_psv_set uyarlamasi
- `preprocess`, `create_horizon_labels`, `patient_based_split`, `build_windows`:
  `sepsis-final/experiments/common.py` kopyala-uyarla (import bagimlilik kaldirildi, dict return eklendi)
- Sabitler (`FEATURE_ORDER`, `LOG_COLS`, `SCALE_COLS`):
  `sepsis-final/scripts/build_inference_scaler.py` aynen alinmis

**Parametreler:** horizon=6, W=24, stride=6, seed=42, val_ratio=0.15, test_ratio=0.15

**Final Feature Seti (18 feature):**
- Numerik (13, scaled): HR, O2Sat, Temp, MAP, Resp, BUN, Chloride, Creatinine, Glucose, Hct, Hgb, WBC, Platelets
- Demografik (5, ham): Age, HospAdmTime, ICULOS, Gender_0, Gender_1

**Not — Feature Eleme Karari:**
Faz 2 EDA'da 27 feature'in ham satirda >%80 eksiklik gosterdigi belirlenmisti. Ancak forward-fill
sonrasi hasta-ici degerler doldugundan, eleme karari raw missing rate'e degil `common.py`'nin
kanıtlanmis listesine gore verildi; Faz 4–6 modelleriyle uyumu saglamak icin `build_inference_scaler.py`
feature sirasi baz alindi.

## Bulgular

| Metrik | Deger |
|---|---|
| Toplam hasta | 40336 (setA: 20336 + setB: 20000) |
| Toplam satir (ham) | 1552210 |
| Islenmi satir (CSV) | 1552202 |
| Train hasta sayisi | 28234 |
| Val hasta sayisi | 6051 |
| Test hasta sayisi | 6051 |
| Train sepsis orani | %7.27 |
| Val sepsis orani | %7.27 |
| Test sepsis orani | %7.27 |
| Final feature sayisi | 18 (numerik:13 + demografik:5) |
| HorizonLabel pozitif orani | %2.71 |
| Window sayisi (train, W=24 stride=6) | 94535 |

Stratification basarili: her split'te sepsis orani esit (%7.27) — sinif dengesizligi orantili dagitildi.

HorizonLabel pozitif orani (%2.71), SepsisLabel oranindan (%7.27) dusuk; cunku 6 saat oncelik
pencere sadece sepsis baslangicina yakin satirlari pozitif isaretliyor.

### Grafikler

| Dosya | Aciklama |
|---|---|
| `grafik_diagramlar/pipeline_flow.png` | 8 adim preprocessing akis semasi |
| `grafik_diagramlar/dist_before_after_HR.png` | HR ham vs z-score dagilim karsilastirmasi |
| `grafik_diagramlar/dist_before_after_Temp.png` | Temp ham vs z-score dagilim karsilastirmasi |
| `grafik_diagramlar/dist_before_after_Lactate.png` | BUN ham / log1p / z-score (3 panel; Lactate drop listesinde oldugu icin BUN ornegi kullanildi) |
| `grafik_diagramlar/train_val_test_split.png` | Train/Val/Test hasta sayisi ve sepsis dengesi |

## Sorunlar / Cozumler

- **Sinif dengesizligi (%7.27 sepsis):** Stratified split ile orantili dagilim saglandi. Faz 4'te `scale_pos_weight` (XGBoost) ve `class_weight='balanced'` (LR/RF/GB) kullanilacak.
- **Kisa hastalar (<24h):** build_windows zero-pad ile tek pencereye dahil eder; <4h hastalar atilir. Toplam 94535 pencere uretildi.
- **Pandas 2.x DeprecationWarning:** `groupby.apply` yerine `groupby.transform` ile ffill/bfill uygulandı.
- **Lactate drop edilen listede:** log1p gorseli icin BUN orneklendi; Lactate'in model performansina etkisi Faz 4'te degerlendirilecek.

## Kararlar

- `splits.json` Faz 4–7 boyunca **degistirilmez** (`"frozen": true`); tum model denemeleri ayni split ile raporlanir.
- `feature_stats.json` Faz 4'te `sepsis-son/backend/artifacts/` altina kopyalanarak `/preprocessing/feature-stats` endpoint'ine baglanacak.
- HorizonLabel=6: Faz 4-6 modelleri icin hedef etiket.
- DL modelleri (Faz 5): `windows_train.npz` (94535 × 24 × 18) dogrudan yuklenir.

## Tezde Karsiligi

- **Bolum 4.1** (Veri On Isleme): 8 adimli pipeline, Tablo 4.1 (feature listesi, eleme gerekcesi).
- **Bolum 4.2** (Veri Sizintisi Onleme): hasta bazli split, scaler train-only fit.
- **Bolum 4.3** (Zaman Serisi Pencere Uretimi): W=24 stride=6, zero-padding kisa hastalar.
- **Sekil 4.1** (pipeline_flow.png): preprocessing akis semasi.
- **Sekil 4.2–4.4** (dist_before_after): normalizasyon etkisi grafikleri.
- **Sekil 4.5** (train_val_test_split): veri bolme + sepsis dengesi grafigi.

---

## Takip Notu — Adim 10 ile genisletme (2026-05-23)

Ana pipeline (`run_preprocessing.py`) ve canonical cikti (`processed_setAB.csv`, `feature_stats.json`, frozen `adim_3/ciktilar/splits.json`) **degismez**. Literatur paraleli deneyler icin **`adim_10_2026-05-23/kod/enhance_preprocessing.py`** tam kohort ile calistirildiginda uretilen **v2** dosyalari yan iz olarak kalir (`processed_setAB_v2.csv`, **20 ozellik** = klasik 18 + olcum yogunlugu + train-ustunde fit `IterativeImputer`; acilis notu icin Zhao et al. yaklasimiyla karsilanir).

Detayli metod ve SMOTE ekseni: [`adim_10_2026-05-23/rapor.md`](../adim_10_2026-05-23/rapor.md).

`make_figures()`: Python 3.14 ortamında `Axes.hist` ve bazi kombinasyonlarda `np.histogram` ic yolundan da yayin hatası goruldugu icin dagilim **``searchsorted`` + ``bincount`` ile es-genislik bin sayımı**, sonra **`bar`** ile çizilir (aynı dort PNG).
