# Metodoloji Ablation Raporu

**Konum:** `sepsis-son/test/methodology_replication/`  
**Amaç:** sepsis-early-detection (~0.96 AUROC) ile sepsis-son (~0.83 AUROC) farkının **hangi bileşenden** kaynaklandığını izole etmek.

## Referans değerler

| Kaynak | XGB AUROC | Set | Not |
|---|---|---|---|
| early-detection metadata v3 | **0.958** | Validation | h=0, SMOTEENN, Optuna |
| sepsis-son Faz 4.6 | **0.826** | Test | h=6, Optuna, hasta split |

---

## Deney tasarımı

8 senaryo, aynı PhysioNet verisi (`processed_setAB.csv` + frozen `splits.json`).

| ID | Değişken |
|---|---|
| **S0** | Bizim protokol (h=6, 18 feat, hasta split) |
| **S1** | Onların yöntemi: h=0 + geniş feat + SMOTE 1:1 + Optuna satır CV |
| **S2** | Sadece h=0 etiketi |
| **S3** | Geniş feature, SMOTE yok |
| **S4** | SMOTE 1:1 + h=6 |
| **S5** | Patient_ID feature (sızıntı testi) |
| **S6** | Satır-bazlı split (hasta sızıntısı) |
| **S7** | Geniş + SMOTE, Optuna yok |

---

## Sonuçlar

### Tam eğitim (S0, 1.08M satır train)

| Senaryo | val AUROC | **test AUROC** | test AUPRC |
|---|---:|---:|---:|
| S0 (bizim h=6) | 0.810 | **0.821** | 0.173 |
| S6 (satır split) | 0.846 | **0.847** | 0.193 |

→ Hasta-bazlı split ile Faz 4.6 sonucuna (**0.826**) uyumlu.  
→ Satır split tek başına **+0.025 AUROC** şişiriyor.

### Ablation (2000 hasta subsample, hızlı koşu)

| Senaryo | val AUROC | test AUROC | Δ vs S0 |
|---|---:|---:|---|
| S0 ours h=6 | 0.735 | 0.765 | — |
| S1 theirs full | 0.746 | 0.775 | +0.010 |
| S2 h=0 only | 0.739 | 0.767 | +0.002 |
| S3 wide no SMOTE | 0.731 | 0.745 | −0.020 |
| S4 SMOTE h=6 | 0.742 | 0.769 | +0.004 |
| S5 patient_id | 0.727 | 0.748 | −0.017 |
| S6 row split | 0.846 | **0.847** | **+0.082** |
| S7 wide+SMOTE | 0.730 | 0.748 | −0.017 |

---

## Ana bulgular

### 1. Aynı yöntemi uygulasak bile 0.96'ya ulaşamıyoruz (hasta split ile)

**S1** (onların pipeline'ına en yakın: h=0 + geniş feature + SMOTE 1:1 + Optuna):
- test AUROC = **0.775** (subsample) — 0.958'e çok uzak
- val AUROC = **0.746**

**Sonuç:** Farkın tamamı SMOTE/Optuna değil. Hasta-bazlı test değerlendirmesinde onların validation skorları **doğrudan kopyalanamaz**.

### 2. En büyük yapay şişme: satır-bazlı split (S6)

Aynı h=6 etiketi, aynı 18 feature — sadece split değişince:
- test AUROC: **0.821 → 0.847** (+0.026 tam train)
- Ablation'da: **0.765 → 0.847** (+0.082)

Aynı hastanın farklı saatleri train ve test'e karışınca model “ezber” yapar. early-detection'ın Optuna **satır CV**'si de benzer bir iyimserlik üretir.

### 3. h=6 vs h=0 etiketi minimal fark (S0 vs S2)

| | test AUROC |
|---|---:|
| h=6 (S0) | 0.765 |
| h=0 (S2) | 0.767 |

Horizon farkı AUROC'u neredeyse değiştirmiyor — Faz 4.5 bulgusuyla uyumlu.

### 4. SMOTE 1:1 hasta split'te sınırlı etki (S0 vs S4)

- SMOTE + h=6: test AUROC **0.769** vs **0.765** (+0.004)
- F1 artıyor ama AUROC neredeyse aynı

### 5. Patient_ID feature tek başına bu subsample'da şişirmiyor (S5)

Hatta hafif düşüş — tam sızıntı için satır split veya CV içi hasta gruplaması eksikliği daha kritik.

### 6. 0.958'e kalan farkın olası kaynakları

| Faktör | Kanıt |
|---|---|
| **Validation vs test raporu** | Onlar metadata'da val skoru yazıyor; biz test |
| **Satır CV (Optuna içi)** | Aynı hastayı farklı fold'larda görme |
| **Tam SMOTEENN + çift scaling + MICE** | Bu testte basitleştirildi; tam replikasyon eksik |
| **Daha geniş feature + Hour** | S3/S1'de sınırlı etki (hasta split ile) |
| **Farklı veri ön işleme split'i** | Onlar train/val/test'e ayrı imputer fit ediyor |

---

## Sonuç: Aynı sonuçları alabilir miyiz?

| Koşul | XGB AUROC (yaklaşık) |
|---|---|
| Bizim protokol (h=6, hasta split, test) | **~0.82–0.83** ✓ |
| Onların teknikleri + hasta split | **~0.77–0.83** |
| Satır split (sızıntılı) | **~0.85** |
| early-detection rapor (val, tam pipeline) | **~0.96** ✗ (hasta split test ile tekrarlanamadı) |

**Kısa cevap:** Hasta-bazlı erken teşhis protokolünü koruyarak **0.96 AUROC beklenmemeli**. O skor büyük olasılıkla **validation raporu + satır-içi sızıntı + anlık tespit (h=0) + agresif dengeleme** kombinasyonundan geliyor.

Bizim **0.82–0.83** bandı metodolojik olarak daha muhafazakar ve klinik açıdan daha güvenilir.

---

## Çalıştırma

```bash
cd sepsis-son/test/methodology_replication/kod
python run_ablation.py --max-train-patients 2000 --xgb-trials 6   # hızlı
python run_ablation.py --max-train-patients 0 --scenarios S0_ours_h6,S1_theirs_h0_full  # tam train (yavaş)
```

## Çıktılar

- `ciktilar/ablation_results.json`
- `grafik_diagramlar/ablation_auroc.png`
