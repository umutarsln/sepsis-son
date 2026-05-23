# Metodoloji Replikasyon Testi

`sepsis-early-detection` ile `sepsis-son` arasindaki skor farkini **izole etmek** icin ablation deneyleri.

## Senaryolar

| ID | Ne test ediyor |
|---|---|
| S0_ours_h6 | Bizim protokol (h=6, 18 feat, hasta split) |
| S1_theirs_h0_full | Onlarin yontemi: h=0 + genis feature + SMOTE 1:1 + Optuna satir CV |
| S2_h0_only | Sadece etiket farki (h=0, 18 feat) |
| S3_wide_no_smote | Genis feature, SMOTE yok |
| S4_smote_h6 | SMOTE 1:1 + h=6 |
| S5_patient_id_leak | Patient_ID feature sizintisi |
| S6_row_split_leak | Satir-bazli split sizintisi |
| S7_theirs_no_optuna | Genis + SMOTE, Optuna yok |

## Calistirma

```bash
cd sepsis-son/test/methodology_replication/kod
python run_ablation.py --max-train-patients 2500 --xgb-trials 8
```

Tam train (yavas):
```bash
python run_ablation.py --max-train-patients 0 --xgb-trials 15
```

Tek senaryo:
```bash
python run_ablation.py --scenarios S1_theirs_h0_full
```

## Ciktilar

- `ciktilar/ablation_results.json`
- `grafik_diagramlar/ablation_auroc.png`
- `rapor.md`
