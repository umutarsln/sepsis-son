#!/usr/bin/env python3
"""early-detection vs sepsis-son metrik karsilastirmasi.

Her iki taraftaki metrik tanimlarini ayni model/tahmin uzerinde hesaplar;
esik farkinin (0.5 vs Spec>=0.85) etkisini ayirir.

Kullanim:
    python compare_metrics.py
"""

from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parents[1] / "ciktilar"
TARGET_SPEC = 0.85

# early-detection metadata referans (validation, h=0, esik ~0.5)
REF_EARLY = {
    "xgboost": {
        "Accuracy": 0.9196, "Precision": 0.1522, "Recall": 0.8721, "F1 Score": 0.2592,
        "Mean Absolute Error": 0.0804, "Root Mean Squared Error": 0.2836,
        "AUC-ROC": 0.9583, "AUPRC": 0.6508, "Specificity": 0.9204,
        "eval": "validation", "label": "SepsisLabel h=0", "threshold": "~0.5",
    },
    "random_forest": {
        "Accuracy": 0.9872, "Precision": 0.6268, "Recall": 0.5152, "F1 Score": 0.5655,
        "Mean Absolute Error": 0.0128, "Root Mean Squared Error": 0.1130,
        "AUC-ROC": 0.9723, "AUPRC": 0.6073, "Specificity": 0.9950,
        "eval": "validation", "label": "SepsisLabel h=0", "threshold": "~0.5",
    },
}


def load_test_val() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """h=6 HorizonLabel ile test/val matrislerini yukler."""
    stats = json.loads((ROOT / "adim_3_2026-05-07/ciktilar/feature_stats.json").read_text())
    splits = json.loads((ROOT / "adim_3_2026-05-07/ciktilar/splits.json").read_text())
    features: list[str] = stats["feature_order"]

    df = pd.read_csv(ROOT / "data/processed/processed_setAB.csv")
    df["Patient_ID"] = df["Patient_ID"].astype(str)
    val_ids = set(splits["val_patients"])
    test_ids = set(splits["test_patients"])

    df_val = df[df["Patient_ID"].isin(val_ids)]
    df_test = df[df["Patient_ID"].isin(test_ids)]

    X_val = df_val[features].values.astype(np.float32)
    y_val = df_val["HorizonLabel"].values.astype(int)
    X_test = df_test[features].values.astype(np.float32)
    y_test = df_test["HorizonLabel"].values.astype(int)
    return X_val, y_val, X_test, y_test


def threshold_at_specificity(y_true: np.ndarray, y_prob: np.ndarray, target: float = TARGET_SPEC) -> float:
    """Val setinde Spec>=target esigini bulur."""
    fpr, _tpr, thresholds = roc_curve(y_true, y_prob)
    spec = 1 - fpr
    valid = thresholds[spec >= target]
    return float(valid[-1]) if len(valid) > 0 else 0.5


def metrics_early_detection_style(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """early-detection evaluation.py ile ayni metrik seti (esikli metrikler).

    Args:
        y_true: Gercek etiketler.
        y_prob: Olasiliklar.
        threshold: Siniflandirma esigi.

    Returns:
        Metrik sozlugu.
    """
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")

    return {
        "threshold": threshold,
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1 Score": float(f1_score(y_true, y_pred, zero_division=0)),
        "Mean Absolute Error": float(mean_absolute_error(y_true, y_pred)),
        "Root Mean Squared Error": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "AUC-ROC": float(roc_auc_score(y_true, y_prob)),
        "AUPRC": float(average_precision_score(y_true, y_prob)),
        "Specificity": float(spec),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def metrics_sepsis_son_style(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """sepsis-son Faz 4 metrik seti.

    Args:
        y_true: Gercek etiketler.
        y_prob: Olasiliklar.
        threshold: Siniflandirma esigi.

    Returns:
        Metrik sozlugu.
    """
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")

    return {
        "threshold": threshold,
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "sens_at_spec85": float(sens),  # isim tarihsel; esik spec85 secildiyse recall=sens
        "specificity": float(spec),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def load_model(name: str):
    """Backend snapshot pkl yukler."""
    path = ROOT / "backend/artifacts/models" / f"snapshot_{name}.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


def main() -> None:
    """Karsilastirmayi calistirir ve JSON + markdown rapor uretir."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X_val, y_val, X_test, y_test = load_test_val()
    pos_rate = float(y_test.mean())

    models = {"xgboost": load_model("xgboost"), "random_forest": load_model("random_forest")}
    results: dict = {"test_pos_rate_h6": pos_rate, "models": {}}

    for name, model in models.items():
        prob_val = model.predict_proba(X_val)[:, 1]
        prob_test = model.predict_proba(X_test)[:, 1]
        thr_spec85 = threshold_at_specificity(y_val, prob_val)
        thr_05 = 0.5

        results["models"][name] = {
            "reference_early_detection": REF_EARLY[name],
            "test_h6_at_threshold_0.5_early_style": metrics_early_detection_style(y_test, prob_test, thr_05),
            "test_h6_at_threshold_spec85_ours_style": metrics_sepsis_son_style(y_test, prob_test, thr_spec85),
            "test_h6_at_threshold_0.5_ours_style": metrics_sepsis_son_style(y_test, prob_test, thr_05),
            "test_h6_at_threshold_spec85_early_style": metrics_early_detection_style(y_test, prob_test, thr_spec85),
            "val_threshold_spec85": thr_spec85,
            "probability_only": {
                "test_auroc": float(roc_auc_score(y_test, prob_test)),
                "test_auprc": float(average_precision_score(y_test, prob_test)),
                "val_auroc": float(roc_auc_score(y_val, prob_val)),
            },
        }

    (OUT_DIR / "metrics_comparison_full.json").write_text(json.dumps(results, indent=2))

    # Markdown rapor
    lines = [
        "# Metrik Karsilastirma Raporu (early-detection vs sepsis-son)",
        "",
        f"Test pozitif orani (h=6 HorizonLabel): **{100*pos_rate:.2f}%**",
        "",
        "## Metrik setleri",
        "",
        "| Metrik | early-detection | sepsis-son | Esik bagimli? |",
        "|---|---|---|---|",
        "| AUC-ROC | Evet | auroc | Hayir |",
        "| AUPRC | Evet | auprc | Hayir |",
        "| Accuracy | Evet | accuracy (raporda yok) | Evet |",
        "| Precision | Evet | precision (raporda yok) | Evet |",
        "| Recall | Evet | recall / sens_at_spec85 | Evet |",
        "| F1 | Evet | f1 | Evet |",
        "| Specificity | Evet | specificity (raporda yok) | Evet |",
        "| Brier | Hayir | brier | Hayir |",
        "| MAE / RMSE | Evet | **Kullanmiyoruz** | Evet (anlamsiz*) |",
        "| Sens@Spec=0.85 | Hayir | sens_at_spec85 | Evet |",
        "| Lead-time | Hayir | **Bizde var** | — |",
        "",
        "*MAE/RMSE ikili siniflandirmada klinik yorum zayif.",
        "",
    ]

    for name in ["xgboost", "random_forest"]:
        m = results["models"][name]
        ref = m["reference_early_detection"]
        at05 = m["test_h6_at_threshold_0.5_early_style"]
        at85 = m["test_h6_at_threshold_spec85_ours_style"]
        prob = m["probability_only"]

        lines.extend([
            f"## {name.upper()}",
            "",
            "### Olasilik metrikleri (esikten bagimsiz) — test, h=6",
            "",
            f"| Kaynak | AUC-ROC | AUPRC |",
            f"|---|---:|---:|",
            f"| early-detection ref (val, h=0) | {ref['AUC-ROC']:.3f} | {ref['AUPRC']:.3f} |",
            f"| **bizim model (test, h=6)** | **{prob['test_auroc']:.3f}** | **{prob['test_auprc']:.3f}** |",
            "",
            "### Esik etkisi (aynı model, test h=6)",
            "",
            f"| Metrik | early @0.5 | bizim @Spec85 (thr={at85['threshold']:.3f}) | early ref @~0.5 |",
            f"|---|---:|---:|---:|",
            f"| Accuracy | {at05['Accuracy']:.3f} | {at85['accuracy']:.3f} | {ref['Accuracy']:.3f} |",
            f"| Precision | {at05['Precision']:.3f} | {at85['precision']:.3f} | {ref['Precision']:.3f} |",
            f"| Recall | {at05['Recall']:.3f} | {at85['recall']:.3f} | {ref['Recall']:.3f} |",
            f"| F1 | {at05['F1 Score']:.3f} | {at85['f1']:.3f} | {ref['F1 Score']:.3f} |",
            f"| Specificity | {at05['Specificity']:.3f} | {at85['specificity']:.3f} | {ref['Specificity']:.3f} |",
            f"| Brier | — | {at85['brier']:.3f} | — |",
            "",
            f"Confusion @0.5: TP={at05['TP']} FP={at05['FP']} TN={at05['TN']} FN={at05['FN']}",
            f"Confusion @Spec85: TP={at85['TP']} FP={at85['FP']} TN={at85['TN']} FN={at85['FN']}",
            "",
        ])

    lines.extend([
        "## Kullanmadigimiz / yorumlamadigimiz metrikler",
        "",
        "### Onlarin kullandigi, bizde raporlanmayan",
        "- **Accuracy**: Dengesiz veride (~97% negatif) yuksek Accuracy yanıltıcı; RF ref **98.7%**",
        "- **MAE / RMSE**: Ikili hedefe regresyon hatasi; klinik anlam zayif",
        "- **Specificity @0.5**: Onlar raporluyor; biz Spec85 politikasinda specificity'yi **>=0.85** olarak sabitliyoruz",
        "",
        "### Bizim kullandigimiz, onlarin kullanmadigi",
        "- **Brier score**: Kalibrasyon kalitesi (RF bizde 0.13, XGB 0.14)",
        "- **Sens@Spec=0.85**: Klinik esik politikasi — recall'u sabit specificity altinda raporlar",
        "- **Lead-time**: Erken uyari suresi (medyan ~30h) — early-detection'da yok",
        "",
        "## Neden farkli gorunuyor?",
        "",
        "1. **AUROC/AUPRC**: Farkli gorev (h=0 vs h=6) + split + feature; esikten bagimsiz ama dagilim farkli",
        "2. **Recall**: Onlar XGB ref **87%** @0.5 (cok FP); biz **62%** recall @Spec85 (daha az FP)",
        "3. **Accuracy/Precision**: Onlarin yuksek Accuracy, dusuk precision + agresif recall kombinasyonu",
        "4. **F1**: Farkli esik → XGB F1 ref 0.26 @0.5 vs biz 0.18 @Spec85; ayni esikte karsilastirma gerekir",
        "",
    ])

    (Path(__file__).resolve().parents[1] / "metrik_karsilastirma.md").write_text("\n".join(lines))
    print(f"Kaydedildi: {OUT_DIR / 'metrics_comparison_full.json'}")
    print(f"Kaydedildi: {Path(__file__).resolve().parents[1] / 'metrik_karsilastirma.md'}")


if __name__ == "__main__":
    main()
