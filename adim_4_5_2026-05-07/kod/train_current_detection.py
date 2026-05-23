"""Mevcut sepsis tespiti (h=0) icin 5 ML modeli egitir ve degerlendirir.

Faz 4'teki train_5_models.py'den kopyala-uyarla:
  - label_col = "SepsisLabel" (anlik tespit, h=0)
  - XGB grid search atildi; Faz 4 best params kullanilir (max_depth=4, lr=0.05)
  - Backend pkl kaydi yok — sadece akademik/demonstratif
  - Cikti dosya adlari _h0 soneki tasir

Kullanim:
    python train_current_detection.py \\
        --csv ../../data/processed/processed_setAB.csv \\
        --splits ../../adim_3_2026-05-07/ciktilar/splits.json \\
        --feature-stats ../../adim_3_2026-05-07/ciktilar/feature_stats.json \\
        --out-dir ../ciktilar \\
        --fig-dir ../grafik_diagramlar
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Grafik standardi (standardize-figure skill kurallari)
# ---------------------------------------------------------------------------
mpl.rcParams.update(
    {
        "font.size": 11,
        "font.family": "DejaVu Sans",
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.figsize": (8, 5),
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

MODEL_DISPLAY = {
    "logistic_regression": "Lojistik Regresyon",
    "random_forest": "Rastgele Orman",
    "xgboost": "XGBoost",
    "gradient_boosting": "Gradyan Artirma",
    "gaussian_nb": "Gaussian NB",
}

# Faz 4 XGB grid arasindan alinan en iyi parametreler
XGB_BEST_PARAMS = {"max_depth": 4, "learning_rate": 0.05}

TARGET_SPEC = 0.85


# ---------------------------------------------------------------------------
# Veri yukleme (label_col = SepsisLabel)
# ---------------------------------------------------------------------------

def load_data(
    csv_path: str,
    splits_path: str,
    feature_stats_path: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """CSV ve splits.json'dan train/val/test matrislerini yukler (SepsisLabel hedef).

    Args:
        csv_path: processed_setAB.csv dosya yolu.
        splits_path: splits.json dosya yolu.
        feature_stats_path: feature_stats.json dosya yolu.

    Returns:
        X_train, y_train, X_val, y_val, X_test, y_test, feature_order
    """
    df = pd.read_csv(csv_path)
    splits = json.loads(Path(splits_path).read_text())
    feature_stats = json.loads(Path(feature_stats_path).read_text())
    feature_order: list[str] = feature_stats["feature_order"]

    for col in feature_order:
        if col not in df.columns:
            df[col] = 0.0

    train_ids = set(splits.get("train_patients", splits.get("train", [])))
    val_ids = set(splits.get("val_patients", splits.get("val", [])))
    test_ids = set(splits.get("test_patients", splits.get("test", [])))

    df_train = df[df["Patient_ID"].isin(train_ids)].copy()
    df_val = df[df["Patient_ID"].isin(val_ids)].copy()
    df_test = df[df["Patient_ID"].isin(test_ids)].copy()

    # Anlik tespit: SepsisLabel (h=0)
    label_col = "SepsisLabel"

    X_train = df_train[feature_order].values.astype(np.float32)
    y_train = df_train[label_col].values.astype(int)
    X_val = df_val[feature_order].values.astype(np.float32)
    y_val = df_val[label_col].values.astype(int)
    X_test = df_test[feature_order].values.astype(np.float32)
    y_test = df_test[label_col].values.astype(int)

    log.info(
        "Veri yuklendi (SepsisLabel=h=0) — train=%d val=%d test=%d | "
        "pozitif: train=%.2f%% test=%.2f%%",
        len(y_train), len(y_val), len(y_test),
        100 * y_train.mean(), 100 * y_test.mean(),
    )
    return X_train, y_train, X_val, y_val, X_test, y_test, feature_order


# ---------------------------------------------------------------------------
# Metrik yardimcilari
# ---------------------------------------------------------------------------

def threshold_at_specificity(y_true: np.ndarray, y_prob: np.ndarray, target_spec: float = 0.85) -> float:
    """Hedef specificity'yi saglayan minimum esigi bulur.

    Args:
        y_true: Gercek etiketler.
        y_prob: Model olasiliklari.
        target_spec: Hedef spesifite degeri.

    Returns:
        Esik degeri (float).
    """
    fpr, _tpr, thresholds = roc_curve(y_true, y_prob)
    spec = 1 - fpr
    valid = thresholds[spec >= target_spec]
    return float(valid[-1]) if len(valid) > 0 else 0.5


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """AUROC, AUPRC, Sensitivity@Spec=0.85, F1, Brier hesaplar.

    Args:
        y_true: Gercek etiketler.
        y_prob: Model tahmin olasiliklari.
        threshold: Siniflandirma esigi.

    Returns:
        Metrik sozlugu.
    """
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "sens_at_spec85": float(y_pred[y_true == 1].mean()),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "threshold": threshold,
    }


# ---------------------------------------------------------------------------
# Grafik uretimi (_h0 soneki)
# ---------------------------------------------------------------------------

def save_roc_h0(predictions: dict[str, np.ndarray], y_true: np.ndarray, fig_dir: Path) -> None:
    """5 model ROC egrisi (h=0) overlay kaydeder."""
    sns.set_palette("colorblind")
    fig, ax = plt.subplots(figsize=(8, 6))
    for model_id, prob in predictions.items():
        fpr, tpr, _ = roc_curve(y_true, prob)
        auc = roc_auc_score(y_true, prob)
        ax.plot(fpr, tpr, label=f"{MODEL_DISPLAY[model_id]} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Tesadufi (AUC=0.500)")
    ax.set_xlabel("Yanlis Pozitif Orani (1 - Ozgulluk)")
    ax.set_ylabel("Dogru Pozitif Orani (Duyarlilik)")
    ax.set_title("ROC Egrisi — 5 Model (h=0: Anlik Tespit)")
    ax.legend(loc="lower right")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    plt.savefig(fig_dir / "roc_5_models_h0.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: roc_5_models_h0.png")


def save_pr_h0(predictions: dict[str, np.ndarray], y_true: np.ndarray, fig_dir: Path) -> None:
    """5 model Precision-Recall egrisi (h=0) overlay kaydeder."""
    sns.set_palette("colorblind")
    fig, ax = plt.subplots(figsize=(8, 6))
    for model_id, prob in predictions.items():
        prec, rec, _ = precision_recall_curve(y_true, prob)
        auprc = average_precision_score(y_true, prob)
        ax.plot(rec, prec, label=f"{MODEL_DISPLAY[model_id]} (AP={auprc:.3f})")
    baseline = y_true.mean()
    ax.axhline(baseline, linestyle="--", color="gray", alpha=0.5, label=f"Baz (P={baseline:.3f})")
    ax.set_xlabel("Duyarlilik (Recall)")
    ax.set_ylabel("Kesinlik (Precision)")
    ax.set_title("Precision-Recall Egrisi — 5 Model (h=0: Anlik Tespit)")
    ax.legend(loc="upper right")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    plt.savefig(fig_dir / "pr_5_models_h0.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: pr_5_models_h0.png")


def save_metric_bar_h0(metrics: dict[str, dict], fig_dir: Path) -> None:
    """AUROC / Sens@Spec=0.85 / F1 grouped bar chart (h=0) kaydeder."""
    model_ids = list(metrics.keys())
    labels = [MODEL_DISPLAY[m] for m in model_ids]
    aurocs = [metrics[m]["auroc"] for m in model_ids]
    senss = [metrics[m]["sens_at_spec85"] for m in model_ids]
    f1s = [metrics[m]["f1"] for m in model_ids]

    x = np.arange(len(model_ids))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - width, aurocs, width, label="AUROC")
    b2 = ax.bar(x, senss, width, label="Duyarlilik@Ozg=0.85")
    b3 = ax.bar(x + width, f1s, width, label="F1")
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Deger")
    ax.set_title("Model Metrik Karsilastirmasi (h=0: Anlik Tespit, Test Seti)")
    ax.set_ylim([0, 1.15])
    ax.legend()
    plt.savefig(fig_dir / "metric_bar_h0.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: metric_bar_h0.png")


def save_confusion_matrix_h0(
    predictions: dict[str, np.ndarray],
    y_true: np.ndarray,
    thresholds: dict[str, float],
    fig_dir: Path,
) -> None:
    """5 modelin confusion matrix'ini (h=0) 1x5 subplot olarak kaydeder."""
    model_ids = list(predictions.keys())
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for ax, model_id in zip(axes, model_ids):
        prob = predictions[model_id]
        thr = thresholds[model_id]
        y_pred = (prob >= thr).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Negatif", "Pozitif"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(MODEL_DISPLAY[model_id], fontsize=10)
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gercek")
    plt.suptitle(f"Confusion Matrix — h=0 Tespit | Threshold @ Spec={TARGET_SPEC}", fontsize=12)
    plt.tight_layout()
    plt.savefig(fig_dir / "confusion_matrix_h0.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: confusion_matrix_h0.png")


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def main(
    csv: str,
    splits: str,
    feature_stats: str,
    out_dir: str,
    fig_dir: str,
) -> dict:
    """5 ML modelini SepsisLabel (h=0) hedefiyle egitir, degerlendirir.

    Backend'e pkl kayit Faz 4.7'de yapilir (`train_horizon_models.py`).

    Args:
        csv: processed_setAB.csv yolu.
        splits: splits.json yolu.
        feature_stats: feature_stats.json yolu.
        out_dir: JSON cikti dizini.
        fig_dir: PNG grafik dizini.

    Returns:
        Metrik sozlugu.
    """
    out_path = Path(out_dir)
    fig_path = Path(fig_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fig_path.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_val, y_val, X_test, y_test, _feature_order = load_data(
        csv, splits, feature_stats
    )

    # class imbalance
    neg_pos = float((y_train == 0).sum()) / float((y_train == 1).sum())
    log.info("scale_pos_weight (neg/pos) = %.2f  |  h=6'da bu 35.89'du", neg_pos)

    # 5 model — XGB grid atildi, Faz 4 best params kullanildi
    models: dict = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "xgboost": XGBClassifier(
            **XGB_BEST_PARAMS,
            n_estimators=300,
            scale_pos_weight=neg_pos,
            eval_metric="logloss",
            use_label_encoder=False,
            verbosity=0,
            random_state=42,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200, random_state=42
        ),
        "gaussian_nb": GaussianNB(),
    }

    # Egitim
    trained: dict = {}
    for name, m in models.items():
        log.info("Egitim: %s", name)
        m.fit(X_train, y_train)
        trained[name] = m

    # Test tahmini
    predictions: dict[str, np.ndarray] = {
        name: m.predict_proba(X_test)[:, 1] for name, m in trained.items()
    }

    # Threshold @ Spec=0.85 (val setinden)
    val_predictions: dict[str, np.ndarray] = {
        name: m.predict_proba(X_val)[:, 1] for name, m in trained.items()
    }
    thresholds: dict[str, float] = {
        name: threshold_at_specificity(y_val, prob) for name, prob in val_predictions.items()
    }

    # Metrikler
    all_metrics: dict[str, dict] = {}
    for name in trained:
        m = compute_metrics(y_test, predictions[name], thresholds[name])
        all_metrics[name] = m
        log.info(
            "%-25s AUROC=%.4f AUPRC=%.4f Sens=%.4f F1=%.4f",
            name, m["auroc"], m["auprc"], m["sens_at_spec85"], m["f1"],
        )

    (out_path / "metrics_5_models_h0.json").write_text(json.dumps(all_metrics, indent=2))
    log.info("metrics_5_models_h0.json kaydedildi")

    # Grafikler (4 adet, _h0 sonekli)
    save_roc_h0(predictions, y_test, fig_path)
    save_pr_h0(predictions, y_test, fig_path)
    save_metric_bar_h0(all_metrics, fig_path)
    save_confusion_matrix_h0(predictions, y_test, thresholds, fig_path)

    log.info("train_current_detection.py tamamlandi.")
    return all_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="h=0 mevcut sepsis tespiti — 5 ML model")
    parser.add_argument("--csv", default="../../data/processed/processed_setAB.csv")
    parser.add_argument("--splits", default="../../adim_3_2026-05-07/ciktilar/splits.json")
    parser.add_argument("--feature-stats", default="../../adim_3_2026-05-07/ciktilar/feature_stats.json")
    parser.add_argument("--out-dir", default="../ciktilar")
    parser.add_argument("--fig-dir", default="../grafik_diagramlar")
    args = parser.parse_args()
    main(
        csv=args.csv,
        splits=args.splits,
        feature_stats=args.feature_stats,
        out_dir=args.out_dir,
        fig_dir=args.fig_dir,
    )
