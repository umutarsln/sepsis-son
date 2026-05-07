"""5 ML modelini egitir, metrik hesaplar, pkl kaydeder, 7 PNG uretir.

Bagimlilik: yalnizca sepsis-son/data/ ve adim_3_ ciktilari — sepsis-final import yok.
Kullanim:
    python train_5_models.py \
        --csv ../../data/processed/processed_setAB.csv \
        --splits ../../adim_3_2026-05-07/ciktilar/splits.json \
        --feature-stats ../../adim_3_2026-05-07/ciktilar/feature_stats.json \
        --out-dir ../ciktilar \
        --fig-dir ../grafik_diagramlar \
        --models-dir ../../backend/artifacts/models
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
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

TARGET_SPEC = 0.85


# ---------------------------------------------------------------------------
# Veri yukleme
# ---------------------------------------------------------------------------

def load_data(
    csv_path: str,
    splits_path: str,
    feature_stats_path: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    """CSV ve splits.json'dan train/val/test matrislerini yukler.

    Returns:
        X_train, y_train, X_val, y_val, X_test, y_test, feature_order, df_test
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

    label_col = "HorizonLabel"

    X_train = df_train[feature_order].values.astype(np.float32)
    y_train = df_train[label_col].values.astype(int)
    X_val = df_val[feature_order].values.astype(np.float32)
    y_val = df_val[label_col].values.astype(int)
    X_test = df_test[feature_order].values.astype(np.float32)
    y_test = df_test[label_col].values.astype(int)

    log.info(
        "Veri yuklendi — train=%d val=%d test=%d | pozitif: train=%.2f%% test=%.2f%%",
        len(y_train), len(y_val), len(y_test),
        100 * y_train.mean(), 100 * y_test.mean(),
    )
    return X_train, y_train, X_val, y_val, X_test, y_test, feature_order, df_test


# ---------------------------------------------------------------------------
# XGBoost minimal grid
# ---------------------------------------------------------------------------

def xgb_grid_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    scale_pos_weight: float,
) -> tuple[dict, float]:
    """max_depth x lr 3x2=6 kombinasyon, val AUROC ile en iyiyi secer.

    Args:
        X_train: Egitim ozellikleri.
        y_train: Egitim etiketleri.
        X_val: Dogrulama ozellikleri.
        y_val: Dogrulama etiketleri.
        scale_pos_weight: Sinif agirlik orani (neg/pos).

    Returns:
        (best_params dict, best_val_auroc float)
    """
    grid = {"max_depth": [4, 6, 8], "learning_rate": [0.05, 0.1]}
    best_auroc = -1.0
    best_params: dict = {}
    results: list[dict] = []

    for md in grid["max_depth"]:
        for lr in grid["learning_rate"]:
            model = XGBClassifier(
                max_depth=md,
                learning_rate=lr,
                n_estimators=300,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                use_label_encoder=False,
                verbosity=0,
                random_state=42,
            )
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            prob = model.predict_proba(X_val)[:, 1]
            auroc = roc_auc_score(y_val, prob)
            results.append({"max_depth": md, "learning_rate": lr, "val_auroc": auroc})
            log.info("  XGB grid max_depth=%d lr=%.2f → val_AUROC=%.4f", md, lr, auroc)
            if auroc > best_auroc:
                best_auroc = auroc
                best_params = {"max_depth": md, "learning_rate": lr}

    log.info("XGB en iyi: %s val_AUROC=%.4f", best_params, best_auroc)
    return best_params, best_auroc, results


# ---------------------------------------------------------------------------
# Metrik hesaplama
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
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    spec = 1 - fpr
    valid = thresholds[spec >= target_spec]
    return float(valid[-1]) if len(valid) > 0 else 0.5


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict:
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
# Grafik uretimi
# ---------------------------------------------------------------------------

def save_roc(predictions: dict[str, np.ndarray], y_true: np.ndarray, fig_dir: Path) -> None:
    """5 model ROC egrisi overlay kaydeder."""
    sns.set_palette("colorblind")
    fig, ax = plt.subplots(figsize=(8, 6))
    for model_id, prob in predictions.items():
        fpr, tpr, _ = roc_curve(y_true, prob)
        auc = roc_auc_score(y_true, prob)
        ax.plot(fpr, tpr, label=f"{MODEL_DISPLAY[model_id]} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Tesadufi (AUC=0.500)")
    ax.set_xlabel("Yanlis Pozitif Orani (1 - Ozgulluk)")
    ax.set_ylabel("Dogru Pozitif Orani (Duyarlilik)")
    ax.set_title("ROC Egrisi — 5 Model Karsilastirma")
    ax.legend(loc="lower right")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    plt.savefig(fig_dir / "roc_5_models.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: roc_5_models.png")


def save_pr(predictions: dict[str, np.ndarray], y_true: np.ndarray, fig_dir: Path) -> None:
    """5 model Precision-Recall egrisi overlay kaydeder."""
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
    ax.set_title("Precision-Recall Egrisi — 5 Model Karsilastirma")
    ax.legend(loc="upper right")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
    plt.savefig(fig_dir / "pr_5_models.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: pr_5_models.png")


def save_metric_bar(metrics: dict[str, dict], fig_dir: Path) -> None:
    """AUROC / Sens@Spec=0.85 / F1 grouped bar chart kaydeder."""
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
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Deger")
    ax.set_title("Model Metrik Karsilastirmasi (Test Seti)")
    ax.set_ylim([0, 1.15])
    ax.legend()
    plt.savefig(fig_dir / "metric_bar_5_models.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: metric_bar_5_models.png")


def save_xgb_grid_heatmap(grid_results: list[dict], fig_dir: Path) -> None:
    """XGB grid val AUROC heatmap kaydeder."""
    mds = sorted(set(r["max_depth"] for r in grid_results))
    lrs = sorted(set(r["learning_rate"] for r in grid_results))
    matrix = np.zeros((len(mds), len(lrs)))
    for r in grid_results:
        i = mds.index(r["max_depth"])
        j = lrs.index(r["learning_rate"])
        matrix[i, j] = r["val_auroc"]
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        matrix, annot=True, fmt=".4f", cmap="YlOrRd",
        xticklabels=[str(lr) for lr in lrs],
        yticklabels=[str(md) for md in mds],
        ax=ax,
    )
    ax.set_xlabel("Ogrenme Hizi (learning_rate)")
    ax.set_ylabel("Max Derinlik (max_depth)")
    ax.set_title("XGBoost Grid Arama — Dogrulama AUROC")
    plt.savefig(fig_dir / "xgb_grid_heatmap.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: xgb_grid_heatmap.png")


def save_calibration(predictions: dict[str, np.ndarray], y_true: np.ndarray, metrics: dict[str, dict], fig_dir: Path) -> None:
    """5 model kalibrasyon egrisi ve Brier skoru notu kaydeder."""
    sns.set_palette("colorblind")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Mukemmel Kalibrasyon")
    for model_id, prob in predictions.items():
        frac_pos, mean_pred = calibration_curve(y_true, prob, n_bins=10, strategy="uniform")
        brier = metrics[model_id]["brier"]
        ax.plot(mean_pred, frac_pos, marker="o", label=f"{MODEL_DISPLAY[model_id]} (Brier={brier:.4f})")
    ax.set_xlabel("Ortalama Tahmin Edilen Olasilik")
    ax.set_ylabel("Gercek Orana Isabet Fraksiyonu")
    ax.set_title("Kalibrasyon Egrileri — 5 Model")
    ax.legend(loc="upper left")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1])
    plt.savefig(fig_dir / "calibration_5_models.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: calibration_5_models.png")


def save_feature_importance(xgb_model: XGBClassifier, rf_model: RandomForestClassifier, feature_order: list[str], fig_dir: Path) -> None:
    """XGB gain + RF impurity yan yana barh kaydeder."""
    xgb_imp = xgb_model.feature_importances_
    rf_imp = rf_model.feature_importances_
    xgb_order = np.argsort(xgb_imp)
    rf_order = np.argsort(rf_imp)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    feats_xgb = [feature_order[i] for i in xgb_order]
    ax1.barh(feats_xgb, xgb_imp[xgb_order])
    ax1.set_xlabel("Onemi (Kazanim)")
    ax1.set_title("XGBoost Feature Onemi")

    feats_rf = [feature_order[i] for i in rf_order]
    ax2.barh(feats_rf, rf_imp[rf_order])
    ax2.set_xlabel("Onemi (Safsizlik Azalmasi)")
    ax2.set_title("Rastgele Orman Feature Onemi")

    plt.suptitle("Feature Onemi Karsilastirmasi", fontsize=13)
    plt.tight_layout()
    plt.savefig(fig_dir / "feature_importance_xgb_rf.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: feature_importance_xgb_rf.png")


def save_confusion_matrix(predictions: dict[str, np.ndarray], y_true: np.ndarray, thresholds: dict[str, float], fig_dir: Path) -> None:
    """5 modelin confusion matrix'ini 1x5 subplot olarak kaydeder."""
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
    plt.suptitle(f"Confusion Matrix — Threshold @ Spec={TARGET_SPEC}", fontsize=12)
    plt.tight_layout()
    plt.savefig(fig_dir / "confusion_matrix_5_models.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: confusion_matrix_5_models.png")


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def main(
    csv: str,
    splits: str,
    feature_stats: str,
    out_dir: str,
    fig_dir: str,
    models_dir: str,
) -> dict:
    """5 ML modelini egitir, degerlendirir, kaydeder.

    Args:
        csv: processed_setAB.csv yolu.
        splits: splits.json yolu.
        feature_stats: feature_stats.json yolu.
        out_dir: JSON/CSV cikti dizini.
        fig_dir: PNG grafik dizini.
        models_dir: pkl model kayit dizini.

    Returns:
        Metrik sozlugu.
    """
    out_path = Path(out_dir)
    fig_path = Path(fig_dir)
    mdl_path = Path(models_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fig_path.mkdir(parents=True, exist_ok=True)
    mdl_path.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_val, y_val, X_test, y_test, feature_order, df_test = load_data(
        csv, splits, feature_stats
    )

    neg_pos = float((y_train == 0).sum()) / float((y_train == 1).sum())
    log.info("scale_pos_weight (neg/pos) = %.2f", neg_pos)

    # XGB grid
    log.info("XGB grid arama basliyor (3x2=6 kombinasyon)...")
    best_xgb_params, best_xgb_val_auroc, grid_results = xgb_grid_search(
        X_train, y_train, X_val, y_val, neg_pos
    )
    (out_path / "xgb_best_params.json").write_text(
        json.dumps({**best_xgb_params, "val_auroc": best_xgb_val_auroc}, indent=2)
    )
    save_xgb_grid_heatmap(grid_results, fig_path)

    # 5 model tanimi
    models: dict = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "xgboost": XGBClassifier(
            **best_xgb_params,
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

    # Tahmin olasiliklari (test)
    predictions: dict[str, np.ndarray] = {}
    for name, m in trained.items():
        predictions[name] = m.predict_proba(X_test)[:, 1]

    # Threshold @ Spec=0.85 (val seti uzerinden)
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
            "%-25s AUROC=%.4f AUPRC=%.4f Sens=%.4f F1=%.4f Brier=%.4f thr=%.4f",
            name, m["auroc"], m["auprc"], m["sens_at_spec85"], m["f1"], m["brier"], m["threshold"],
        )

    (out_path / "metrics_5_models.json").write_text(json.dumps(all_metrics, indent=2))

    # snapshot_thresholds.json
    thr_out = {name: {"threshold": thresholds[name]} for name in thresholds}
    (mdl_path / "snapshot_thresholds.json").write_text(json.dumps(thr_out, indent=2))
    log.info("snapshot_thresholds.json kaydedildi")

    # pkl kaydet
    for name, m in trained.items():
        pkl_path = mdl_path / f"snapshot_{name}.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump(m, f)
        log.info("pkl kaydedildi: %s", pkl_path.name)

    # Grafikler
    save_roc(predictions, y_test, fig_path)
    save_pr(predictions, y_test, fig_path)
    save_metric_bar(all_metrics, fig_path)
    save_calibration(predictions, y_test, all_metrics, fig_path)
    save_feature_importance(trained["xgboost"], trained["random_forest"], feature_order, fig_path)
    save_confusion_matrix(predictions, y_test, thresholds, fig_path)

    log.info("train_5_models.py tamamlandi. Metrikler: %s", out_path / "metrics_5_models.json")
    return all_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="5 ML model egitimi")
    parser.add_argument("--csv", default="../../data/processed/processed_setAB.csv")
    parser.add_argument("--splits", default="../../adim_3_2026-05-07/ciktilar/splits.json")
    parser.add_argument("--feature-stats", default="../../adim_3_2026-05-07/ciktilar/feature_stats.json")
    parser.add_argument("--out-dir", default="../ciktilar")
    parser.add_argument("--fig-dir", default="../grafik_diagramlar")
    parser.add_argument("--models-dir", default="../../backend/artifacts/models")
    args = parser.parse_args()
    main(
        csv=args.csv,
        splits=args.splits,
        feature_stats=args.feature_stats,
        out_dir=args.out_dir,
        fig_dir=args.fig_dir,
        models_dir=args.models_dir,
    )
