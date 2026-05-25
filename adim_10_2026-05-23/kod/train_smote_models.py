#!/usr/bin/env python3
"""Adim 10 — SMOTETomek + 20-feature v2 veri ile 5 ML model egitimi.

`processed_setAB_v2.csv` ve `feature_stats_v2.json` kullanilir; frozen splits.
SMOTETomek **yalnizca train** alt kumesine uygulanir (val/test dokunulmaz).

Bagimlilik: `pip install imbalanced-learn`
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import warnings
from pathlib import Path
from typing import Any, Optional

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.combine import SMOTETomek
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)

os.environ.setdefault("OMP_NUM_THREADS", "1")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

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
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "gradient_boosting": "Gradyan Artirma",
    "gaussian_nb": "Gaussian NB",
}

TARGET_SPEC = 0.85


def load_data_resampled(
    csv_path: str,
    splits_path: str,
    feature_stats_path: str,
    random_state: int = 42,
    max_train_rows_before_smote: Optional[int] = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[str],
    pd.DataFrame,
]:
    """v2 CSV yuklenir; istege bagli train satir ust sınırı sonra SMOTETomek ile dengelenir.

    Args:
        csv_path: Birlesik v2 işlenmis CSV dosyası.
        splits_path: Frozen hasta listelerinin JSON dosyası.
        feature_stats_path: `feature_stats_v2.json`.
        random_state: Ornekleme ve SMOTE tekrarı.
        max_train_rows_before_smote: Verilirse StratifiedShuffleSplit ile train satirlari SMOTE onc bu sayiya indirilir.
    """

    log.info("CSV okunuyor: %s", csv_path)
    df = pd.read_csv(csv_path)
    log.info("Ham satir=%d sutun=%d", len(df), df.shape[1])
    splits = json.loads(Path(splits_path).read_text(encoding="utf-8"))
    feature_stats = json.loads(Path(feature_stats_path).read_text(encoding="utf-8"))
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

    if (
        max_train_rows_before_smote is not None
        and len(df_train) > max_train_rows_before_smote
    ):
        sss = StratifiedShuffleSplit(
            n_splits=1,
            train_size=max_train_rows_before_smote,
            random_state=random_state,
        )
        ix_sub, _ = next(
            sss.split(
                np.zeros(len(df_train)), df_train[label_col].values.astype(np.int64)
            )
        )
        df_train = df_train.iloc[ix_sub].copy().reset_index(drop=True)
        log.warning(
            "OOM riskini azaltmak icin SMOTE onc train stratified alt-orneklem: %d satir.",
            len(df_train),
        )

    X_train = df_train[feature_order].values.astype(np.float32)
    y_train = df_train[label_col].values.astype(int)
    X_val = df_val[feature_order].values.astype(np.float32)
    y_val = df_val[label_col].values.astype(int)
    X_test = df_test[feature_order].values.astype(np.float32)
    y_test = df_test[label_col].values.astype(int)

    log.info("SMOTETomek fit_resample basliyor...")
    smo = SMOTETomek(random_state=random_state)
    X_tr_res, y_tr_res = smo.fit_resample(X_train, y_train)

    log.info(
        "SMOTETomek train: %d satir (%d poz) -> %d satir (%d poz)",
        len(y_train),
        int(y_train.sum()),
        len(y_tr_res),
        int(y_tr_res.sum()),
    )
    log.info(
        "Val=%d Test=%d | HorizonLabel+ test poz oran %.2f%%",
        len(y_val),
        len(y_test),
        100 * y_test.mean(),
    )

    return X_tr_res, y_tr_res, X_val, y_val, X_test, y_test, feature_order, df_test


def xgb_grid_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    scale_pos_weight: float,
) -> tuple[dict, float, list[dict]]:
    """max_depth x lr iceren basit izgara ile val AUROC secimi."""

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
            if auroc > best_auroc:
                best_auroc = auroc
                best_params = {"max_depth": md, "learning_rate": lr}

    return best_params, best_auroc, results


def threshold_at_specificity(
    y_true: np.ndarray, y_prob: np.ndarray, target_spec: float = 0.85
) -> float:
    """Hedef specificity icin ROC esigi."""

    fpr, _, thresholds = roc_curve(y_true, y_prob)
    spec = 1 - fpr
    valid = thresholds[spec >= target_spec]
    return float(valid[-1]) if len(valid) > 0 else 0.5


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """AUROC/AUPRC ve Spec85 politikasiyla F1 vb."""

    y_pred = (y_prob >= threshold).astype(int)
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "sens_at_spec85": float(y_pred[y_true == 1].mean()),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "threshold": threshold,
    }


def save_metric_bar(metrics: dict[str, dict], fig_dir: Path, fname: str) -> None:
    """Metrik cubuk grafikleri."""

    model_ids = list(metrics.keys())
    labels = [MODEL_DISPLAY[m] for m in model_ids]
    x = np.arange(len(model_ids))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, [metrics[m]["auroc"] for m in model_ids], width, label="AUROC")
    ax.bar(x, [metrics[m]["sens_at_spec85"] for m in model_ids], width, label="Sens@Spec0.85")
    ax.bar(x + width, [metrics[m]["f1"] for m in model_ids], width, label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.set_title("Adim10 v2 — SMOTETomek (+20f) Test Metrikleri")
    plt.tight_layout()
    plt.savefig(fig_dir / fname)
    plt.close(fig)


def main(
    csv: str,
    splits: str,
    feature_stats: str,
    out_dir: str,
    fig_dir: str,
    models_dir: str,
    max_train_rows_before_smote: Optional[int] = None,
) -> dict:
    """5 modeli SMOTETomek ile egitir.

    Args:
        csv: processed_setAB_v2 yolu.
        splits: Frozen splits JSON yolu.
        feature_stats: feature_stats_v2.json yolu.
        out_dir: Metrik/hedef klasorleri.
        fig_dir: ROC/metrik grafikleri.
        models_dir: snapshot_smote_*.pkl dizini.
        max_train_rows_before_smote: SMOTE oncesi train'i stratified kisarak RAM/OOM azaltilir;
            None ise tum train kullanilir.
    """

    od = Path(out_dir)
    fd = Path(fig_dir)
    md = Path(models_dir)
    od.mkdir(parents=True, exist_ok=True)
    fd.mkdir(parents=True, exist_ok=True)
    md.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_val, y_val, X_test, y_test, feature_order, _ = load_data_resampled(
        csv,
        splits,
        feature_stats,
        max_train_rows_before_smote=max_train_rows_before_smote,
    )

    neg_pos = float((y_train == 0).sum()) / float(max(1, (y_train == 1).sum()))
    log.info("Resampled train icin scale_pos_weight (neg/pos)=%.4f", neg_pos)

    best_xgb_params, _, grid_results = xgb_grid_search(
        X_train, y_train, X_val, y_val, neg_pos
    )
    (od / "xgb_smote_best_params.json").write_text(
        json.dumps(best_xgb_params, indent=2),
        encoding="utf-8",
    )

    models: dict[str, Any] = {
        "logistic_regression": LogisticRegression(class_weight=None, max_iter=2000, random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=300, class_weight=None, random_state=42, n_jobs=-1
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
        "gradient_boosting": GradientBoostingClassifier(n_estimators=200, random_state=42),
        "gaussian_nb": GaussianNB(),
    }

    trained: dict = {}
    for name, clf in models.items():
        log.info("Egitim: %s", name)
        clf.fit(X_train, y_train)
        trained[name] = clf

    val_preds = {name: m.predict_proba(X_val)[:, 1] for name, m in trained.items()}
    thresholds = {
        name: threshold_at_specificity(y_val, pr) for name, pr in val_preds.items()
    }

    preds = {name: m.predict_proba(X_test)[:, 1] for name, m in trained.items()}
    all_metrics: dict[str, dict] = {}
    for name in trained:
        all_metrics[name] = compute_metrics(y_test, preds[name], thresholds[name])
        log.info(
            "%-22s AUROC=%.4f AUPRC=%.4f F1=%.4f Sens@85=%.4f thr=%.4f",
            name,
            all_metrics[name]["auroc"],
            all_metrics[name]["auprc"],
            all_metrics[name]["f1"],
            all_metrics[name]["sens_at_spec85"],
            all_metrics[name]["threshold"],
        )

    (od / "metrics_5_models_smote_v2.json").write_text(json.dumps(all_metrics, indent=2))

    sns.set_palette("colorblind")
    fig, ax = plt.subplots(figsize=(8, 6))
    for mid, pb in preds.items():
        fpr_vals, tpr_vals, _ = roc_curve(y_test, pb)
        ax.plot(fpr_vals, tpr_vals, label=f"{MODEL_DISPLAY[mid]} AUC={roc_auc_score(y_test, pb):.3f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax.set_title("ROC — Adim10 v2 SMOTETomek")
    ax.legend()
    plt.savefig(fd / "roc_smote_v2.png")
    plt.close(fig)

    save_metric_bar(all_metrics, fd, "metric_bar_smote_v2.png")

    thr_out = {name: {"threshold": thresholds[name]} for name in thresholds}
    (md / "snapshot_smote_thresholds.json").write_text(json.dumps(thr_out, indent=2))

    for name, model in trained.items():
        dest = md / f"snapshot_smote_{name}.pkl"
        dest.write_bytes(pickle.dumps(model))

    return {"metrics_path": str(od / "metrics_5_models_smote_v2.json")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--csv",
        default=str(
            Path(__file__).resolve().parents[2] / "data" / "processed" / "processed_setAB_v2.csv"
        ),
    )
    ap.add_argument(
        "--splits",
        default=str(Path(__file__).resolve().parents[1] / "ciktilar" / "splits.json"),
    )
    ap.add_argument(
        "--feature-stats",
        default=str(Path(__file__).resolve().parents[1] / "ciktilar" / "feature_stats_v2.json"),
    )
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "ciktilar"))
    ap.add_argument(
        "--fig-dir", default=str(Path(__file__).resolve().parents[1] / "grafik_diagramlar")
    )
    ap.add_argument(
        "--models-dir",
        default=str(Path(__file__).resolve().parents[2] / "backend" / "artifacts" / "models"),
    )
    ap.add_argument(
        "--max-train-rows-before-smote",
        type=int,
        default=None,
        help="Tam train satirinden once stratified alt-ornek (RAM tasarrufu); None=tum train.",
    )
    a = ap.parse_args()
    res = main(
        csv=a.csv,
        splits=a.splits,
        feature_stats=a.feature_stats,
        out_dir=a.out_dir,
        fig_dir=a.fig_dir,
        models_dir=a.models_dir,
        max_train_rows_before_smote=a.max_train_rows_before_smote,
    )
    print(json.dumps(res, indent=2))

