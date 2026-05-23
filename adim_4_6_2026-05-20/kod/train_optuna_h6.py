"""h=6 erken uyari icin Optuna hiperparametre iyilestirmesi (Faz 4.6).

sepsis-early-detection'dan alinan guvenli teknikler:
  - Optuna ile Bayesian hiperparametre arama (XGB + RF)
  - metadata.json ile model versiyonlama

Bilincli olarak ALINMAYAN teknikler (erken teshis protokolune uygun degil):
  - SMOTEENN 1:1 (hasta-bazli split ile yapay metrik sismesi)
  - SepsisLabel / h=0 hedefi (anlik tespit)
  - Patient_ID, Hour, Unit1/2 feature olarak
  - Satir-bazli CV (hasta ici sizinti riski)

Protokol:
  - Hedef: HorizonLabel (h=6)
  - Denge: scale_pos_weight (XGB) / class_weight balanced (RF) — SMOTE yok
  - Optuna metrigi: val AUROC (hasta-bazli ayri val seti)
  - Test raporu: Spec>=0.85 esigi (Faz 4 ile ayni)

Kullanim:
    python train_optuna_h6.py \\
        --csv ../../data/processed/processed_setAB.csv \\
        --splits ../../adim_3_2026-05-07/ciktilar/splits.json \\
        --feature-stats ../../adim_3_2026-05-07/ciktilar/feature_stats.json \\
        --baseline-json ../../adim_4_2026-05-07/ciktilar/metrics_5_models.json \\
        --out-dir ../ciktilar \\
        --fig-dir ../grafik_diagramlar
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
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
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

TARGET_SPEC = 0.85
HORIZON_H = 6


def load_horizon_data(
    csv_path: str,
    splits_path: str,
    feature_stats_path: str,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[str],
]:
    """HorizonLabel (h=6) hedefiyle train/val/test matrislerini yukler.

    Args:
        csv_path: processed_setAB.csv yolu.
        splits_path: splits.json yolu.
        feature_stats_path: feature_stats.json yolu.

    Returns:
        X_train, y_train, X_val, y_val, X_test, y_test, feature_order
    """
    df = pd.read_csv(csv_path)
    splits = json.loads(Path(splits_path).read_text())
    feature_stats = json.loads(Path(feature_stats_path).read_text())
    feature_order: list[str] = feature_stats["feature_order"]

    train_ids = set(splits.get("train_patients", splits.get("train", [])))
    val_ids = set(splits.get("val_patients", splits.get("val", [])))
    test_ids = set(splits.get("test_patients", splits.get("test", [])))

    df_train = df[df["Patient_ID"].isin(train_ids)].copy()
    df_val = df[df["Patient_ID"].isin(val_ids)].copy()
    df_test = df[df["Patient_ID"].isin(test_ids)].copy()

    label_col = "HorizonLabel"
    if label_col not in df.columns:
        raise KeyError(f"{label_col} bulunamadi — CSV horizon=6 ile uretilmis olmali.")

    X_train = df_train[feature_order].values.astype(np.float32)
    y_train = df_train[label_col].values.astype(int)
    X_val = df_val[feature_order].values.astype(np.float32)
    y_val = df_val[label_col].values.astype(int)
    X_test = df_test[feature_order].values.astype(np.float32)
    y_test = df_test[label_col].values.astype(int)

    log.info(
        "h=%d veri — train=%d val=%d test=%d | pozitif: train=%.2f%% test=%.2f%%",
        HORIZON_H,
        len(y_train),
        len(y_val),
        len(y_test),
        100 * y_train.mean(),
        100 * y_test.mean(),
    )
    return X_train, y_train, X_val, y_val, X_test, y_test, feature_order


def threshold_at_specificity(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_spec: float = TARGET_SPEC,
) -> float:
    """Hedef specificity'yi saglayan minimum esigi bulur.

    Args:
        y_true: Gercek etiketler.
        y_prob: Model olasiliklari.
        target_spec: Hedef spesifite.

    Returns:
        Esik degeri.
    """
    fpr, _tpr, thresholds = roc_curve(y_true, y_prob)
    spec = 1 - fpr
    valid = thresholds[spec >= target_spec]
    return float(valid[-1]) if len(valid) > 0 else 0.5


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    """AUROC, AUPRC, Sens@Spec85, F1, Brier hesaplar.

    Args:
        y_true: Gercek etiketler.
        y_prob: Model olasiliklari.
        threshold: Siniflandirma esigi.

    Returns:
        Metrik sozlugu.
    """
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "sens_at_spec85": float(y_pred[y_true == 1].mean()) if (y_true == 1).any() else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "threshold": threshold,
    }


def optuna_xgb_h6(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    scale_pos_weight: float,
    n_trials: int,
) -> tuple[XGBClassifier, dict[str, Any], float]:
    """h=6 XGBoost icin Optuna ile val AUROC optimizasyonu yapar.

    Args:
        X_train: Orijinal (SMOTE'suz) egitim ozellikleri.
        y_train: Egitim etiketleri.
        X_val: Dogrulama ozellikleri (ayri hastalar).
        y_val: Dogrulama etiketleri.
        scale_pos_weight: neg/pos orani.
        n_trials: Optuna deneme sayisi.

    Returns:
        (en iyi model, best_params, best_val_auroc)
    """

    def objective(trial: optuna.Trial) -> float:
        """Tek trial icin val AUROC dondurur."""
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 450),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 2.0),
            "scale_pos_weight": scale_pos_weight,
            "eval_metric": "logloss",
            "verbosity": 0,
            "random_state": 42,
        }
        model = XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        prob = model.predict_proba(X_val)[:, 1]
        return float(roc_auc_score(y_val, prob))

    study = optuna.create_study(direction="maximize", study_name="xgb_h6")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    log.info("XGB Optuna — val_AUROC=%.4f | params=%s", study.best_value, study.best_params)

    best_params = {
        **study.best_params,
        "scale_pos_weight": scale_pos_weight,
        "eval_metric": "logloss",
        "verbosity": 0,
        "random_state": 42,
    }
    best_model = XGBClassifier(**best_params)
    best_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return best_model, study.best_params, float(study.best_value)


def optuna_rf_h6(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_trials: int,
) -> tuple[RandomForestClassifier, dict[str, Any], float]:
    """h=6 Random Forest icin Optuna ile val AUROC optimizasyonu yapar.

    n_estimators ust siniri model boyutunu kontrol etmek icin 250 ile sinirlandirildi.

    Args:
        X_train: Orijinal egitim ozellikleri.
        y_train: Egitim etiketleri.
        X_val: Dogrulama ozellikleri.
        y_val: Dogrulama etiketleri.
        n_trials: Optuna deneme sayisi.

    Returns:
        (en iyi model, best_params, best_val_auroc)
    """

    def objective(trial: optuna.Trial) -> float:
        """Tek trial icin val AUROC dondurur."""
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 250),
            "max_depth": trial.suggest_int("max_depth", 6, 24),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": -1,
        }
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_val)[:, 1]
        return float(roc_auc_score(y_val, prob))

    study = optuna.create_study(direction="maximize", study_name="rf_h6")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    log.info("RF Optuna — val_AUROC=%.4f | params=%s", study.best_value, study.best_params)

    best_params = {
        **study.best_params,
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": -1,
    }
    best_model = RandomForestClassifier(**best_params)
    best_model.fit(X_train, y_train)
    return best_model, study.best_params, float(study.best_value)


def save_model_metadata(
    out_dir: Path,
    model_key: str,
    display_name: str,
    metrics: dict[str, float],
    params: dict[str, Any],
    eval_split: str = "test",
) -> None:
    """early-detection uyumlu metadata.json kaydeder.

    Args:
        out_dir: Cikti dizini.
        model_key: Dosya adi oneki (ornegin xgboost).
        display_name: Insan okunur model adi.
        metrics: Test metrikleri.
        params: En iyi hiperparametreler.
        eval_split: Degerlendirme seti adi.
    """
    payload = {
        "name": display_name,
        "version": "h6_optuna_v1",
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "task": {"horizon_hours": HORIZON_H, "label": "HorizonLabel"},
        "eval_split": eval_split,
        "threshold_policy": f"specificity>={TARGET_SPEC} on validation",
        "metrics": {
            "AUC-ROC": metrics["auroc"],
            "AUPRC": metrics["auprc"],
            "F1 Score": metrics["f1"],
            "Sensitivity_at_Spec85": metrics["sens_at_spec85"],
            "Brier": metrics["brier"],
            "threshold": metrics["threshold"],
        },
        "params": params,
        "tags": ["h6", "optuna", "early_detection_adapted", "no_smote"],
    }
    path = out_dir / f"metadata_{model_key}_h6.json"
    path.write_text(json.dumps(payload, indent=2))
    log.info("metadata kaydedildi: %s", path.name)


def save_comparison_chart(
    baseline: dict[str, dict],
    optimized: dict[str, dict],
    fig_dir: Path,
) -> None:
    """Faz 4 baseline vs Optuna h=6 AUROC/AUPRC karsilastirma grafigi uretir.

    Args:
        baseline: Faz 4 metrics_5_models.json icerigi.
        optimized: Optuna sonrasi metrikler (xgboost, random_forest).
        fig_dir: PNG cikti dizini.
    """
    models = ["xgboost", "random_forest"]
    labels = ["XGBoost", "Random Forest"]
    x = np.arange(len(models))
    width = 0.35

    b_auroc = [baseline[m]["auroc"] for m in models]
    o_auroc = [optimized[m]["auroc"] for m in models]
    b_auprc = [baseline[m]["auprc"] for m in models]
    o_auprc = [optimized[m]["auprc"] for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.bar(x - width / 2, b_auroc, width, label="Faz 4 (grid/sabit)", color="#1f77b4")
    ax1.bar(x + width / 2, o_auroc, width, label="Faz 4.6 (Optuna h=6)", color="#ff7f0e")
    for i, (bv, ov) in enumerate(zip(b_auroc, o_auroc)):
        ax1.text(i - width / 2, bv + 0.005, f"{bv:.3f}", ha="center", fontsize=8)
        ax1.text(i + width / 2, ov + 0.005, f"{ov:.3f}", ha="center", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("AUROC")
    ax1.set_title("Test AUROC — Baseline vs Optuna (h=6)")
    ax1.set_ylim(0.75, 0.88)
    ax1.legend()

    ax2.bar(x - width / 2, b_auprc, width, label="Faz 4 (grid/sabit)", color="#1f77b4")
    ax2.bar(x + width / 2, o_auprc, width, label="Faz 4.6 (Optuna h=6)", color="#ff7f0e")
    for i, (bv, ov) in enumerate(zip(b_auprc, o_auprc)):
        ax2.text(i - width / 2, bv + 0.003, f"{bv:.3f}", ha="center", fontsize=8)
        ax2.text(i + width / 2, ov + 0.003, f"{ov:.3f}", ha="center", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("AUPRC")
    ax2.set_title("Test AUPRC — Baseline vs Optuna (h=6)")
    ax2.set_ylim(0.10, 0.22)
    ax2.legend()

    plt.suptitle("Erken Uyari (h=6): Optuna Iyilestirmesi", fontsize=13)
    plt.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / "baseline_vs_optuna_h6.png"
    plt.savefig(out)
    plt.close(fig)
    log.info("Grafik kaydedildi: %s", out.name)


def save_methodology_adoptions(out_dir: Path) -> None:
    """early-detection'dan alinan/alinmayan teknikleri belgeleyen JSON yazar.

    Args:
        out_dir: Cikti dizini.
    """
    payload = {
        "reference_project": "sepsis-early-detection",
        "adopted": [
            "Optuna Bayesian HPO (XGB + RF)",
            "metadata.json model versiyonlama",
            "Val AUROC ile hiperparametre secimi",
        ],
        "rejected_for_h6_early_detection": [
            "SMOTEENN 1:1 (hasta-bazli split ile yapay metrik sismesi)",
            "SepsisLabel / anlik tespit hedefi",
            "Patient_ID, Hour, Unit1/2 feature olarak",
            "Satir-bazli cross_validate (hasta ici sizinti)",
            "F1 optimizasyonu resampled CV uzerinde",
            "Split-bazli IterativeImputer (train-only scaler zaten var)",
        ],
        "our_protocol": {
            "label": "HorizonLabel",
            "horizon_hours": HORIZON_H,
            "features": 18,
            "imbalance": "scale_pos_weight / class_weight (SMOTE yok)",
            "split": "patient-level frozen splits.json",
            "threshold": f"validation Spec>={TARGET_SPEC}",
            "report_metrics_on": "test",
        },
    }
    path = out_dir / "methodology_adoptions.json"
    path.write_text(json.dumps(payload, indent=2))
    log.info("Metodoloji ozeti: %s", path.name)


def main(
    csv: str,
    splits: str,
    feature_stats: str,
    baseline_json: str,
    out_dir: str,
    fig_dir: str,
    models_dir: str | None,
    xgb_trials: int,
    rf_trials: int,
    update_backend: bool,
) -> dict[str, dict]:
    """Optuna h=6 egitim ve karsilastirma boru hattini calistirir.

    Args:
        csv: processed_setAB.csv yolu.
        splits: splits.json yolu.
        feature_stats: feature_stats.json yolu.
        baseline_json: Faz 4 metrics_5_models.json yolu.
        out_dir: JSON cikti dizini.
        fig_dir: PNG dizini.
        models_dir: Opsiyonel pkl guncelleme dizini.
        xgb_trials: XGB Optuna trial sayisi.
        rf_trials: RF Optuna trial sayisi.
        update_backend: Test AUROC iyilesirse backend pkl guncelle.

    Returns:
        Optuna sonrasi metrik sozlugu.
    """
    out_path = Path(out_dir)
    fig_path = Path(fig_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fig_path.mkdir(parents=True, exist_ok=True)

    baseline = json.loads(Path(baseline_json).read_text())
    X_train, y_train, X_val, y_val, X_test, y_test, _feature_order = load_horizon_data(
        csv, splits, feature_stats
    )
    scale_pos_weight = float((y_train == 0).sum()) / float((y_train == 1).sum())

    log.info("=== XGB Optuna (%d trial, SMOTE yok) ===", xgb_trials)
    xgb_model, xgb_params, xgb_val_auroc = optuna_xgb_h6(
        X_train, y_train, X_val, y_val, scale_pos_weight, n_trials=xgb_trials
    )

    log.info("=== RF Optuna (%d trial, SMOTE yok) ===", rf_trials)
    rf_model, rf_params, rf_val_auroc = optuna_rf_h6(
        X_train, y_train, X_val, y_val, n_trials=rf_trials
    )

    optimized_metrics: dict[str, dict] = {}
    val_probs: dict[str, np.ndarray] = {}
    test_probs: dict[str, np.ndarray] = {}
    models = {"xgboost": xgb_model, "random_forest": rf_model}
    display = {"xgboost": "XGBoost (Optuna h=6)", "random_forest": "Random Forest (Optuna h=6)"}

    for key, model in models.items():
        val_probs[key] = model.predict_proba(X_val)[:, 1]
        test_probs[key] = model.predict_proba(X_test)[:, 1]
        thr = threshold_at_specificity(y_val, val_probs[key])
        metrics = compute_metrics(y_test, test_probs[key], thr)
        optimized_metrics[key] = metrics
        log.info(
            "%-20s test AUROC=%.4f (base=%.4f Δ=%+.4f) AUPRC=%.4f F1=%.4f",
            key,
            metrics["auroc"],
            baseline[key]["auroc"],
            metrics["auroc"] - baseline[key]["auroc"],
            metrics["auprc"],
            metrics["f1"],
        )
        params_for_meta = xgb_params if key == "xgboost" else rf_params
        save_model_metadata(out_path, key, display[key], metrics, params_for_meta)

        models_subdir = out_path / "models"
        models_subdir.mkdir(parents=True, exist_ok=True)
        pkl_out = models_subdir / f"snapshot_{key}.pkl"
        with open(pkl_out, "wb") as f:
            pickle.dump(model, f)
        log.info("Model kaydedildi: %s", pkl_out)

    comparison = {
        "horizon_hours": HORIZON_H,
        "baseline_source": str(baseline_json),
        "baseline_test": {k: baseline[k] for k in ["xgboost", "random_forest"]},
        "optuna_test": optimized_metrics,
        "val_auroc_during_search": {"xgboost": xgb_val_auroc, "random_forest": rf_val_auroc},
        "optuna_params": {"xgboost": xgb_params, "random_forest": rf_params},
        "delta_auroc": {
            k: optimized_metrics[k]["auroc"] - baseline[k]["auroc"] for k in optimized_metrics
        },
    }
    (out_path / "metrics_optuna_h6.json").write_text(json.dumps(comparison, indent=2))
    (out_path / "xgb_optuna_h6_params.json").write_text(json.dumps(xgb_params, indent=2))
    (out_path / "rf_optuna_h6_params.json").write_text(json.dumps(rf_params, indent=2))

    save_comparison_chart(baseline, optimized_metrics, fig_path)
    save_methodology_adoptions(out_path)

    if update_backend and models_dir:
        mdl_path = Path(models_dir)
        mdl_path.mkdir(parents=True, exist_ok=True)
        for key in models:
            if optimized_metrics[key]["auroc"] > baseline[key]["auroc"]:
                src = out_path / "models" / f"snapshot_{key}.pkl"
                dst = mdl_path / f"snapshot_{key}.pkl"
                dst.write_bytes(src.read_bytes())
                log.info("Backend guncellendi (AUROC iyilesti): %s", dst.name)
            else:
                log.info("Backend korundu (iyilesme yok): %s", key)

    log.info("Faz 4.6 tamamlandi: %s", out_path / "metrics_optuna_h6.json")
    return optimized_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="h=6 Optuna hiperparametre iyilestirmesi")
    parser.add_argument("--csv", default="../../data/processed/processed_setAB.csv")
    parser.add_argument("--splits", default="../../adim_3_2026-05-07/ciktilar/splits.json")
    parser.add_argument("--feature-stats", default="../../adim_3_2026-05-07/ciktilar/feature_stats.json")
    parser.add_argument(
        "--baseline-json",
        default="../../adim_4_2026-05-07/ciktilar/metrics_5_models.json",
    )
    parser.add_argument("--out-dir", default="../ciktilar")
    parser.add_argument("--fig-dir", default="../grafik_diagramlar")
    parser.add_argument("--models-dir", default="../../backend/artifacts/models")
    parser.add_argument("--xgb-trials", type=int, default=25)
    parser.add_argument("--rf-trials", type=int, default=12)
    parser.add_argument(
        "--update-backend",
        action="store_true",
        help="Test AUROC iyilesirse snapshot pkl dosyalarini guncelle",
    )
    args = parser.parse_args()
    main(
        csv=args.csv,
        splits=args.splits,
        feature_stats=args.feature_stats,
        baseline_json=args.baseline_json,
        out_dir=args.out_dir,
        fig_dir=args.fig_dir,
        models_dir=args.models_dir,
        xgb_trials=args.xgb_trials,
        rf_trials=args.rf_trials,
        update_backend=args.update_backend,
    )
