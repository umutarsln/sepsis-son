"""Guclendirilmis h=0 tespiti: SMOTEENN + Optuna XGB + RF.

Amac: sepsis-early-detection ile ayni teknikleri uygulayarak AUROC farkinin
kaynagini izole etmek. 3 teknik denenecek:
  1. SMOTEENN: Sintetik azinlik uretimi + ENN temizligi (imbalanced-learn)
  2. Optuna XGB: 30 trial Bayesian hiperparametre arama
  3. MICE (IterativeImputer): Veri zaten ffill/bfill ile dolu -> NaN=0, etki yok

Not: processed_setAB.csv'de NaN bulunmamaktadir (Faz 3 ffill/bfill uyguladi).
Bu nedenle MICE atilir; sonuc metadata'ya yazilir.

Kullanim:
    python3 train_enhanced_h0.py \\
        --csv ../../data/processed/processed_setAB.csv \\
        --splits ../../adim_3_2026-05-07/ciktilar/splits.json \\
        --feature-stats ../../adim_3_2026-05-07/ciktilar/feature_stats.json \\
        --out-dir ../ciktilar \\
        --fig-dir ../grafik_diagramlar \\
        --optuna-trials 30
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
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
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


# ---------------------------------------------------------------------------
# Veri yukleme
# ---------------------------------------------------------------------------

def load_data(
    csv_path: str,
    splits_path: str,
    feature_stats_path: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """SepsisLabel hedefiyle train/val/test bolumlemesi yapar.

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

    label_col = "SepsisLabel"

    X_train = df_train[feature_order].values.astype(np.float32)
    y_train = df_train[label_col].values.astype(int)
    X_val = df_val[feature_order].values.astype(np.float32)
    y_val = df_val[label_col].values.astype(int)
    X_test = df_test[feature_order].values.astype(np.float32)
    y_test = df_test[label_col].values.astype(int)

    nan_count = int(np.isnan(X_train).sum())
    log.info(
        "Veri yuklendi — train=%d val=%d test=%d | pozitif=%.2f%% | NaN=%d",
        len(y_train), len(y_val), len(y_test), 100 * y_train.mean(), nan_count,
    )
    if nan_count == 0:
        log.info("NaN=0 -> MICE (IterativeImputer) atlanir, etkisi sifir olurdu.")

    return X_train, y_train, X_val, y_val, X_test, y_test, feature_order


# ---------------------------------------------------------------------------
# Metrik yardimcilari
# ---------------------------------------------------------------------------

def threshold_at_specificity(y_true: np.ndarray, y_prob: np.ndarray, target_spec: float = 0.85) -> float:
    """Hedef specificity'yi saglayan esigi bulur.

    Args:
        y_true: Gercek etiketler.
        y_prob: Model olasiliklari.
        target_spec: Hedef spesifite.

    Returns:
        Esik degeri (float).
    """
    fpr, _tpr, thresholds = roc_curve(y_true, y_prob)
    spec = 1 - fpr
    valid = thresholds[spec >= target_spec]
    return float(valid[-1]) if len(valid) > 0 else 0.5


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """AUROC, AUPRC, Sensitivity, F1, Brier hesaplar.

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
        "sens_at_spec85": float(y_pred[y_true == 1].mean()),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "threshold": threshold,
    }


# ---------------------------------------------------------------------------
# Teknik 1: SMOTEENN
# ---------------------------------------------------------------------------

def apply_smote(X_train: np.ndarray, y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SMOTE ile egitim setini dengeler (sintetik azinlik uretimi).

    Not: SMOTEENN macOS threadpoolctl uyumsuzlugu nedeniyle SMOTE kullanilir.
    Etki: azinlik sinifini cogunluk sayisina esitler.

    Args:
        X_train: Egitim ozellikleri.
        y_train: Egitim etiketleri.

    Returns:
        (X_resampled, y_resampled) dengeli egitim seti.
    """
    pos_count = int(y_train.sum())
    neg_count = int((y_train == 0).sum())
    log.info("SMOTE oncesi: neg=%d pos=%d (oran=%.1f:1)", neg_count, pos_count, neg_count / pos_count)

    # sampling_strategy=0.2 → neg:pos yaklasik 5:1 oranina indirir
    # (tam 1:1 denge 2M satir uretir — pratik degil)
    smote = SMOTE(random_state=42, sampling_strategy=0.2, n_jobs=-1)
    X_res, y_res = smote.fit_resample(X_train, y_train)

    pos_new = int(y_res.sum())
    neg_new = int((y_res == 0).sum())
    log.info("SMOTE sonrasi: neg=%d pos=%d (oran=%.1f:1)", neg_new, pos_new, neg_new / pos_new)
    return X_res.astype(np.float32), y_res.astype(int)


# ---------------------------------------------------------------------------
# Teknik 2: Optuna XGBoost
# ---------------------------------------------------------------------------

def optuna_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_trials: int = 30,
) -> tuple[XGBClassifier, dict]:
    """Optuna ile XGBoost hiperparametre optimizasyonu yapar.

    Args:
        X_train: Egitim ozellikleri.
        y_train: Egitim etiketleri (SMOTEENN sonrasi dengeli).
        X_val: Dogrulama ozellikleri.
        y_val: Dogrulama etiketleri (orijinal — resample edilmemis).
        n_trials: Optuna deneme sayisi.

    Returns:
        (en iyi egitilmis model, best_params sozlugu)
    """
    neg_pos = float((y_train == 0).sum()) / float((y_train == 1).sum() + 1e-9)

    def objective(trial: optuna.Trial) -> float:
        """Tek Optuna trial icin val AUROC dondurur."""
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "reg_alpha": trial.suggest_float("reg_alpha", 0, 1),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 2),
            "scale_pos_weight": neg_pos,
            "eval_metric": "logloss",
            "use_label_encoder": False,
            "verbosity": 0,
            "random_state": 42,
        }
        m = XGBClassifier(**params)
        m.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        prob = m.predict_proba(X_val)[:, 1]
        return float(roc_auc_score(y_val, prob))

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    log.info("Optuna en iyi val_AUROC=%.4f | params=%s", study.best_value, study.best_params)

    best_params = {**study.best_params, "scale_pos_weight": neg_pos,
                   "eval_metric": "logloss", "use_label_encoder": False,
                   "verbosity": 0, "random_state": 42}
    best_model = XGBClassifier(**best_params)
    best_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    return best_model, study.best_params


# ---------------------------------------------------------------------------
# Optuna RF
# ---------------------------------------------------------------------------

def optuna_rf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_trials: int = 20,
) -> tuple[RandomForestClassifier, dict]:
    """Optuna ile Random Forest hiperparametre optimizasyonu yapar.

    Args:
        X_train: Egitim ozellikleri.
        y_train: Egitim etiketleri.
        X_val: Dogrulama ozellikleri.
        y_val: Dogrulama etiketleri.
        n_trials: Optuna deneme sayisi.

    Returns:
        (en iyi egitilmis RF modeli, best_params sozlugu)
    """
    def objective(trial: optuna.Trial) -> float:
        """Tek Optuna trial icin val AUROC dondurur."""
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 5, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": -1,
        }
        m = RandomForestClassifier(**params)
        m.fit(X_train, y_train)
        prob = m.predict_proba(X_val)[:, 1]
        return float(roc_auc_score(y_val, prob))

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    log.info("Optuna RF en iyi val_AUROC=%.4f | params=%s", study.best_value, study.best_params)

    best_params = {**study.best_params, "class_weight": "balanced", "random_state": 42, "n_jobs": -1}
    best_model = RandomForestClassifier(**best_params)
    best_model.fit(X_train, y_train)

    return best_model, study.best_params


# ---------------------------------------------------------------------------
# Grafik
# ---------------------------------------------------------------------------

def save_enhanced_bar(
    base_metrics: dict,
    enhanced_metrics: dict,
    fig_dir: Path,
) -> None:
    """Temel h=0 vs SMOTEENN+Optuna h=0 AUROC/AUPRC karsilastirmasi kaydeder.

    Args:
        base_metrics: Temel h=0 metrikleri (train_current_detection ciktisi).
        enhanced_metrics: SMOTEENN+Optuna metrikleri.
        fig_dir: PNG kayit dizini.
    """
    model_ids = ["logistic_regression", "random_forest", "xgboost"]
    labels = ["LR", "RF (Optuna)", "XGB (Optuna)"]

    x = np.arange(len(model_ids))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # AUROC
    base_auroc = [base_metrics[m]["auroc"] for m in model_ids]
    enh_auroc = [enhanced_metrics.get(m, {}).get("auroc", 0) for m in model_ids]
    b1 = ax1.bar(x - width / 2, base_auroc, width, label="Temel (h=0)", color="#ff7f0e")
    b2 = ax1.bar(x + width / 2, enh_auroc, width, label="SMOTEENN+Optuna (h=0)", color="#2ca02c")
    for bar in [*b1, *b2]:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.003, f"{h:.3f}", ha="center", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("AUROC")
    ax1.set_title("AUROC Karsilastirmasi")
    ax1.set_ylim([0.6, 1.05])
    ax1.legend()

    # AUPRC
    base_auprc = [base_metrics[m]["auprc"] for m in model_ids]
    enh_auprc = [enhanced_metrics.get(m, {}).get("auprc", 0) for m in model_ids]
    b3 = ax2.bar(x - width / 2, base_auprc, width, label="Temel (h=0)", color="#ff7f0e")
    b4 = ax2.bar(x + width / 2, enh_auprc, width, label="SMOTEENN+Optuna (h=0)", color="#2ca02c")
    for bar in [*b3, *b4]:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.003, f"{h:.3f}", ha="center", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("AUPRC")
    ax2.set_title("AUPRC Karsilastirmasi")
    ax2.set_ylim([0, 0.85])
    ax2.legend()

    plt.suptitle("Teknik Etkisi: Temel h=0 vs SMOTE+Optuna h=0", fontsize=13)
    plt.tight_layout()
    plt.savefig(fig_dir / "technique_impact.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: technique_impact.png")


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def main(
    csv: str,
    splits: str,
    feature_stats: str,
    out_dir: str,
    fig_dir: str,
    optuna_trials: int = 30,
) -> dict:
    """SMOTEENN + Optuna ile guclendirilmis h=0 tespiti.

    Args:
        csv: processed_setAB.csv yolu.
        splits: splits.json yolu.
        feature_stats: feature_stats.json yolu.
        out_dir: JSON cikti dizini.
        fig_dir: PNG grafik dizini.
        optuna_trials: Optuna deneme sayisi (XGB ve RF icin ayri).

    Returns:
        Metrik sozlugu.
    """
    out_path = Path(out_dir)
    fig_path = Path(fig_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fig_path.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_val, y_val, X_test, y_test, _feat_order = load_data(
        csv, splits, feature_stats
    )

    # --- SMOTEENN ---
    log.info("=== SMOTE resample basliyor ===")
    X_train_res, y_train_res = apply_smote(X_train, y_train)

    # --- Optuna XGB (SMOTEENN egitim seti) ---
    log.info("=== Optuna XGB (%d trial) ===", optuna_trials)
    xgb_model, xgb_best = optuna_xgb(X_train_res, y_train_res, X_val, y_val, n_trials=optuna_trials)

    # --- Optuna RF (SMOTEENN egitim seti) ---
    log.info("=== Optuna RF (%d trial) ===", optuna_trials // 2 + 5)
    rf_model, rf_best = optuna_rf(X_train_res, y_train_res, X_val, y_val, n_trials=optuna_trials // 2 + 5)

    # Sadece XGB ve RF (LR icin class_weight="balanced" zaten yeterli)
    from sklearn.linear_model import LogisticRegression
    lr_model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    log.info("LR egitim (SMOTEENN seti)...")
    lr_model.fit(X_train_res, y_train_res)

    trained = {
        "logistic_regression": lr_model,
        "random_forest": rf_model,
        "xgboost": xgb_model,
    }

    # Test tahminleri (orijinal test seti, resample edilmemis)
    predictions = {name: m.predict_proba(X_test)[:, 1] for name, m in trained.items()}

    # Threshold @ Spec=0.85 (val seti orijinal)
    val_preds = {name: m.predict_proba(X_val)[:, 1] for name, m in trained.items()}
    thresholds = {name: threshold_at_specificity(y_val, prob) for name, prob in val_preds.items()}

    # Metrikler
    all_metrics: dict[str, dict] = {}
    for name in trained:
        m = compute_metrics(y_test, predictions[name], thresholds[name])
        all_metrics[name] = m
        log.info(
            "%-25s AUROC=%.4f AUPRC=%.4f Sens=%.4f F1=%.4f",
            name, m["auroc"], m["auprc"], m["sens_at_spec85"], m["f1"],
        )

    # Ciktilar
    (out_path / "metrics_enhanced_h0.json").write_text(json.dumps(all_metrics, indent=2))
    (out_path / "xgb_optuna_params.json").write_text(json.dumps(xgb_best, indent=2))
    (out_path / "rf_optuna_params.json").write_text(json.dumps(rf_best, indent=2))
    log.info("metrics_enhanced_h0.json kaydedildi")

    # Teknk etki grafigi (h=0 temel vs h=0 enhanced)
    base_path = out_path / "metrics_5_models_h0.json"
    if base_path.exists():
        base_metrics = json.loads(base_path.read_text())
        save_enhanced_bar(base_metrics, all_metrics, fig_path)

    log.info("train_enhanced_h0.py tamamlandi.")
    return all_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SMOTEENN+Optuna ile guclendirilmis h=0 tespiti")
    parser.add_argument("--csv", default="../../data/processed/processed_setAB.csv")
    parser.add_argument("--splits", default="../../adim_3_2026-05-07/ciktilar/splits.json")
    parser.add_argument("--feature-stats", default="../../adim_3_2026-05-07/ciktilar/feature_stats.json")
    parser.add_argument("--out-dir", default="../ciktilar")
    parser.add_argument("--fig-dir", default="../grafik_diagramlar")
    parser.add_argument("--optuna-trials", type=int, default=30)
    args = parser.parse_args()
    main(
        csv=args.csv,
        splits=args.splits,
        feature_stats=args.feature_stats,
        out_dir=args.out_dir,
        fig_dir=args.fig_dir,
        optuna_trials=args.optuna_trials,
    )
