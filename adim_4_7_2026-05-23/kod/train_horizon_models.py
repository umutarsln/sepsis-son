"""h=0 ve h=24 icin 5 ML model egitir, backend artifact'larina yazar.

h=6 modelleri mevcut snapshot_*.pkl olarak kalir.

Kullanim:
    python train_horizon_models.py --horizon 0
    python train_horizon_models.py --horizon 24 --csv ../../data/processed/processed_setAB_h24.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "adim_3_2026-05-07/ciktilar/splits.json"
FEATURE_STATS = ROOT / "adim_3_2026-05-07/ciktilar/feature_stats.json"
MODELS_DIR = ROOT / "backend/artifacts/models"
OUT_DIR = Path(__file__).resolve().parents[1] / "ciktilar"

TARGET_SPEC = 0.85
XGB_BEST = {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 300}
RF_OPTUNA_PATH = ROOT / "adim_4_6_2026-05-20/ciktilar/rf_optuna_h6_params.json"


def _load_rf_params() -> dict:
    """Faz 4.6 Optuna RF hiperparametrelerini yukler (kucuk model boyutu)."""
    if RF_OPTUNA_PATH.exists():
        return json.loads(RF_OPTUNA_PATH.read_text())
    return {"n_estimators": 250, "max_depth": 10, "min_samples_split": 3, "min_samples_leaf": 7, "max_features": "log2"}

# horizon -> (dosya oneki, label sutunu, csv varsayilan)
HORIZON_CFG = {
    0: {
        "prefix": "current",
        "label_col": "SepsisLabel",
        "csv": ROOT / "data/processed/processed_setAB.csv",
        "thresholds_file": "current_thresholds.json",
    },
    24: {
        "prefix": "horizon24",
        "label_col": "HorizonLabel",
        "csv": ROOT / "data/processed/h24/processed_setAB.csv",
        "thresholds_file": "horizon24_thresholds.json",
    },
}


def load_data(csv_path: Path, label_col: str) -> tuple:
    """Train/val/test matrislerini yukler."""
    df = pd.read_csv(csv_path)
    splits = json.loads(SPLITS.read_text())
    features = json.loads(FEATURE_STATS.read_text())["feature_order"]

    train_ids = set(splits["train_patients"])
    val_ids = set(splits["val_patients"])
    test_ids = set(splits["test_patients"])

    parts = {
        "train": df[df["Patient_ID"].isin(train_ids)],
        "val": df[df["Patient_ID"].isin(val_ids)],
        "test": df[df["Patient_ID"].isin(test_ids)],
    }
    out = []
    for key in ("train", "val", "test"):
        out.append(parts[key][features].values.astype(np.float32))
        out.append(parts[key][label_col].values.astype(int))
    return tuple(out)


def threshold_at_specificity(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Spec>=0.85 esigini bulur."""
    fpr, _, th = roc_curve(y_true, y_prob)
    v = th[(1 - fpr) >= TARGET_SPEC]
    return float(v[-1]) if len(v) else 0.5


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> dict:
    """Test metriklerini hesaplar."""
    pred = (y_prob >= thr).astype(int)
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "sens_at_spec85": float(pred[y_true == 1].mean()) if (y_true == 1).any() else 0.0,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "threshold": thr,
    }


def train_horizon(horizon: int, csv_override: str | None = None) -> dict:
    """Belirtilen horizon icin 5 modeli egitir ve backend'e yazar.

    Args:
        horizon: 0 veya 24.
        csv_override: Opsiyonel CSV yolu.

    Returns:
        Metrik sozlugu.
    """
    cfg = HORIZON_CFG[horizon]
    csv_path = Path(csv_override) if csv_override else cfg["csv"]
    prefix = cfg["prefix"]
    label_col = cfg["label_col"]

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV bulunamadi: {csv_path}")

    X_train, y_train, X_val, y_val, X_test, y_test = load_data(csv_path, label_col)
    spw = float((y_train == 0).sum()) / max(float((y_train == 1).sum()), 1.0)
    log.info("h=%d train=%d pozitif=%.2f%% scale_pos_weight=%.1f", horizon, len(y_train), 100 * y_train.mean(), spw)

    rf_params = _load_rf_params()
    models = {
        "logistic_regression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        "random_forest": RandomForestClassifier(
            **rf_params,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(**XGB_BEST, scale_pos_weight=spw, eval_metric="logloss", verbosity=0, random_state=42),
        "gradient_boosting": GradientBoostingClassifier(n_estimators=200, random_state=42),
        "gaussian_nb": GaussianNB(),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    thresholds: dict[str, float] = {}
    metrics: dict[str, dict] = {}

    for name, model in models.items():
        log.info("Egitim h=%d: %s", horizon, name)
        model.fit(X_train, y_train)
        pkl_path = MODELS_DIR / f"{prefix}_{name}.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump(model, f)
        prob_val = model.predict_proba(X_val)[:, 1]
        prob_test = model.predict_proba(X_test)[:, 1]
        thr = threshold_at_specificity(y_val, prob_val)
        thresholds[name] = thr
        metrics[name] = compute_metrics(y_test, prob_test, thr)
        log.info(
            "  test AUROC=%.4f AUPRC=%.4f F1=%.4f",
            metrics[name]["auroc"],
            metrics[name]["auprc"],
            metrics[name]["f1"],
        )

    thr_path = MODELS_DIR / cfg["thresholds_file"]
    thr_path.write_text(json.dumps({k: {"threshold": v} for k, v in thresholds.items()}, indent=2))

    out_json = OUT_DIR / f"metrics_h{horizon}.json"
    out_json.write_text(json.dumps({"horizon": horizon, "label_col": label_col, "metrics": metrics}, indent=2))
    log.info("Backend: %s_* pkl + %s", prefix, thr_path.name)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, required=True, choices=[0, 24])
    parser.add_argument("--csv", default=None)
    args = parser.parse_args()
    train_horizon(args.horizon, args.csv)
