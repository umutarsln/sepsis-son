"""Yalnizca Random Forest modellerini horizon bazinda yeniden egitir (kucuk pkl)."""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from train_horizon_models import HORIZON_CFG, MODELS_DIR, ROOT, SPLITS, TARGET_SPEC, _load_rf_params, load_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def threshold_at_specificity(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Spec>=0.85 esigini bulur."""
    fpr, _, th = roc_curve(y_true, y_prob)
    v = th[(1 - fpr) >= TARGET_SPEC]
    return float(v[-1]) if len(v) else 0.5


def retrain_rf(horizon: int) -> None:
    """Belirtilen horizon icin RF'yi Optuna parametreleriyle yeniden egitir."""
    cfg = HORIZON_CFG[horizon]
    X_train, y_train, X_val, y_val, X_test, y_test = load_data(cfg["csv"], cfg["label_col"])
    rf = RandomForestClassifier(**_load_rf_params(), class_weight="balanced", random_state=42, n_jobs=-1)
    log.info("RF egitim h=%d...", horizon)
    rf.fit(X_train, y_train)
    pkl = MODELS_DIR / f"{cfg['prefix']}_random_forest.pkl"
    with open(pkl, "wb") as f:
        pickle.dump(rf, f)
    prob_test = rf.predict_proba(X_test)[:, 1]
    prob_val = rf.predict_proba(X_val)[:, 1]
    thr = threshold_at_specificity(y_val, prob_val)
    log.info(
        "h=%d RF test AUROC=%.4f AUPRC=%.4f pkl=%.1f MB",
        horizon,
        roc_auc_score(y_test, prob_test),
        average_precision_score(y_test, prob_test),
        pkl.stat().st_size / 1024 / 1024,
    )
    thr_path = MODELS_DIR / cfg["thresholds_file"]
    raw = json.loads(thr_path.read_text()) if thr_path.exists() else {}
    raw["random_forest"] = {"threshold": thr}
    thr_path.write_text(json.dumps(raw, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, required=True, choices=[0, 24])
    args = parser.parse_args()
    retrain_rf(args.horizon)
