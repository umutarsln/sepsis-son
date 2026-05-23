"""Optuna h=6 en iyi parametrelerle modelleri egitir ve backend'e yazar.

metrics_optuna_h6.json icindeki best params kullanilir; Optuna aramasi tekrarlanmaz.

Kullanim:
    python apply_optuna_backend.py
"""

from __future__ import annotations

import json
import logging
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
METRICS_JSON = Path(__file__).resolve().parents[1] / "ciktilar" / "metrics_optuna_h6.json"
CSV = ROOT / "data" / "processed" / "processed_setAB.csv"
SPLITS = ROOT / "adim_3_2026-05-07" / "ciktilar" / "splits.json"
FEATURE_STATS = ROOT / "adim_3_2026-05-07" / "ciktilar" / "feature_stats.json"
BACKEND_MODELS = ROOT / "backend" / "artifacts" / "models"


def load_train_matrix() -> tuple[np.ndarray, np.ndarray, list[str], float]:
    """HorizonLabel ile egitim matrisini yukler.

    Returns:
        X_train, y_train, feature_order, scale_pos_weight
    """
    df = pd.read_csv(CSV)
    splits = json.loads(SPLITS.read_text())
    feature_stats = json.loads(FEATURE_STATS.read_text())
    feature_order: list[str] = feature_stats["feature_order"]
    train_ids = set(splits["train_patients"])

    df_train = df[df["Patient_ID"].isin(train_ids)]
    X_train = df_train[feature_order].values.astype(np.float32)
    y_train = df_train["HorizonLabel"].values.astype(int)
    spw = float((y_train == 0).sum()) / float((y_train == 1).sum())
    log.info("Train: %d satir, pozitif=%.2f%%, scale_pos_weight=%.2f", len(y_train), 100 * y_train.mean(), spw)
    return X_train, y_train, feature_order, spw


def main() -> None:
    """En iyi parametrelerle XGB/RF egitir ve backend snapshot pklleri gunceller."""
    metrics = json.loads(METRICS_JSON.read_text())
    xgb_p = metrics["optuna_params"]["xgboost"]
    rf_p = metrics["optuna_params"]["random_forest"]

    X_train, y_train, _features, spw = load_train_matrix()

    xgb = XGBClassifier(
        **xgb_p,
        scale_pos_weight=spw,
        eval_metric="logloss",
        verbosity=0,
        random_state=42,
    )
    log.info("XGB egitiliyor...")
    xgb.fit(X_train, y_train)

    rf = RandomForestClassifier(
        **rf_p,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    log.info("RF egitiliyor...")
    rf.fit(X_train, y_train)

    BACKEND_MODELS.mkdir(parents=True, exist_ok=True)
    for name, model in [("xgboost", xgb), ("random_forest", rf)]:
        path = BACKEND_MODELS / f"snapshot_{name}.pkl"
        with open(path, "wb") as f:
            pickle.dump(model, f)
        size_mb = path.stat().st_size / 1024 / 1024
        log.info("Kaydedildi: %s (%.1f MB)", path.name, size_mb)


if __name__ == "__main__":
    main()
