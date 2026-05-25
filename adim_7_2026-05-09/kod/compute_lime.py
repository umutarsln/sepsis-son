"""Adim 7 — LIME local explanation.

Her ML modeli (XGB / RF / LR) icin 3 ornek hasta (TP / FP / FN) uzerinde
LIME yerel aciklama uretir. HTML ve JSON ciktilari kaydedilir.

Kullanim:
    python compute_lime.py
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

FEATURE_ORDER = [
    "HR", "O2Sat", "Temp", "MAP", "Resp",
    "BUN", "Chloride", "Creatinine", "Glucose", "Hct", "Hgb",
    "WBC", "Platelets",
    "Age", "HospAdmTime", "ICULOS",
    "Gender_0", "Gender_1",
]

LIME_MODELS = ["xgboost", "random_forest", "logistic_regression"]

BASE = Path(__file__).resolve().parents[2]
MODELS_DIR = BASE / "backend" / "artifacts" / "models"
SPLITS_PATH = BASE / "adim_3_2026-05-07" / "ciktilar" / "splits.json"
PROCESSED_CSV = BASE / "data" / "processed" / "processed_setAB.csv"
THRESHOLDS_PATH = MODELS_DIR / "snapshot_thresholds.json"
OUT_DIR = BASE / "adim_7_2026-05-09" / "ciktilar"
FIG_DIR = BASE / "adim_7_2026-05-09" / "grafik_diagramlar"
BACKEND_LIME_DIR = BASE / "backend" / "artifacts" / "results" / "explainability"


def load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train/test flat feature matrislerini yukler.

    Returns:
        (X_train, y_train, X_test, y_test) numpy dizileri.
    """
    df = pd.read_csv(PROCESSED_CSV)
    splits = json.loads(SPLITS_PATH.read_text())
    train_ids = set(splits.get("train_patients", splits.get("train", [])))
    test_ids = set(splits.get("test_patients", splits.get("test", [])))
    tr = df[df["Patient_ID"].isin(train_ids)]
    te = df[df["Patient_ID"].isin(test_ids)]
    X_tr = tr[FEATURE_ORDER].to_numpy(dtype=np.float32)
    y_tr = tr["HorizonLabel"].to_numpy(dtype=np.int32)
    X_te = te[FEATURE_ORDER].to_numpy(dtype=np.float32)
    y_te = te["HorizonLabel"].to_numpy(dtype=np.int32)
    log.info("Veri yuklendi: train=%d test=%d", len(X_tr), len(X_te))
    return X_tr, y_tr, X_te, y_te


def load_model(model_id: str) -> object:
    """Snapshot ML modelini diskten yukler."""
    path = MODELS_DIR / f"snapshot_{model_id}.pkl"
    with path.open("rb") as fh:
        return pickle.load(fh)


def load_threshold(model_id: str, thresholds: dict[str, dict[str, float]]) -> float:
    """Model bazli karar esigini doner."""
    return float(thresholds.get(model_id, {}).get("threshold", 0.5))


def select_tp_fp_fn(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, int]:
    """TP / FP / FN icin ornek indeks secer.

    Args:
        y_true: Gercek etiketler.
        y_prob: Pozitif sinif olasiliklari.
        threshold: Karar esigi.

    Returns:
        {'tp': idx, 'fp': idx, 'fn': idx} sozlugu.
    """
    pred = (y_prob >= threshold).astype(int)
    tp_mask = (y_true == 1) & (pred == 1)
    fp_mask = (y_true == 0) & (pred == 1)
    fn_mask = (y_true == 1) & (pred == 0)

    def pick_highest(mask: np.ndarray, descending: bool = True) -> int | None:
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return None
        probs = y_prob[idxs]
        if descending:
            return int(idxs[np.argmax(probs)])
        return int(idxs[np.argmin(probs)])

    tp_idx = pick_highest(tp_mask, descending=True)
    fp_idx = pick_highest(fp_mask, descending=True)
    fn_idx = pick_highest(fn_mask, descending=False)

    # Dusuk esikli modellerde FN bos kalabilir; en dusuk olasilikli sepsis satirina dus.
    if fn_idx is None:
        sepsis_idxs = np.where(y_true == 1)[0]
        fn_idx = int(sepsis_idxs[np.argmin(y_prob[sepsis_idxs])])
        log.warning("FN maskesi bos; fallback sepsis satiri secildi: test[%d]", fn_idx)
    if tp_idx is None:
        sepsis_idxs = np.where(y_true == 1)[0]
        tp_idx = int(sepsis_idxs[np.argmax(y_prob[sepsis_idxs])])
        log.warning("TP maskesi bos; fallback sepsis satiri secildi: test[%d]", tp_idx)
    if fp_idx is None:
        neg_idxs = np.where(y_true == 0)[0]
        fp_idx = int(neg_idxs[np.argmax(y_prob[neg_idxs])])
        log.warning("FP maskesi bos; fallback non-sepsis satiri secildi: test[%d]", fp_idx)

    log.info(
        "Hasta secimi — TP[%d]=%.3f FP[%d]=%.3f FN[%d]=%.3f",
        tp_idx,
        y_prob[tp_idx],
        fp_idx,
        y_prob[fp_idx],
        fn_idx,
        y_prob[fn_idx],
    )
    return {"tp": tp_idx, "fp": fp_idx, "fn": fn_idx}


def run_lime(
    model_id: str,
    model: object,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    y_prob: np.ndarray,
    selection: dict[str, int],
    fig_dir: Path,
) -> list[dict]:
    """Tek model icin LIME aciklamalarini uretir ve HTML kaydeder.

    Args:
        model_id: Model kimligi (xgboost, random_forest, ...).
        model: Sklearn uyumlu siniflandirici.
        X_train: Egitim feature matrisi.
        X_test: Test feature matrisi.
        y_test: Test gercek etiketleri.
        y_prob: Test tahmin olasiliklari.
        selection: TP/FP/FN indeks sozlugu.
        fig_dir: HTML cikti dizini.

    Returns:
        3 hasta icin aciklama listesi.
    """
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError:
        log.error("lime yuklu degil: pip install lime")
        raise

    fig_dir.mkdir(parents=True, exist_ok=True)

    explainer = LimeTabularExplainer(
        X_train,
        feature_names=FEATURE_ORDER,
        class_names=["Negatif", "Pozitif"],
        mode="classification",
        random_state=42,
    )

    results: list[dict] = []
    patient_types = [
        ("tp", "True Positive"),
        ("fp", "False Positive"),
        ("fn", "False Negative"),
    ]

    for file_idx, (key, label) in enumerate(patient_types, start=1):
        idx = selection[key]
        x = X_test[idx]

        log.info(
            "LIME [%s] %s (test[%d]) true=%d prob=%.3f",
            model_id,
            label,
            idx,
            y_test[idx],
            y_prob[idx],
        )

        explanation = explainer.explain_instance(
            x,
            model.predict_proba,
            num_features=10,
            num_samples=100,
        )

        html_path = fig_dir / f"lime_{model_id}_patient_{file_idx}.html"
        html_path.write_text(explanation.as_html(), encoding="utf-8")
        log.info("HTML kaydedildi: %s", html_path.name)

        top_features = [
            {"feature": feat, "weight": float(weight)}
            for feat, weight in explanation.as_list()
        ]
        results.append(
            {
                "model_id": model_id,
                "patient_type": key,
                "patient_label": label,
                "test_index": int(idx),
                "true_label": int(y_test[idx]),
                "predicted_prob": float(y_prob[idx]),
                "top10_features": top_features,
            }
        )

    return results


def main() -> None:
    """Tum LIME modelleri icin aciklamalari calistirir."""
    np.random.seed(42)
    X_train, _y_train, X_test, y_test = load_data()
    thresholds = json.loads(THRESHOLDS_PATH.read_text())

    by_model: dict[str, list[dict]] = {}

    for model_id in LIME_MODELS:
        model = load_model(model_id)
        threshold = load_threshold(model_id, thresholds)
        y_prob = model.predict_proba(X_test)[:, 1]
        log.info("[%s] esik=%.4f pos_rate=%.2f%%", model_id, threshold, 100 * y_test.mean())

        selection = select_tp_fp_fn(y_test, y_prob, threshold)
        by_model[model_id] = run_lime(
            model_id,
            model,
            X_train,
            X_test,
            y_test,
            y_prob,
            selection,
            FIG_DIR,
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BACKEND_LIME_DIR.mkdir(parents=True, exist_ok=True)

    by_model_path = OUT_DIR / "lime_explanations_by_model.json"
    by_model_path.write_text(json.dumps(by_model, indent=2), encoding="utf-8")
    (BACKEND_LIME_DIR / "lime_explanations_by_model.json").write_text(
        json.dumps(by_model, indent=2),
        encoding="utf-8",
    )

    # Geri uyumluluk: xgboost tek-dosya ciktisi
    legacy_path = OUT_DIR / "lime_explanations.json"
    legacy_path.write_text(json.dumps(by_model["xgboost"], indent=2), encoding="utf-8")
    (BACKEND_LIME_DIR / "lime_explanations.json").write_text(
        json.dumps(by_model["xgboost"], indent=2),
        encoding="utf-8",
    )

    log.info("JSON kaydedildi: lime_explanations_by_model.json")
    log.info("=== compute_lime.py tamamlandi ===")


if __name__ == "__main__":
    main()
