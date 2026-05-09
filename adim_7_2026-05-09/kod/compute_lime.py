"""Adim 7 — LIME local explanation.

3 ornek hasta (TP / FP / FN) icin XGBoost uzerinde LIME yerel aciklama uretir.
HTML ve JSON ciktilari kaydedilir.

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

BASE = Path(__file__).resolve().parents[2]
MODELS_DIR = BASE / "backend" / "artifacts" / "models"
SPLITS_PATH = BASE / "adim_3_2026-05-07" / "ciktilar" / "splits.json"
PROCESSED_CSV = BASE / "data" / "processed" / "processed_setAB.csv"
THRESHOLDS_PATH = BASE / "backend" / "artifacts" / "models" / "snapshot_thresholds.json"
OUT_DIR = BASE / "adim_7_2026-05-09" / "ciktilar"
FIG_DIR = BASE / "adim_7_2026-05-09" / "grafik_diagramlar"


def load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train/test flat feature matrislerini yukler.

    Returns:
        (X_train, y_train, X_test, y_test) numpy dizileri.
    """
    df = pd.read_csv(PROCESSED_CSV)
    splits = json.loads(SPLITS_PATH.read_text())
    train_ids = set(splits.get("train_patients", splits.get("train", [])))
    test_ids  = set(splits.get("test_patients",  splits.get("test",  [])))
    tr = df[df["Patient_ID"].isin(train_ids)]
    te = df[df["Patient_ID"].isin(test_ids)]
    X_tr = tr[FEATURE_ORDER].to_numpy(dtype=np.float32)
    y_tr = tr["HorizonLabel"].to_numpy(dtype=np.int32)
    X_te = te[FEATURE_ORDER].to_numpy(dtype=np.float32)
    y_te = te["HorizonLabel"].to_numpy(dtype=np.int32)
    log.info("Veri yuklendi: train=%d test=%d", len(X_tr), len(X_te))
    return X_tr, y_tr, X_te, y_te


def select_tp_fp_fn(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, int]:
    """TP / FP / FN icin ornek indeks secer.

    Args:
        y_true: Gercek etiketler.
        y_prob: XGBoost pozitif sinif olasiliklari.
        threshold: Karar esigi.

    Returns:
        {'tp': idx, 'fp': idx, 'fn': idx} sozlugu.
    """
    pred = (y_prob >= threshold).astype(int)
    tp_mask = (y_true == 1) & (pred == 1)
    fp_mask = (y_true == 0) & (pred == 1)
    fn_mask = (y_true == 1) & (pred == 0)

    def pick_highest(mask: np.ndarray, descending: bool = True) -> int:
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            raise ValueError("Secim icin yeterli ornek yok")
        probs = y_prob[idxs]
        if descending:
            return int(idxs[np.argmax(probs)])
        return int(idxs[np.argmin(probs)])

    tp_idx = pick_highest(tp_mask, descending=True)
    fp_idx = pick_highest(fp_mask, descending=True)
    fn_idx = pick_highest(fn_mask, descending=False)

    log.info(
        "Hasta secimi — TP[%d]=%.3f FP[%d]=%.3f FN[%d]=%.3f",
        tp_idx, y_prob[tp_idx],
        fp_idx, y_prob[fp_idx],
        fn_idx, y_prob[fn_idx],
    )
    return {"tp": tp_idx, "fp": fp_idx, "fn": fn_idx}


def run_lime(
    model: object,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    y_prob: np.ndarray,
    selection: dict[str, int],
    out_dir: Path,
    fig_dir: Path,
) -> list[dict]:
    """LIME aciklamalarini uretir ve kaydeder.

    Args:
        model: XGBoost sklearn modeli.
        X_train: Egitim feature matrisi.
        X_test: Test feature matrisi.
        y_test: Test gercek etiketleri.
        y_prob: Test tahmin olasiliklari.
        selection: TP/FP/FN indeks sozlugu.
        out_dir: JSON cikti dizini.
        fig_dir: HTML cikti dizini.

    Returns:
        3 hasta icin aciklama listesi.
    """
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError:
        log.error("lime yuklu degil: pip install lime")
        raise

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    explainer = LimeTabularExplainer(
        X_train,
        feature_names=FEATURE_ORDER,
        class_names=["Negatif", "Pozitif"],
        mode="classification",
        random_state=42,
    )

    results = []
    patient_types = [("tp", "True Positive"), ("fp", "False Positive"), ("fn", "False Negative")]

    for file_idx, (key, label) in enumerate(patient_types, start=1):
        idx = selection[key]
        x = X_test[idx]

        log.info("LIME hesaplaniyor: %s (test[%d]) true=%d prob=%.3f",
                 label, idx, y_test[idx], y_prob[idx])

        explanation = explainer.explain_instance(
            x,
            model.predict_proba,
            num_features=10,
            num_samples=100,
        )

        # HTML kaydet
        html_path = fig_dir / f"lime_local_patient_{file_idx}.html"
        html_path.write_text(explanation.as_html(), encoding="utf-8")
        log.info("HTML kaydedildi: %s", html_path.name)

        # JSON icin top-10 feature katkisi
        top_features = [
            {"feature": feat, "weight": float(weight)}
            for feat, weight in explanation.as_list()
        ]
        results.append({
            "patient_type": key,
            "patient_label": label,
            "test_index": int(idx),
            "true_label": int(y_test[idx]),
            "predicted_prob": float(y_prob[idx]),
            "top10_features": top_features,
        })

    # lime_explanations.json kaydet
    lime_json_path = out_dir / "lime_explanations.json"
    lime_json_path.write_text(json.dumps(results, indent=2))
    log.info("JSON kaydedildi: lime_explanations.json")
    return results


def main() -> None:
    """LIME aciklamalarini calistirir."""
    np.random.seed(42)
    X_train, _y_train, X_test, y_test = load_data()

    # XGBoost yukle
    with open(MODELS_DIR / "snapshot_xgboost.pkl", "rb") as f:
        xgb_model = pickle.load(f)
    log.info("XGBoost yuklendi")

    # Esik
    thr_data = json.loads(THRESHOLDS_PATH.read_text())
    threshold = thr_data.get("xgboost", {}).get("threshold", 0.5)
    log.info("Esik: %.4f", threshold)

    # Tahminler
    y_prob = xgb_model.predict_proba(X_test)[:, 1]
    log.info(
        "Test tahminleri: pos_rate=%.2f%%  (prob>=thr)=%.2f%%",
        100 * y_test.mean(),
        100 * (y_prob >= threshold).mean(),
    )

    selection = select_tp_fp_fn(y_test, y_prob, threshold)
    run_lime(xgb_model, X_train, X_test, y_test, y_prob, selection, OUT_DIR, FIG_DIR)
    log.info("=== compute_lime.py tamamlandi ===")


if __name__ == "__main__":
    main()
