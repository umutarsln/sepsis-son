"""Katman 3 — Temporal Slope Features (18 → 24).

HR, Temp ve MAP için 6-saatlik delta (slope) ve standart sapma featurelarını
üretir. XGBoost modelini 24 feature ile yeniden eğitir ve SHAP bar chart
üretir. NaN yönetimi: fillna(0) stratejisi ('değişim yok' varsayımı).

Kullanım:
    python 03_temporal_features.py
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)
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

# ---------------------------------------------------------------------------
# Yol sabitleri
# ---------------------------------------------------------------------------

BASE = Path(__file__).resolve().parents[2]
CSV_PATH = BASE / "data" / "processed" / "processed_setAB.csv"
SPLITS_PATH = BASE / "adim_3_2026-05-07" / "ciktilar" / "splits.json"
FEATURE_STATS_PATH = BASE / "adim_3_2026-05-07" / "ciktilar" / "feature_stats.json"
MODELS_DIR = BASE / "backend" / "artifacts" / "models"
OUT_DIR = BASE / "adim_7_5_2026-05-10" / "ciktilar"
FIG_DIR = BASE / "adim_7_5_2026-05-10" / "grafik_diagramlar"

OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SPEC = 0.85

FEATURE_ORDER_18 = [
    "HR", "O2Sat", "Temp", "MAP", "Resp",
    "BUN", "Chloride", "Creatinine", "Glucose", "Hct", "Hgb",
    "WBC", "Platelets",
    "Age", "HospAdmTime", "ICULOS",
    "Gender_0", "Gender_1",
]

SLOPE_FEATURES_6H = [
    "HR_slope6h", "HR_std6h",
    "Temp_slope6h", "Temp_std6h",
    "MAP_slope6h", "MAP_std6h",
]

FEATURE_ORDER_24 = FEATURE_ORDER_18 + SLOPE_FEATURES_6H


# ---------------------------------------------------------------------------
# Temporal slope feature üretimi
# ---------------------------------------------------------------------------

def build_slope_features(df: pd.DataFrame) -> pd.DataFrame:
    """HR, Temp ve MAP için 6-saatlik slope ve standart sapma hesaplar.

    NaN yönetimi: her hastanın ilk 6 saatinde diff(6) NaN üretir.
    fillna(0) ile doldurulur — 'değişim yok' semantik anlamı taşır
    çünkü ffill sonrası sabit değer gerçekten sıfır delta demektir.

    Args:
        df: processed_setAB.csv satırlarını içeren DataFrame.

    Returns:
        Slope sütunları eklenmiş DataFrame kopyası.
    """
    df = df.copy()

    for feat in ["HR", "Temp", "MAP"]:
        slope_col = f"{feat}_slope6h"
        std_col = f"{feat}_std6h"

        df[slope_col] = df.groupby("Patient_ID")[feat].transform(
            lambda x: x.diff(6)
        )
        df[std_col] = df.groupby("Patient_ID")[feat].transform(
            lambda x: x.rolling(6, min_periods=2).std()
        )

    # NaN oranını raporla (ilk 6 saat etkisi)
    for col in SLOPE_FEATURES_6H:
        nan_ratio = df[col].isna().mean()
        log.info("Slope NaN oranı [%s]: %.1f%%", col, 100 * nan_ratio)

    # fillna(0): "değişim yok" varsayımı
    for col in SLOPE_FEATURES_6H:
        df[col] = df[col].fillna(0.0)

    return df


# ---------------------------------------------------------------------------
# Eşik @ Spec=0.85
# ---------------------------------------------------------------------------

def threshold_at_spec(y_true: np.ndarray, y_prob: np.ndarray, target: float = TARGET_SPEC) -> float:
    """Belirtilen spesifisite hedefini karşılayan minimum eşiği döndürür.

    Args:
        y_true: Gerçek etiketler.
        y_prob: Model olasılıkları.
        target: Hedef spesifisite değeri.

    Returns:
        Eşik değeri (float).
    """
    fpr, _, thresholds = roc_curve(y_true, y_prob)
    spec = 1 - fpr
    candidates = thresholds[spec >= target]
    return float(candidates[-1]) if len(candidates) > 0 else float(thresholds[-1])


# ---------------------------------------------------------------------------
# Metrik hesaplama
# ---------------------------------------------------------------------------

def eval_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Temel sınıflandırma metriklerini hesaplar.

    Args:
        y_true: Gerçek etiketler.
        y_prob: Model olasılıkları.
        threshold: Binarization eşiği.

    Returns:
        Metrik sözlüğü.
    """
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "sens": float(((y_pred == 1) & (y_true == 1)).sum() / max((y_true == 1).sum(), 1)),
        "spec": float(((y_pred == 0) & (y_true == 0)).sum() / max((y_true == 0).sum(), 1)),
        "threshold": float(threshold),
    }


# ---------------------------------------------------------------------------
# Model eğitimi
# ---------------------------------------------------------------------------

def train_xgb_24(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> XGBClassifier:
    """XGBoost modelini 24 feature ile eğitir.

    Args:
        X_train: Eğitim feature matrisi (24 feature).
        y_train: Eğitim etiketleri.
        X_val: Validasyon feature matrisi.
        y_val: Validasyon etiketleri.

    Returns:
        Eğitilmiş XGBClassifier modeli.
    """
    scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=20,
        random_state=42,
        verbosity=0,
        use_label_encoder=False,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    log.info("XGBoost (24f) eğitildi — best_iteration=%d", model.best_iteration)
    return model


# ---------------------------------------------------------------------------
# SHAP bar chart
# ---------------------------------------------------------------------------

def compute_shap_bar(
    model: XGBClassifier,
    X_test: np.ndarray,
    feature_names: list[str],
    fig_path: Path,
    n_sample: int = 1000,
) -> None:
    """XGBoost 24-feature için SHAP bar chart üretir.

    Slope featurelar turuncu renkte, mevcut featurelar mavi renkte gösterilir.

    Args:
        model: Eğitilmiş XGBoost modeli.
        X_test: Test feature matrisi.
        feature_names: Feature isimleri listesi.
        fig_path: Grafik kayıt yolu.
        n_sample: SHAP örnek sayısı.
    """
    idx = np.random.choice(len(X_test), size=min(n_sample, len(X_test)), replace=False)
    X_sample = X_test[idx]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    mean_abs = np.abs(shap_values).mean(axis=0)
    sorted_idx = np.argsort(mean_abs)[::-1]

    # Slope featurelar turuncu, diğerleri mavi
    colors = [
        "tab:orange" if feature_names[i] in SLOPE_FEATURES_6H else "tab:blue"
        for i in sorted_idx
    ]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(
        [feature_names[i] for i in sorted_idx],
        mean_abs[sorted_idx],
        color=colors,
        alpha=0.85,
    )
    ax.set_xlabel("Ortalama |SHAP| Değeri")
    ax.set_title("XGBoost 24-Feature SHAP — Temporal Slope Etkisi\n(turuncu = slope featurelar)")
    ax.invert_yaxis()

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="tab:orange", label="Slope / Std (yeni)"),
        Patch(facecolor="tab:blue", label="Mevcut feature"),
    ]
    ax.legend(handles=legend_elements, loc="lower right")
    plt.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)
    log.info("SHAP grafik kaydedildi: %s", fig_path)


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def run_temporal() -> None:
    """Temporal slope feature analizini baştan sona çalıştırır."""
    import pickle

    df_full = pd.read_csv(CSV_PATH)
    splits = json.loads(SPLITS_PATH.read_text())

    train_ids = set(splits["train_patients"])
    val_ids = set(splits["val_patients"])
    test_ids = set(splits["test_patients"])

    # Slope featureları üret
    log.info("Slope featurelar hesaplanıyor...")
    df_full = build_slope_features(df_full)

    df_train = df_full[df_full["Patient_ID"].isin(train_ids)].copy()
    df_val = df_full[df_full["Patient_ID"].isin(val_ids)].copy()
    df_test = df_full[df_full["Patient_ID"].isin(test_ids)].copy()

    label_col = "HorizonLabel"
    X_train_24 = df_train[FEATURE_ORDER_24].values.astype(np.float32)
    y_train = df_train[label_col].values.astype(int)
    X_val_24 = df_val[FEATURE_ORDER_24].values.astype(np.float32)
    y_val = df_val[label_col].values.astype(int)
    X_test_24 = df_test[FEATURE_ORDER_24].values.astype(np.float32)
    y_test = df_test[label_col].values.astype(int)

    log.info("24-feature veri: train=%d val=%d test=%d", len(y_train), len(y_val), len(y_test))

    # 18-feature baseline
    pkl_18 = MODELS_DIR / "snapshot_xgboost.pkl"
    with open(pkl_18, "rb") as f:
        model_18 = pickle.load(f)

    X_test_18 = df_test[FEATURE_ORDER_18].values.astype(np.float32)
    X_val_18 = df_val[FEATURE_ORDER_18].values.astype(np.float32)

    prob_val_18 = model_18.predict_proba(X_val_18)[:, 1]
    prob_test_18 = model_18.predict_proba(X_test_18)[:, 1]
    thresh_18 = threshold_at_spec(y_val, prob_val_18)
    metrics_18 = eval_metrics(y_test, prob_test_18, thresh_18)
    log.info("18-feature XGB: AUROC=%.4f AUPRC=%.4f F1=%.4f", metrics_18["auroc"], metrics_18["auprc"], metrics_18["f1"])

    # 24-feature eğitim
    log.info("24-feature XGBoost eğitiliyor...")
    model_24 = train_xgb_24(X_train_24, y_train, X_val_24, y_val)

    prob_val_24 = model_24.predict_proba(X_val_24)[:, 1]
    prob_test_24 = model_24.predict_proba(X_test_24)[:, 1]
    thresh_24 = threshold_at_spec(y_val, prob_val_24)
    metrics_24 = eval_metrics(y_test, prob_test_24, thresh_24)
    log.info("24-feature XGB: AUROC=%.4f AUPRC=%.4f F1=%.4f", metrics_24["auroc"], metrics_24["auprc"], metrics_24["f1"])

    results = {
        "xgboost": {
            "18_feature": metrics_18,
            "24_feature": metrics_24,
            "delta_auroc": round(metrics_24["auroc"] - metrics_18["auroc"], 6),
            "delta_auprc": round(metrics_24["auprc"] - metrics_18["auprc"], 6),
            "delta_f1": round(metrics_24["f1"] - metrics_18["f1"], 6),
            "slope_nan_ratios": {
                col: float(df_full[col].eq(0).mean()) for col in SLOPE_FEATURES_6H
            },
            "note": "NaN stratejisi: fillna(0) — ffill sonrasi sabit deger gercekten sifir delta",
        }
    }

    log.info(
        "18f → 24f: AUROC Δ%+.4f | AUPRC Δ%+.4f | F1 Δ%+.4f",
        results["xgboost"]["delta_auroc"],
        results["xgboost"]["delta_auprc"],
        results["xgboost"]["delta_f1"],
    )

    # JSON kaydet
    out_path = OUT_DIR / "temporal_metrics.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    log.info("Sonuçlar kaydedildi: %s", out_path)

    # SHAP grafik
    compute_shap_bar(model_24, X_test_24, FEATURE_ORDER_24, FIG_DIR / "temporal_slope_impact.png")


# ---------------------------------------------------------------------------
# Giriş noktası
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_temporal()
    log.info("Katman 3 tamamlandı.")
