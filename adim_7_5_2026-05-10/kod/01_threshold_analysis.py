"""Katman 1 — Eşik Stratejisi Karşılaştırması.

5 ML modeli için 3 farklı eşik stratejisini (Spec=0.85, F1-max, Youden) karşılaştırır.
Bootstrap güven aralığı (n=1000) ve klinik maliyet tablosu (FN/FP) üretir.

Kullanım:
    python 01_threshold_analysis.py
"""

from __future__ import annotations

import json
import logging
import pickle
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.utils import resample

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
MODELS_DIR = BASE / "backend" / "artifacts" / "models"
CSV_PATH = BASE / "data" / "processed" / "processed_setAB.csv"
SPLITS_PATH = BASE / "adim_3_2026-05-07" / "ciktilar" / "splits.json"
FEATURE_STATS_PATH = BASE / "adim_3_2026-05-07" / "ciktilar" / "feature_stats.json"
OUT_DIR = BASE / "adim_7_5_2026-05-10" / "ciktilar"
FIG_DIR = BASE / "adim_7_5_2026-05-10" / "grafik_diagramlar"

OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_KEYS = [
    "logistic_regression",
    "random_forest",
    "xgboost",
    "gradient_boosting",
    "gaussian_nb",
]

MODEL_DISPLAY = {
    "logistic_regression": "Lojistik Regresyon",
    "random_forest": "Rastgele Orman",
    "xgboost": "XGBoost",
    "gradient_boosting": "Gradyan Artırma",
    "gaussian_nb": "Gaussian NB",
}

TARGET_SPEC = 0.85
BOOTSTRAP_N = 1000


# ---------------------------------------------------------------------------
# Veri yükleme
# ---------------------------------------------------------------------------

def load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Val ve test setlerini yükler, feature matrislerini döndürür.

    Returns:
        X_val, y_val, X_test, y_test, feature_order dörtlüsü.
    """
    df = pd.read_csv(CSV_PATH)
    splits = json.loads(SPLITS_PATH.read_text())
    feature_stats = json.loads(FEATURE_STATS_PATH.read_text())
    feature_order: list[str] = feature_stats["feature_order"]

    val_ids = set(splits["val_patients"])
    test_ids = set(splits["test_patients"])

    df_val = df[df["Patient_ID"].isin(val_ids)].copy()
    df_test = df[df["Patient_ID"].isin(test_ids)].copy()

    X_val = df_val[feature_order].values.astype(np.float32)
    y_val = df_val["HorizonLabel"].values.astype(int)
    X_test = df_test[feature_order].values.astype(np.float32)
    y_test = df_test["HorizonLabel"].values.astype(int)

    log.info(
        "Veri yüklendi — val=%d (pos=%.1f%%) test=%d (pos=%.1f%%)",
        len(y_val), 100 * y_val.mean(),
        len(y_test), 100 * y_test.mean(),
    )
    return X_val, y_val, X_test, y_test, feature_order


# ---------------------------------------------------------------------------
# Eşik belirleme stratejileri
# ---------------------------------------------------------------------------

def threshold_at_spec(y_true: np.ndarray, y_prob: np.ndarray, target_spec: float = TARGET_SPEC) -> float:
    """Belirtilen spesifisite hedefini karşılayan minimum eşiği döndürür.

    Args:
        y_true: Gerçek etiketler.
        y_prob: Model olasılıkları.
        target_spec: Hedef spesifisite değeri (0-1).

    Returns:
        Eşik değeri (float).
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    spec = 1 - fpr
    candidates = thresholds[spec >= target_spec]
    if len(candidates) == 0:
        return float(thresholds[-1])
    return float(candidates[-1])


def threshold_f1_max(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Val setinde F1 skorunu maksimize eden eşiği döndürür.

    Args:
        y_true: Gerçek etiketler.
        y_prob: Model olasılıkları.

    Returns:
        F1-max eşik değeri (float).
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1s = np.where(
        (precisions[:-1] + recalls[:-1]) > 0,
        2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1]),
        0.0,
    )
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx])


def threshold_youden(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Youden Index'ini (Sens + Spec - 1) maksimize eden eşiği döndürür.

    Args:
        y_true: Gerçek etiketler.
        y_prob: Model olasılıkları.

    Returns:
        Youden eşik değeri (float).
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    youden = tpr - fpr
    best_idx = int(np.argmax(youden))
    return float(thresholds[best_idx])


# ---------------------------------------------------------------------------
# Metrik hesaplama
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict:
    """Verilen eşik için tüm metrikleri hesaplar.

    Args:
        y_true: Gerçek etiketler.
        y_prob: Model olasılıkları.
        threshold: Binarization eşiği.

    Returns:
        Metrik sözlüğü (auroc, auprc, f1, sens, spec, fn, fp, threshold).
    """
    y_pred = (y_prob >= threshold).astype(int)
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tp = int(((y_pred == 1) & (y_true == 1)).sum())

    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auroc = float(roc_auc_score(y_true, y_prob))
    auprc = float(average_precision_score(y_true, y_prob))

    return {
        "threshold": float(threshold),
        "auroc": auroc,
        "auprc": auprc,
        "f1": float(f1),
        "sens": float(sens),
        "spec": float(spec),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


# ---------------------------------------------------------------------------
# Bootstrap güven aralığı
# ---------------------------------------------------------------------------

def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    metric: str = "f1",
    n: int = BOOTSTRAP_N,
) -> tuple[float, float]:
    """Bootstrap ile %95 güven aralığı hesaplar.

    Args:
        y_true: Gerçek etiketler.
        y_prob: Model olasılıkları.
        threshold: Sabit eşik değeri.
        metric: Hesaplanacak metrik ('f1', 'sens', 'spec').
        n: Bootstrap iterasyon sayısı.

    Returns:
        (alt_sınır, üst_sınır) tuple'ı.
    """
    scores = []
    idx_all = np.arange(len(y_true))
    for i in range(n):
        idx = resample(idx_all, random_state=i)
        y_pred = (y_prob[idx] >= threshold).astype(int)
        if metric == "f1":
            s = f1_score(y_true[idx], y_pred, zero_division=0)
        elif metric == "sens":
            tp = int(((y_pred == 1) & (y_true[idx] == 1)).sum())
            fn = int(((y_pred == 0) & (y_true[idx] == 1)).sum())
            s = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        elif metric == "spec":
            tn = int(((y_pred == 0) & (y_true[idx] == 0)).sum())
            fp = int(((y_pred == 1) & (y_true[idx] == 0)).sum())
            s = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        else:
            raise ValueError(f"Bilinmeyen metrik: {metric}")
        scores.append(s)
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# Ana analiz
# ---------------------------------------------------------------------------

def run_analysis() -> None:
    """Tüm modeller için eşik analizi çalıştırır ve çıktıları kaydeder."""
    X_val, y_val, X_test, y_test, _ = load_data()

    results: dict[str, dict] = {}

    for model_key in MODEL_KEYS:
        pkl_path = MODELS_DIR / f"snapshot_{model_key}.pkl"
        if not pkl_path.exists():
            log.warning("Model bulunamadı: %s", pkl_path)
            continue

        try:
            with open(pkl_path, "rb") as f:
                model = pickle.load(f)
        except Exception as e:
            log.warning("Model yüklenemedi (%s): %s — atlanıyor.", model_key, e)
            continue

        log.info("Model yüklendi: %s", model_key)

        # Olasılıkları hesapla
        prob_val = model.predict_proba(X_val)[:, 1]
        prob_test = model.predict_proba(X_test)[:, 1]

        # Val üzerinde 3 strateji eşiği belirle
        thresh_spec = threshold_at_spec(y_val, prob_val, TARGET_SPEC)
        thresh_f1 = threshold_f1_max(y_val, prob_val)
        thresh_youden = threshold_youden(y_val, prob_val)

        log.info(
            "  Eşikler — spec_085=%.4f f1_max=%.4f youden=%.4f",
            thresh_spec, thresh_f1, thresh_youden,
        )

        model_result: dict[str, dict] = {}

        for strategy, threshold in [
            ("spec_085", thresh_spec),
            ("f1_max", thresh_f1),
            ("youden", thresh_youden),
        ]:
            # Test seti metrikleri
            metrics = compute_metrics(y_test, prob_test, threshold)

            # Bootstrap CI (F1 için)
            ci_lo, ci_hi = bootstrap_ci(y_test, prob_test, threshold, metric="f1")
            metrics["f1_ci_lo"] = ci_lo
            metrics["f1_ci_hi"] = ci_hi

            model_result[strategy] = metrics
            log.info(
                "  [%s] F1=%.4f (95%% CI: %.4f–%.4f) Sens=%.3f Spec=%.3f FN=%d FP=%d",
                strategy, metrics["f1"], ci_lo, ci_hi,
                metrics["sens"], metrics["spec"], metrics["fn"], metrics["fp"],
            )

        results[model_key] = model_result

    # JSON kaydet
    out_path = OUT_DIR / "threshold_comparison.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    log.info("Sonuçlar kaydedildi: %s", out_path)

    # Grafik üret
    _plot_threshold_tradeoff(results, y_test)
    _plot_clinical_cost(results)


# ---------------------------------------------------------------------------
# Grafik: PR eğrisi + 3 strateji noktaları
# ---------------------------------------------------------------------------

def _plot_threshold_tradeoff(results: dict, y_test: np.ndarray) -> None:
    """Her model için PR eğrisi üzerinde 3 strateji noktasını çizer.

    Args:
        results: Model bazlı eşik analizi sonuçları.
        y_test: Test seti gerçek etiketleri.
    """
    n_models = len(results)
    ncols = 3
    nrows = (n_models + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4 * nrows))
    axes = np.array(axes).flatten()

    strategy_markers = {
        "spec_085": ("o", "tab:blue", "Spec=0.85"),
        "f1_max": ("s", "tab:orange", "F1-max"),
        "youden": ("^", "tab:green", "Youden"),
    }

    # Modellere ait olasılıkları yeniden hesaplamak için model yükleme
    for ax_idx, (model_key, model_results) in enumerate(results.items()):
        ax = axes[ax_idx]
        pkl_path = MODELS_DIR / f"snapshot_{model_key}.pkl"
        try:
            with open(pkl_path, "rb") as f:
                model = pickle.load(f)
        except Exception as e:
            log.warning("Grafik için model yüklenemedi (%s): %s — atlanıyor.", model_key, e)
            ax.set_visible(False)
            continue

        # Test veri yükleme (yalnızca olasılık için)
        df = pd.read_csv(CSV_PATH)
        splits = json.loads(SPLITS_PATH.read_text())
        feature_stats = json.loads(FEATURE_STATS_PATH.read_text())
        feature_order = feature_stats["feature_order"]
        test_ids = set(splits["test_patients"])
        df_test = df[df["Patient_ID"].isin(test_ids)].copy()
        X_test_local = df_test[feature_order].values.astype(np.float32)
        y_test_local = df_test["HorizonLabel"].values.astype(int)

        prob_test = model.predict_proba(X_test_local)[:, 1]
        prec, rec, _ = precision_recall_curve(y_test_local, prob_test)

        ax.plot(rec, prec, color="gray", lw=1.2, alpha=0.7, label="PR Eğrisi")
        ax.axhline(y=y_test_local.mean(), color="black", ls="--", lw=0.8, alpha=0.5, label="Pozitif oran")

        for strategy, (marker, color, label) in strategy_markers.items():
            if strategy not in model_results:
                continue
            m = model_results[strategy]
            # Precision = TP / (TP + FP), Recall = Sensitivity
            tp, fp, fn = m["tp"], m["fp"], m["fn"]
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = m["sens"]
            ax.scatter(
                recall, precision,
                marker=marker, color=color, s=80, zorder=5,
                label=f"{label}: F1={m['f1']:.3f}",
            )

        ax.set_xlabel("Recall (Sensitivity)")
        ax.set_ylabel("Precision")
        ax.set_title(MODEL_DISPLAY.get(model_key, model_key))
        ax.legend(fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    for ax in axes[len(results):]:
        ax.set_visible(False)

    fig.suptitle("Eşik Stratejileri — PR Eğrisi Üzerinde Karşılaştırma", fontsize=13)
    plt.tight_layout()
    fig_path = FIG_DIR / "threshold_tradeoff.png"
    fig.savefig(fig_path)
    plt.close(fig)
    log.info("Grafik kaydedildi: %s", fig_path)


# ---------------------------------------------------------------------------
# Grafik: Klinik maliyet tablosu
# ---------------------------------------------------------------------------

def _plot_clinical_cost(results: dict) -> None:
    """FN ve FP sayılarını strateji bazında görselleştirir.

    Args:
        results: Model bazlı eşik analizi sonuçları.
    """
    strategies = ["spec_085", "f1_max", "youden"]
    strategy_labels = ["Spec=0.85", "F1-max", "Youden"]
    models = list(results.keys())

    fn_matrix = np.array([[results[m][s]["fn"] for s in strategies] for m in models])
    fp_matrix = np.array([[results[m][s]["fp"] for s in strategies] for m in models])

    x = np.arange(len(models))
    width = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for i, (s_label, color) in enumerate(zip(strategy_labels, ["tab:blue", "tab:orange", "tab:green"])):
        ax1.bar(x + i * width, fn_matrix[:, i], width, label=s_label, color=color, alpha=0.85)
        ax2.bar(x + i * width, fp_matrix[:, i], width, label=s_label, color=color, alpha=0.85)

    for ax, title, ylabel in [
        (ax1, "Kaçırılan Sepsis Vakası (FN) — Yüksek Klinik Maliyet", "FN Sayısı"),
        (ax2, "Yanlış Alarm (FP) — Düşük Klinik Maliyet", "FP Sayısı"),
    ]:
        ax.set_xticks(x + width)
        ax.set_xticklabels([MODEL_DISPLAY.get(m, m) for m in models], rotation=15, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()

    fig.suptitle("Klinik Maliyet Analizi: FN (Ölüm Riski) vs FP (Gereksiz Antibiyotik)", fontsize=12)
    plt.tight_layout()
    fig_path = FIG_DIR / "threshold_clinical_cost.png"
    fig.savefig(fig_path)
    plt.close(fig)
    log.info("Grafik kaydedildi: %s", fig_path)


# ---------------------------------------------------------------------------
# Giriş noktası
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_analysis()
    log.info("Katman 1 tamamlandı.")
