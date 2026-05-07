"""h=0 (anlik tespit) vs h=6 (6-saat tahmin) horizon karsilastirma grafigi uretir.

Kullanim:
    python compare_horizons.py \\
        --h6-json ../../adim_4_2026-05-07/ciktilar/metrics_5_models.json \\
        --h0-json ../ciktilar/metrics_5_models_h0.json \\
        --fig-dir ../grafik_diagramlar
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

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

MODEL_DISPLAY = {
    "logistic_regression": "LR",
    "random_forest": "RF",
    "xgboost": "XGBoost",
    "gradient_boosting": "GB",
    "gaussian_nb": "NB",
}

# Sepsis-early-detection referans degerleri (log dosyasindan alinmistir)
REFERENCE = {
    "name": "sepsis-early-detection\n(XGB Tuned)",
    "auroc": 0.9583,
    "auprc": 0.6508,
}


def load_metrics(path: str) -> dict:
    """JSON metrik dosyasini yukler.

    Args:
        path: metrics_*.json dosya yolu.

    Returns:
        Model metrikleri sozlugu.
    """
    return json.loads(Path(path).read_text())


def plot_horizon_comparison(
    h0_metrics: dict,
    h6_metrics: dict,
    fig_dir: Path,
) -> None:
    """h=0 vs h=6 AUROC ve AUPRC grouped bar chart uretir.

    Referans olarak sepsis-early-detection XGBoost degerleri yatay cizgi
    olarak eklenir. Grafik ust panel (AUROC) ve alt panel (AUPRC) icerir.

    Args:
        h0_metrics: h=0 model metrikleri.
        h6_metrics: h=6 model metrikleri.
        fig_dir: PNG kayit dizini.
    """
    model_ids = list(MODEL_DISPLAY.keys())
    labels = [MODEL_DISPLAY[m] for m in model_ids]

    h0_auroc = [h0_metrics[m]["auroc"] for m in model_ids]
    h6_auroc = [h6_metrics[m]["auroc"] for m in model_ids]
    h0_auprc = [h0_metrics[m]["auprc"] for m in model_ids]
    h6_auprc = [h6_metrics[m]["auprc"] for m in model_ids]

    x = np.arange(len(model_ids))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 9))

    # --- AUROC paneli ---
    bars_h0 = ax1.bar(x - width / 2, h0_auroc, width, label="h=0 (Anlik Tespit)", color="#1f77b4")
    bars_h6 = ax1.bar(x + width / 2, h6_auroc, width, label="h=6 (6-Saat Tahmin)", color="#ff7f0e")

    for bar in bars_h0:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", fontsize=8)
    for bar in bars_h6:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", fontsize=8)

    ax1.axhline(
        REFERENCE["auroc"],
        linestyle="--",
        color="green",
        alpha=0.7,
        label=f"{REFERENCE['name']} AUROC={REFERENCE['auroc']:.3f}",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("AUROC")
    ax1.set_title("Horizon Karsilastirmasi: h=0 (Mevcut Tespit) vs h=6 (Erken Tahmin)")
    ax1.set_ylim([0.6, 1.05])
    ax1.legend(loc="lower right", fontsize=9)

    # --- AUPRC paneli ---
    bars_h0p = ax2.bar(x - width / 2, h0_auprc, width, label="h=0 (Anlik Tespit)", color="#1f77b4")
    bars_h6p = ax2.bar(x + width / 2, h6_auprc, width, label="h=6 (6-Saat Tahmin)", color="#ff7f0e")

    for bar in bars_h0p:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", fontsize=8)
    for bar in bars_h6p:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", fontsize=8)

    ax2.axhline(
        REFERENCE["auprc"],
        linestyle="--",
        color="green",
        alpha=0.7,
        label=f"{REFERENCE['name']} AUPRC={REFERENCE['auprc']:.3f}",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("AUPRC")
    ax2.set_xlabel("Model")
    ax2.set_ylim([0, 0.85])
    ax2.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    plt.savefig(fig_dir / "horizon_comparison.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: horizon_comparison.png")


def print_comparison_table(h0_metrics: dict, h6_metrics: dict) -> None:
    """h=0 vs h=6 AUROC karsilastirma tablosunu terminale yazdirir.

    Args:
        h0_metrics: h=0 model metrikleri.
        h6_metrics: h=6 model metrikleri.
    """
    print("\n" + "=" * 65)
    print(f"{'Model':<25} {'AUROC h=0':>10} {'AUROC h=6':>10} {'Fark':>8}")
    print("-" * 65)
    for model_id, display in MODEL_DISPLAY.items():
        a0 = h0_metrics[model_id]["auroc"]
        a6 = h6_metrics[model_id]["auroc"]
        diff = a0 - a6
        print(f"{display:<25} {a0:>10.4f} {a6:>10.4f} {diff:>+8.4f}")
    print("=" * 65)
    print(f"\nReferans (sepsis-early-detection XGB Tuned + SMOTEENN + Optuna):")
    print(f"  AUROC={REFERENCE['auroc']:.4f}  AUPRC={REFERENCE['auprc']:.4f}\n")


def plot_three_way_comparison(
    h0_metrics: dict,
    h6_metrics: dict,
    enhanced_metrics: dict,
    fig_dir: Path,
) -> None:
    """h=6, h=0 (temel) ve h=0 (SMOTE+Optuna) AUROC/AUPRC 3'lu karsilastirma uretir.

    Args:
        h0_metrics: Temel h=0 model metrikleri.
        h6_metrics: h=6 model metrikleri.
        enhanced_metrics: SMOTE+Optuna enhanced h=0 metrikleri (LR, RF, XGB).
        fig_dir: PNG kayit dizini.
    """
    model_ids_full = list(MODEL_DISPLAY.keys())
    # Enhanced sadece LR, RF, XGB icin mevcut
    model_ids_enh = ["logistic_regression", "random_forest", "xgboost"]
    labels_enh = [MODEL_DISPLAY[m] for m in model_ids_enh]

    x = np.arange(len(model_ids_enh))
    width = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # --- AUROC ---
    h6_auroc_enh = [h6_metrics[m]["auroc"] for m in model_ids_enh]
    h0_auroc_enh = [h0_metrics[m]["auroc"] for m in model_ids_enh]
    en_auroc = [enhanced_metrics.get(m, {}).get("auroc", 0) for m in model_ids_enh]

    b1 = ax1.bar(x - width, h6_auroc_enh, width, label="h=6 (6-Saat Tahmin)", color="#1f77b4")
    b2 = ax1.bar(x, h0_auroc_enh, width, label="h=0 (Anlik Tespit)", color="#ff7f0e")
    b3 = ax1.bar(x + width, en_auroc, width, label="h=0 + SMOTE + Optuna", color="#2ca02c")
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", fontsize=7)

    ax1.axhline(REFERENCE["auroc"], linestyle="--", color="red", alpha=0.7,
                label=f"sepsis-early-detection XGB AUROC={REFERENCE['auroc']:.3f}")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_enh, rotation=10)
    ax1.set_ylabel("AUROC")
    ax1.set_title("AUROC: h=6 vs h=0 vs h=0+Enhanced")
    ax1.set_ylim([0.6, 1.08])
    ax1.legend(loc="lower right", fontsize=8)

    # --- AUPRC ---
    h6_auprc_enh = [h6_metrics[m]["auprc"] for m in model_ids_enh]
    h0_auprc_enh = [h0_metrics[m]["auprc"] for m in model_ids_enh]
    en_auprc = [enhanced_metrics.get(m, {}).get("auprc", 0) for m in model_ids_enh]

    b4 = ax2.bar(x - width, h6_auprc_enh, width, label="h=6", color="#1f77b4")
    b5 = ax2.bar(x, h0_auprc_enh, width, label="h=0 (Temel)", color="#ff7f0e")
    b6 = ax2.bar(x + width, en_auprc, width, label="h=0 + SMOTE + Optuna", color="#2ca02c")
    for bars in [b4, b5, b6]:
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.003, f"{h:.3f}", ha="center", fontsize=7)

    ax2.axhline(REFERENCE["auprc"], linestyle="--", color="red", alpha=0.7,
                label=f"sepsis-early-detection XGB AUPRC={REFERENCE['auprc']:.3f}")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_enh, rotation=10)
    ax2.set_ylabel("AUPRC")
    ax2.set_title("AUPRC: h=6 vs h=0 vs h=0+Enhanced")
    ax2.set_ylim([0, 0.85])
    ax2.legend(loc="upper right", fontsize=8)

    plt.suptitle("Metodoloji Karsilastirmasi — Horizon ve Teknik Etkisi", fontsize=13)
    plt.tight_layout()
    plt.savefig(fig_dir / "horizon_comparison.png")
    plt.close(fig)
    log.info("Grafik guncellendi: horizon_comparison.png (3-yonlu)")


def main(h6_json: str, h0_json: str, fig_dir: str, enhanced_json: str = "") -> None:
    """h=0 ve h=6 metrik dosyalarini yukler ve karsilastirma grafigi uretir.

    Args:
        h6_json: h=6 metrics_5_models.json yolu.
        h0_json: h=0 metrics_5_models_h0.json yolu.
        fig_dir: PNG kayit dizini.
        enhanced_json: SMOTE+Optuna metrikleri (opsiyonel).
    """
    h6_metrics = load_metrics(h6_json)
    h0_metrics = load_metrics(h0_json)
    enhanced_metrics = load_metrics(enhanced_json) if enhanced_json and Path(enhanced_json).exists() else {}

    fig_path = Path(fig_dir)
    fig_path.mkdir(parents=True, exist_ok=True)

    if enhanced_metrics:
        plot_three_way_comparison(h0_metrics, h6_metrics, enhanced_metrics, fig_path)
    else:
        plot_horizon_comparison(h0_metrics, h6_metrics, fig_path)

    print_comparison_table(h0_metrics, h6_metrics)
    log.info("compare_horizons.py tamamlandi.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Horizon + teknik karsilastirma grafigi")
    parser.add_argument(
        "--h6-json",
        default="../../adim_4_2026-05-07/ciktilar/metrics_5_models.json",
    )
    parser.add_argument("--h0-json", default="../ciktilar/metrics_5_models_h0.json")
    parser.add_argument("--enhanced-json", default="../ciktilar/metrics_enhanced_h0.json")
    parser.add_argument("--fig-dir", default="../grafik_diagramlar")
    args = parser.parse_args()
    main(h6_json=args.h6_json, h0_json=args.h0_json,
         fig_dir=args.fig_dir, enhanced_json=args.enhanced_json)
