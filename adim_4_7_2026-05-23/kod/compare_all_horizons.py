"""h=0, h=6, h=24 AUROC/AUPRC karsilastirma grafigi ve tablosu uretir."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1]
FIG = OUT / "grafik_diagramlar"
CIKTI = OUT / "ciktilar"

MODEL_DISPLAY = {
    "logistic_regression": "LR",
    "random_forest": "RF",
    "xgboost": "XGB",
    "gradient_boosting": "GB",
    "gaussian_nb": "NB",
}


def load_metrics() -> dict[int, dict]:
    """Mevcut faz ciktilarindan h=0/6/24 metriklerini yukler."""
    sources = {
        0: CIKTI / "metrics_h0.json",
        6: ROOT / "adim_4_6_2026-05-20/ciktilar/metrics_optuna_h6.json",
        24: CIKTI / "metrics_h24.json",
    }
    h6_fallback = ROOT / "adim_4_2026-05-07/ciktilar/metrics_5_models.json"
    out: dict[int, dict] = {}
    for h, path in sources.items():
        if not path.exists() and h == 6:
            path = h6_fallback
        if not path.exists():
            log.warning("Eksik: %s", path)
            continue
        raw = json.loads(path.read_text())
        if h == 6 and "optuna_test" in raw:
            out[h] = dict(raw["optuna_test"])
            fallback = h6_fallback if h6_fallback.exists() else None
            if fallback:
                base = json.loads(fallback.read_text())
                for model_id, vals in base.items():
                    out[h].setdefault(model_id, vals)
        elif "metrics" in raw:
            out[h] = raw["metrics"]
        else:
            out[h] = raw
    return out


def save_comparison_table(all_metrics: dict[int, dict]) -> None:
    """Markdown tablo kaydeder."""
    lines = [
        "# Horizon Karsilastirmasi (Test Seti)",
        "",
        "| Model | h=0 AUROC | h=6 AUROC | h=24 AUROC | h=0 AUPRC | h=6 AUPRC | h=24 AUPRC |",
        "|-------|-----------|-----------|------------|-----------|-----------|------------|",
    ]
    models = list(MODEL_DISPLAY.keys())
    for m in models:
        row = [MODEL_DISPLAY[m]]
        for h in (0, 6, 24):
            row.append(f"{all_metrics.get(h, {}).get(m, {}).get('auroc', float('nan')):.3f}")
        for h in (0, 6, 24):
            row.append(f"{all_metrics.get(h, {}).get(m, {}).get('auprc', float('nan')):.3f}")
        lines.append("| " + " | ".join(row) + " |")
    (CIKTI / "horizon_comparison.md").write_text("\n".join(lines))
    log.info("Tablo: horizon_comparison.md")


def save_bar_chart(all_metrics: dict[int, dict]) -> None:
    """XGB icin 3 horizon AUROC bar chart."""
    FIG.mkdir(parents=True, exist_ok=True)
    model = "xgboost"
    horizons = [0, 6, 24]
    aurocs = [all_metrics.get(h, {}).get(model, {}).get("auroc", 0) for h in horizons]
    auprcs = [all_metrics.get(h, {}).get(model, {}).get("auprc", 0) for h in horizons]

    x = np.arange(len(horizons))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - w / 2, aurocs, w, label="AUROC", color="#2563eb")
    b2 = ax.bar(x + w / 2, auprcs, w, label="AUPRC", color="#dc2626")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{bar.get_height():.3f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(["h=0 (anlik)", "h=6 (6s)", "h=24 (24s)"])
    ax.set_ylabel("Skor")
    ax.set_title("XGBoost — Tahmin Ufku Karsilastirmasi (Test)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG / "horizon_compare_xgb.png", dpi=150)
    plt.close()
    log.info("Grafik: horizon_compare_xgb.png")


def save_multi_model_chart(all_metrics: dict[int, dict]) -> None:
    """5 model x 3 horizon AUROC heatmap benzeri grouped bar."""
    FIG.mkdir(parents=True, exist_ok=True)
    models = list(MODEL_DISPLAY.keys())
    horizons = [0, 6, 24]
    x = np.arange(len(models))
    w = 0.25
    fig, ax = plt.subplots(figsize=(12, 5))
    colors = ["#1d4ed8", "#059669", "#d97706"]
    for i, h in enumerate(horizons):
        vals = [all_metrics.get(h, {}).get(m, {}).get("auroc", 0) for m in models]
        ax.bar(x + (i - 1) * w, vals, w, label=f"h={h}", color=colors[i])
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_DISPLAY[m] for m in models])
    ax.set_ylabel("AUROC")
    ax.set_title("5 Model — Tahmin Ufku AUROC Karsilastirmasi")
    ax.set_ylim(0.5, 1.0)
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG / "horizon_compare_all_models.png", dpi=150)
    plt.close()


def main() -> None:
    """Karsilastirma ciktilarini uretir."""
    all_m = load_metrics()
    if len(all_m) < 2:
        log.error("Yetersiz metrik dosyasi — once train_horizon_models calistirin")
        return
    save_comparison_table(all_m)
    save_bar_chart(all_m)
    save_multi_model_chart(all_m)
    (CIKTI / "horizon_metrics_bundle.json").write_text(json.dumps({str(k): v for k, v in all_m.items()}, indent=2))


if __name__ == "__main__":
    main()
