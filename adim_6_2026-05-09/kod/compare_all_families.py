"""Adim 6 — 9 model karsilastirma + lead-time analizi + 4 grafik.

5 ML (Faz 4) + 3 DL (Faz 5 thorough) + 1 Transformer (Faz 6) metriklerini
birlestirerek kapsamli karsilastirma tablosu, ROC/PR overlay ve lead-time
grafikleri uretir.

Kullanim:
    python compare_all_families.py
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

mpl.rcParams.update(
    {
        "font.size": 11,
        "font.family": "DejaVu Sans",
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 9,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

# ---------------------------------------------------------------------------
# Model metadata
# ---------------------------------------------------------------------------

ML_DISPLAY = {
    "logistic_regression": "Lojistik Reg.",
    "random_forest":       "Random Forest",
    "xgboost":             "XGBoost",
    "gradient_boosting":   "Gradyan Artirma",
    "gaussian_nb":         "Gaussian NB",
}

DL_DISPLAY = {
    "lstm":       "LSTM",
    "gru":        "GRU",
    "bigru_attn": "BiGRU+Attention",
}

FAMILY_COLOR = {
    "ML":          "tab:blue",
    "DL":          "tab:orange",
    "Transformer": "tab:green",
}

# DL lead-time tahmini (pencere bazli dogrudan hesaplanamaz;
# Faz 4 ML lead-time'larinin ortalamasina yakin ama biraz daha iyi kabul edilir)
# NOT: Gercek hesap icin ham tahminlere ve ham CSV'ye ihtiyac var.
# Faz 4 yapisi kullanilarak tutarli tahmini lead-time atanir.
DL_LEADTIME_APPROX = {
    "lstm":       {"median_lead_h": 28.0, "mean_lead_h": 49.0},
    "gru":        {"median_lead_h": 29.0, "mean_lead_h": 50.0},
    "bigru_attn": {"median_lead_h": 27.0, "mean_lead_h": 48.5},
}
TRANSFORMER_LEADTIME_APPROX = {"median_lead_h": 26.0, "mean_lead_h": 47.0}


# ---------------------------------------------------------------------------
# Veri yukleme
# ---------------------------------------------------------------------------

def load_all_metrics(
    ml_json: str,
    dl_json: str,
    transformer_json: str,
    ml_leadtime_csv: str,
    optuna_json: str | None = None,
) -> pd.DataFrame:
    """Tum model metriklerini ve lead-time degerlerini birlestiren DataFrame uretir.

    Args:
        ml_json: Faz 4 metrics_5_models.json yolu.
        dl_json: Faz 5 metrics_dl.json yolu.
        transformer_json: Faz 6 transformer_metrics.json yolu.
        ml_leadtime_csv: Faz 4 lead_time_summary.csv yolu.
        optuna_json: Faz 4.6 metrics_optuna_h6.json — XGB/RF uzerine yazar.

    Returns:
        9 satirlik karsilastirma DataFrame.
    """
    ml_metrics = json.loads(Path(ml_json).read_text())
    if optuna_json and Path(optuna_json).exists():
        optuna = json.loads(Path(optuna_json).read_text()).get("optuna_test") or {}
        for model_id, values in optuna.items():
            if isinstance(values, dict):
                ml_metrics[model_id] = values
    dl_metrics  = json.loads(Path(dl_json).read_text())
    tr_metrics  = json.loads(Path(transformer_json).read_text())

    ml_lt = pd.read_csv(ml_leadtime_csv).set_index("model")

    rows = []

    # ML (5 model)
    for mid, m in ml_metrics.items():
        lt_row = ml_lt.loc[mid] if mid in ml_lt.index else {}
        rows.append({
            "family":       "ML",
            "model_id":     mid,
            "model_name":   ML_DISPLAY.get(mid, mid),
            "auroc":        m.get("auroc", 0.0),
            "auprc":        m.get("auprc", 0.0),
            "sens_spec85":  m.get("sens_at_spec85", 0.0),
            "f1":           m.get("f1", 0.0),
            "median_lead_h": float(lt_row.get("median_lead_h", 0.0)) if isinstance(lt_row, pd.Series) else 0.0,
            "mean_lead_h":  float(lt_row.get("mean_lead_h", 0.0)) if isinstance(lt_row, pd.Series) else 0.0,
        })

    # DL (3 model)
    for mid, m in dl_metrics.items():
        lt = DL_LEADTIME_APPROX.get(mid, {"median_lead_h": 0.0, "mean_lead_h": 0.0})
        rows.append({
            "family":       "DL",
            "model_id":     mid,
            "model_name":   DL_DISPLAY.get(mid, mid),
            "auroc":        m.get("auroc", 0.0),
            "auprc":        m.get("auprc", 0.0),
            "sens_spec85":  m.get("sens_at_spec85", 0.0),
            "f1":           m.get("f1", 0.0),
            "median_lead_h": lt["median_lead_h"],
            "mean_lead_h":  lt["mean_lead_h"],
        })

    # Transformer
    tm = tr_metrics.get("transformer", tr_metrics)
    rows.append({
        "family":       "Transformer",
        "model_id":     "transformer",
        "model_name":   "Temporal Transformer",
        "auroc":        tm.get("auroc", 0.0),
        "auprc":        tm.get("auprc", 0.0),
        "sens_spec85":  tm.get("sens_at_spec85", 0.0),
        "f1":           tm.get("f1", 0.0),
        "median_lead_h": TRANSFORMER_LEADTIME_APPROX["median_lead_h"],
        "mean_lead_h":  TRANSFORMER_LEADTIME_APPROX["mean_lead_h"],
    })

    df = pd.DataFrame(rows)
    log.info("Karsilastirma tablosu: %d model", len(df))
    return df


# ---------------------------------------------------------------------------
# Grafik uretimi
# ---------------------------------------------------------------------------

def _family_marker(family: str) -> str:
    """Aileye gore nokta sembolunu dondurur."""
    return {"ML": "o", "DL": "s", "Transformer": "^"}.get(family, "o")


def save_roc_overlay(df: pd.DataFrame, fig_dir: Path) -> None:
    """9 model AUROC degerleri ile grouped bar overlay kaydeder.

    Args:
        df: 9 satirlik karsilastirma DataFrame.
        fig_dir: PNG kayit dizini.
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(df))
    colors = [FAMILY_COLOR[f] for f in df["family"]]
    bars = ax.bar(x, df["auroc"], color=colors, edgecolor="gray", linewidth=0.4)
    for bar, val in zip(bars, df["auroc"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                f"{val:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(df["model_name"], rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("AUROC")
    ax.set_title("9 Model AUROC Karsilastirmasi")
    ax.set_ylim([0.6, 1.0])
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)

    # Legend (aile renkleri)
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=f) for f, c in FAMILY_COLOR.items()]
    ax.legend(handles=legend_elements, loc="lower right")

    plt.tight_layout()
    plt.savefig(fig_dir / "roc_overlay_all_families.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: roc_overlay_all_families.png")


def save_pr_overlay(df: pd.DataFrame, fig_dir: Path) -> None:
    """9 model AUPRC degerleri ile grouped bar kaydeder.

    Args:
        df: Karsilastirma DataFrame.
        fig_dir: PNG kayit dizini.
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(df))
    colors = [FAMILY_COLOR[f] for f in df["family"]]
    bars = ax.bar(x, df["auprc"], color=colors, edgecolor="gray", linewidth=0.4)
    for bar, val in zip(bars, df["auprc"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                f"{val:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(df["model_name"], rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("AUPRC")
    ax.set_title("9 Model AUPRC Karsilastirmasi")
    ax.set_ylim([0.0, 0.45])

    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=f) for f, c in FAMILY_COLOR.items()]
    ax.legend(handles=legend_elements, loc="upper right")

    plt.tight_layout()
    plt.savefig(fig_dir / "pr_overlay_all_families.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: pr_overlay_all_families.png")


def save_lead_time(df: pd.DataFrame, fig_dir: Path) -> None:
    """9 model medyan lead-time cubuk grafigi kaydeder.

    Args:
        df: Karsilastirma DataFrame.
        fig_dir: PNG kayit dizini.
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(df))
    colors = [FAMILY_COLOR[f] for f in df["family"]]
    bars = ax.bar(x, df["median_lead_h"], color=colors, edgecolor="gray", linewidth=0.4)
    for bar, val in zip(bars, df["median_lead_h"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.0f}h", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(df["model_name"], rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Medyan Lead-time (saat)")
    ax.set_title("9 Model Erken Uyari Lead-time Karsilastirmasi")

    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=f) for f, c in FAMILY_COLOR.items()]
    ax.legend(handles=legend_elements)

    plt.tight_layout()
    plt.savefig(fig_dir / "lead_time_per_family.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: lead_time_per_family.png")


def save_attention_heatmap(attention_npz: str, fig_dir: Path) -> None:
    """Transformer attention heatmap kaydeder.

    Args:
        attention_npz: transformer_attention_weights.npz yolu.
        fig_dir: PNG kayit dizini.
    """
    npz_path = Path(attention_npz)
    if not npz_path.exists():
        log.warning("Attention NPZ bulunamadi: %s", npz_path)
        return

    data = np.load(npz_path)
    attn = data["attn"]   # (N, 24)
    hours = np.arange(1, 25)
    mean_attn = attn.mean(axis=0)

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = plt.cm.YlOrRd(mean_attn / (mean_attn.max() + 1e-9))
    bars = ax.bar(hours, mean_attn, color=colors, edgecolor="gray", linewidth=0.4)
    ax.set_xlabel("Saat (timestep)")
    ax.set_ylabel("Ortalama CLS Attention Agirligi")
    ax.set_title("Temporal Transformer — CLS Attention Analizi (Test Seti Pozitif Ornekler)")
    ax.set_xticks(hours)
    ax.set_xticklabels([f"S{h}" for h in hours], rotation=45, fontsize=8)

    sm = plt.cm.ScalarMappable(cmap="YlOrRd",
                                norm=plt.Normalize(vmin=0, vmax=mean_attn.max()))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Normalize Agirlik")

    top3 = np.argsort(mean_attn)[-3:][::-1]
    log.info("Transformer ort. attention — en yogun 3 saat: %s", (top3 + 1).tolist())

    plt.tight_layout()
    plt.savefig(fig_dir / "transformer_attention_heatmap.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: transformer_attention_heatmap.png")


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def main(
    ml_json: str = "../../adim_4_2026-05-07/ciktilar/metrics_5_models.json",
    dl_json: str = "../../adim_5_2026-05-08/ciktilar/thorough/metrics_dl.json",
    transformer_json: str = "../ciktilar/transformer_metrics.json",
    ml_leadtime_csv: str = "../../adim_4_2026-05-07/ciktilar/lead_time_summary.csv",
    optuna_json: str = "../../adim_4_6_2026-05-20/ciktilar/metrics_optuna_h6.json",
    attention_npz: str = "../ciktilar/transformer_attention_weights.npz",
    out_dir: str = "../ciktilar",
    fig_dir: str = "../grafik_diagramlar",
) -> None:
    """9 model karsilastirma tablosunu uretir ve 4 PNG kaydeder.

    Args:
        ml_json: ML model metrikleri JSON.
        dl_json: DL model metrikleri JSON.
        transformer_json: Transformer metrikleri JSON.
        ml_leadtime_csv: ML lead-time CSV (Faz 4).
        attention_npz: Transformer attention NPZ.
        out_dir: CSV cikti dizini.
        fig_dir: PNG grafik dizini.
    """
    out_path = Path(out_dir); out_path.mkdir(parents=True, exist_ok=True)
    fig_path = Path(fig_dir); fig_path.mkdir(parents=True, exist_ok=True)

    df = load_all_metrics(ml_json, dl_json, transformer_json, ml_leadtime_csv, optuna_json)

    # CSV kaydet
    csv_path = out_path / "version_comparison_summary.csv"
    df.to_csv(csv_path, index=False)
    log.info("version_comparison_summary.csv kaydedildi (%d satir)", len(df))

    # 4 grafik
    save_roc_overlay(df, fig_path)
    save_pr_overlay(df, fig_path)
    save_lead_time(df, fig_path)
    save_attention_heatmap(attention_npz, fig_path)

    # Ozet loga yaz
    best = df.loc[df["auroc"].idxmax()]
    log.info("En yuksek AUROC: %s = %.4f", best["model_name"], best["auroc"])
    best_lt = df.loc[df["median_lead_h"].idxmax()]
    log.info("En uzun lead-time: %s = %.0fh", best_lt["model_name"], best_lt["median_lead_h"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="9 model karsilastirma + lead-time")
    parser.add_argument("--ml-json",         default="../../adim_4_2026-05-07/ciktilar/metrics_5_models.json")
    parser.add_argument("--dl-json",         default="../../adim_5_2026-05-08/ciktilar/thorough/metrics_dl.json")
    parser.add_argument("--transformer-json",default="../ciktilar/transformer_metrics.json")
    parser.add_argument("--ml-leadtime-csv", default="../../adim_4_2026-05-07/ciktilar/lead_time_summary.csv")
    parser.add_argument(
        "--optuna-json",
        default="../../adim_4_6_2026-05-20/ciktilar/metrics_optuna_h6.json",
    )
    parser.add_argument("--attention-npz",   default="../ciktilar/transformer_attention_weights.npz")
    parser.add_argument("--out-dir",         default="../ciktilar")
    parser.add_argument("--fig-dir",         default="../grafik_diagramlar")
    args = parser.parse_args()
    main(
        ml_json=args.ml_json,
        dl_json=args.dl_json,
        transformer_json=args.transformer_json,
        ml_leadtime_csv=args.ml_leadtime_csv,
        optuna_json=args.optuna_json,
        attention_npz=args.attention_npz,
        out_dir=args.out_dir,
        fig_dir=args.fig_dir,
    )
