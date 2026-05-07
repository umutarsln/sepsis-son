"""5 ML modeli icin lead-time analizi.

Lead-time: sepsis baslangicinden kac saat once ilk alarm verildi.
Kullanim:
    python evaluate_lead_time.py \
        --csv ../../data/processed/processed_setAB.csv \
        --splits ../../adim_3_2026-05-07/ciktilar/splits.json \
        --feature-stats ../../adim_3_2026-05-07/ciktilar/feature_stats.json \
        --models-dir ../../backend/artifacts/models \
        --out-dir ../ciktilar \
        --fig-dir ../grafik_diagramlar
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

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
    "logistic_regression": "Lojistik Regresyon",
    "random_forest": "Rastgele Orman",
    "xgboost": "XGBoost",
    "gradient_boosting": "Gradyan Artirma",
    "gaussian_nb": "Gaussian NB",
}

TARGET_SPEC = 0.85


# ---------------------------------------------------------------------------
# Yardimci fonksiyonlar (kopya-uyarla: lead_time_analysis.py referans)
# ---------------------------------------------------------------------------

def threshold_at_specificity(y_true: np.ndarray, y_prob: np.ndarray, target_spec: float = 0.85) -> float:
    """Hedef specificity icin esik degerini bulur.

    Args:
        y_true: Gercek etiketler.
        y_prob: Tahmin olasiliklari.
        target_spec: Hedef spesifite.

    Returns:
        Esik degeri.
    """
    fpr, _, thresholds = roc_curve(y_true, y_prob)
    spec = 1 - fpr
    valid = thresholds[spec >= target_spec]
    return float(valid[-1]) if len(valid) > 0 else 0.5


def compute_lead_times(
    df_test: pd.DataFrame,
    y_prob: np.ndarray,
    threshold: float,
    patient_id_col: str = "Patient_ID",
    iculos_col: str = "ICULOS",
    label_col: str = "HorizonLabel",
    sepsislabel_col: str = "SepsisLabel",
) -> dict:
    """Her sepsis hastasi icin lead-time hesaplar.

    Lead-time = sepsis_onset_saat - ilk_alarm_saati.
    Sadece gercekten alarm veren sepsis hastalari icin hesaplanir.

    Args:
        df_test: Test seti DataFrame (Patient_ID, ICULOS, SepsisLabel sutunlari gerekli).
        y_prob: Test seti tahmin olasiliklari.
        threshold: Alarm esigi.
        patient_id_col: Hasta ID sutun adi.
        iculos_col: ICU girisinden gecen saat sutunu.
        label_col: Horizon etiket sutunu.
        sepsislabel_col: Gercek sepsis etiketi sutunu.

    Returns:
        {median_lead_h, mean_lead_h, n_caught, n_sepsis_total, lead_times listesi}
    """
    df = df_test.copy().reset_index(drop=True)
    df["_prob"] = y_prob
    df["_pred"] = (y_prob >= threshold).astype(int)

    lead_times: list[float] = []
    sepsis_pids = df[df[sepsislabel_col] == 1][patient_id_col].unique()

    for pid in sepsis_pids:
        pat = df[df[patient_id_col] == pid].sort_values(iculos_col)
        onset_rows = pat[pat[sepsislabel_col] == 1]
        if onset_rows.empty:
            continue
        onset_hour = float(onset_rows[iculos_col].iloc[0])
        alarm_rows = pat[pat["_pred"] == 1]
        if alarm_rows.empty:
            continue
        first_alarm = float(alarm_rows[iculos_col].iloc[0])
        lt = onset_hour - first_alarm
        if lt >= 0:
            lead_times.append(lt)

    n_caught = len(lead_times)
    return {
        "median_lead_h": float(np.median(lead_times)) if lead_times else 0.0,
        "mean_lead_h": float(np.mean(lead_times)) if lead_times else 0.0,
        "n_caught": n_caught,
        "n_sepsis_total": int(len(sepsis_pids)),
        "lead_times": lead_times,
    }


# ---------------------------------------------------------------------------
# Grafik
# ---------------------------------------------------------------------------

def save_lead_time_bar(summary: dict[str, dict], fig_dir: Path) -> None:
    """5 model medyan lead-time bar chart kaydeder."""
    model_ids = list(summary.keys())
    labels = [MODEL_DISPLAY[m] for m in model_ids]
    medians = [summary[m]["median_lead_h"] for m in model_ids]
    n_caught = [summary[m]["n_caught"] for m in model_ids]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, medians, color=plt.cm.tab10.colors[: len(labels)])
    for bar, nc, med in zip(bars, n_caught, medians):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.05,
            f"{med:.1f}h\n(n={nc})",
            ha="center", fontsize=9,
        )
    ax.set_xlabel("Model")
    ax.set_ylabel("Medyan Uyari Süresi (saat)")
    ax.set_title(f"Sepsis Oncesi Erken Uyari Suresi (Threshold @ Ozg={TARGET_SPEC})")
    plt.xticks(rotation=15, ha="right")
    plt.savefig(fig_dir / "lead_time_5_models.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: lead_time_5_models.png")


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def main(
    csv: str,
    splits: str,
    feature_stats: str,
    models_dir: str,
    out_dir: str,
    fig_dir: str,
) -> dict:
    """5 model icin lead-time hesaplar ve kaydeder.

    Args:
        csv: processed_setAB.csv yolu.
        splits: splits.json yolu.
        feature_stats: feature_stats.json yolu.
        models_dir: pkl modellerin bulundugu dizin.
        out_dir: CSV cikti dizini.
        fig_dir: PNG grafik dizini.

    Returns:
        Lead-time ozet sozlugu.
    """
    out_path = Path(out_dir)
    fig_path = Path(fig_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fig_path.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv)
    splits_data = json.loads(Path(splits).read_text())
    feature_order: list[str] = json.loads(Path(feature_stats).read_text())["feature_order"]

    test_ids = set(splits_data.get("test_patients", splits_data.get("test", [])))
    val_ids = set(splits_data.get("val_patients", splits_data.get("val", [])))
    df_test = df[df["Patient_ID"].isin(test_ids)].copy().reset_index(drop=True)
    df_val = df[df["Patient_ID"].isin(val_ids)].copy().reset_index(drop=True)

    for col in feature_order:
        if col not in df_test.columns:
            df_test[col] = 0.0
        if col not in df_val.columns:
            df_val[col] = 0.0

    X_test = df_test[feature_order].values.astype(np.float32)
    X_val = df_val[feature_order].values.astype(np.float32)
    y_val = df_val["HorizonLabel"].values.astype(int)

    model_names = [
        "logistic_regression", "random_forest", "xgboost",
        "gradient_boosting", "gaussian_nb",
    ]

    summary: dict[str, dict] = {}
    rows: list[dict] = []

    for name in model_names:
        pkl_path = Path(models_dir) / f"snapshot_{name}.pkl"
        if not pkl_path.exists():
            log.warning("pkl bulunamadi, atlandi: %s", pkl_path)
            continue
        with open(pkl_path, "rb") as f:
            model = pickle.load(f)

        prob_val = model.predict_proba(X_val)[:, 1]
        thr = threshold_at_specificity(y_val, prob_val, TARGET_SPEC)

        prob_test = model.predict_proba(X_test)[:, 1]
        lt = compute_lead_times(df_test, prob_test, thr)

        summary[name] = lt
        rows.append({
            "model": name,
            "median_lead_h": lt["median_lead_h"],
            "mean_lead_h": lt["mean_lead_h"],
            "n_caught": lt["n_caught"],
            "n_sepsis_total": lt["n_sepsis_total"],
            "threshold": thr,
        })
        log.info(
            "%-25s median=%.2fh mean=%.2fh caught=%d/%d",
            name, lt["median_lead_h"], lt["mean_lead_h"], lt["n_caught"], lt["n_sepsis_total"],
        )

    pd.DataFrame(rows).to_csv(out_path / "lead_time_summary.csv", index=False)
    log.info("lead_time_summary.csv kaydedildi")

    if summary:
        save_lead_time_bar(summary, fig_path)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lead-time analizi")
    parser.add_argument("--csv", default="../../data/processed/processed_setAB.csv")
    parser.add_argument("--splits", default="../../adim_3_2026-05-07/ciktilar/splits.json")
    parser.add_argument("--feature-stats", default="../../adim_3_2026-05-07/ciktilar/feature_stats.json")
    parser.add_argument("--models-dir", default="../../backend/artifacts/models")
    parser.add_argument("--out-dir", default="../ciktilar")
    parser.add_argument("--fig-dir", default="../grafik_diagramlar")
    args = parser.parse_args()
    main(
        csv=args.csv,
        splits=args.splits,
        feature_stats=args.feature_stats,
        models_dir=args.models_dir,
        out_dir=args.out_dir,
        fig_dir=args.fig_dir,
    )
