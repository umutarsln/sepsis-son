"""Faz 2 — EDA (PhysioNet 2019 setA + setB).

Provenance:
    load_psv_set   : sepsis-final/src/data/loaders.py::load_kaggle_sepsis_psv_files uyarlamasi
                     (rich/tqdm cikarildi, imza sadeleştirildi, set_label eklendi)
    categorize_features, analyze_missing, analyze_lengths, analyze_label
                   : sepsis-final/src/data/eda.py fonksiyonlari uyarlamasi
                     (rich.Table/console.print → logging, onset hesabi eklendi)
    make_figures   : sifirdan yazildi (6 PNG, standardize-figure rcParams, Turkce)
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# macOS libomp uyum
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

# ---------------------------------------------------------------------------
# Standart grafik rcParams (standardize-figure skill)
# ---------------------------------------------------------------------------
mpl.rcParams.update(
    {
        "font.size": 11,
        "font.family": "DejaVu Sans",
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.figsize": (8, 5),
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Sabitler — PhysioNet 2019 feature kategorileri
# ---------------------------------------------------------------------------
_VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
_LABS = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2",
    "AST", "BUN", "Alkalinephos", "Calcium", "Chloride",
    "Creatinine", "Bilirubin_direct", "Glucose", "Lactate",
    "Magnesium", "Phosphate", "Potassium", "Bilirubin_total",
    "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets",
]
_DEMOGRAPHICS = ["Age", "Gender"]
_CLINICAL = ["Unit1", "Unit2", "HospAdmTime", "ICULOS", "Hour"]
_META = ["Patient_ID", "SepsisLabel", "set_label"]


# ---------------------------------------------------------------------------
# 1. Veri yukleme
# ---------------------------------------------------------------------------

def load_psv_set(psv_dir: Path, set_label: str, n_patients: Optional[int] = None) -> pd.DataFrame:
    """PSV dosyalarini yukler; Patient_ID ve set_label sutunlarini ekler.

    Args:
        psv_dir: .psv dosyalarinin bulundugu klasor yolu.
        set_label: Kaynak set etiketi ('A' veya 'B').
        n_patients: Yuklenecek hasta sayisi. None ise tum hastalar yuklenir.

    Returns:
        Birlestirilmis DataFrame; sutunlar: Patient_ID, Hour, SepsisLabel, set_label, diger.

    Raises:
        FileNotFoundError: Klasor veya .psv dosyasi bulunamazsa.
        ValueError: Hicbir hasta yuklenemezse.
    """
    psv_dir = Path(psv_dir)
    if not psv_dir.exists():
        raise FileNotFoundError(f"Klasor bulunamadi: {psv_dir}")

    patient_files = sorted(psv_dir.glob("*.psv"))
    if not patient_files:
        raise FileNotFoundError(f".psv dosyasi bulunamadi: {psv_dir}")

    if n_patients is not None:
        patient_files = patient_files[:n_patients]

    logger.info("set%s: %d dosya yukleniyor (%s)", set_label, len(patient_files), psv_dir)

    frames: list[pd.DataFrame] = []
    errors = 0
    for fp in patient_files:
        try:
            df = pd.read_csv(fp, sep="|")
            df["Patient_ID"] = fp.stem
            df["Hour"] = df["ICULOS"] if "ICULOS" in df.columns else range(1, len(df) + 1)
            df["set_label"] = set_label
            frames.append(df)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Yuklenemedi %s: %s", fp.name, exc)
            errors += 1

    if not frames:
        raise ValueError("Hicbir hasta verisi yuklenemedi!")

    all_data = pd.concat(frames, ignore_index=True)

    # Sutun sirasi: meta once
    priority = ["Patient_ID", "Hour", "SepsisLabel", "set_label"]
    cols = priority + [c for c in all_data.columns if c not in priority]
    all_data = all_data[[c for c in cols if c in all_data.columns]]

    logger.info(
        "set%s yuklendi: %d hasta, %d satir, %d hata",
        set_label, all_data["Patient_ID"].nunique(), len(all_data), errors,
    )
    return all_data


# ---------------------------------------------------------------------------
# 2. Feature kategorizasyonu
# ---------------------------------------------------------------------------

def categorize_features(df: pd.DataFrame) -> dict[str, list[str]]:
    """Sutunlari vital / lab / demografi / klinik / meta kategorilerine ayirir.

    Args:
        df: Yuklu hasta DataFrame'i.

    Returns:
        Kategori adi → sutun listesi sozlugu; yalniz df'te var olan sutunlar dahil edilir.
    """
    cols = set(df.columns)
    return {
        "vitals": [c for c in _VITALS if c in cols],
        "labs": [c for c in _LABS if c in cols],
        "demographics": [c for c in _DEMOGRAPHICS if c in cols],
        "clinical": [c for c in _CLINICAL if c in cols],
        "meta": [c for c in _META if c in cols],
    }


# ---------------------------------------------------------------------------
# 3. Eksik veri analizi
# ---------------------------------------------------------------------------

def analyze_missing(
    df: pd.DataFrame, categories: dict[str, list[str]]
) -> pd.DataFrame:
    """Feature bazinda eksik veri oranlarini hesaplar (toplam + sepsis gruplari).

    Args:
        df: Hasta DataFrame'i (SepsisLabel sutunu olmali).
        categories: categorize_features() ciktisi.

    Returns:
        DataFrame: feature, category, missing_pct, missing_pct_pos, missing_pct_neg sutunlari.
    """
    pos = df[df["SepsisLabel"] == 1] if "SepsisLabel" in df.columns else df
    neg = df[df["SepsisLabel"] == 0] if "SepsisLabel" in df.columns else df

    records: list[dict] = []
    for cat, feats in categories.items():
        if cat == "meta":
            continue
        for feat in feats:
            n = len(df)
            records.append(
                {
                    "feature": feat,
                    "category": cat,
                    "missing_pct": df[feat].isna().mean() * 100,
                    "missing_pct_pos": pos[feat].isna().mean() * 100 if len(pos) else float("nan"),
                    "missing_pct_neg": neg[feat].isna().mean() * 100 if len(neg) else float("nan"),
                    "n_total": n,
                }
            )

    result = pd.DataFrame(records).sort_values("missing_pct", ascending=False).reset_index(drop=True)
    high_missing = (result["missing_pct"] > 80).sum()
    logger.info("Missing analizi tamamlandi: %d feature, %d tanesi >%%80 eksik", len(result), high_missing)
    return result


# ---------------------------------------------------------------------------
# 4. Zaman serisi uzunluk analizi
# ---------------------------------------------------------------------------

def analyze_lengths(df: pd.DataFrame) -> dict:
    """Hasta basina zaman serisi uzunlugunu (saat) analiz eder.

    Args:
        df: Patient_ID ve Hour sutunlari olan DataFrame.

    Returns:
        Uzunluk istatistiklerini iceren sozluk (median, iqr, p5, p95 vb.).
    """
    ts = (
        df.groupby("Patient_ID")
        .agg(hour_count=("Hour", "count"), has_sepsis=("SepsisLabel", "max"))
        .reset_index()
    )

    lengths = ts["hour_count"]
    result = {
        "median": float(lengths.median()),
        "mean": float(lengths.mean()),
        "std": float(lengths.std()),
        "min": float(lengths.min()),
        "max": float(lengths.max()),
        "p5": float(lengths.quantile(0.05)),
        "p25": float(lengths.quantile(0.25)),
        "p75": float(lengths.quantile(0.75)),
        "p95": float(lengths.quantile(0.95)),
        "iqr": float(lengths.quantile(0.75) - lengths.quantile(0.25)),
    }

    logger.info(
        "TS uzunluk: median=%.1f saat, IQR=[%.1f, %.1f], p5=%.1f, p95=%.1f",
        result["median"], result["p25"], result["p75"], result["p5"], result["p95"],
    )
    return result


# ---------------------------------------------------------------------------
# 5. Sepsis etiket analizi
# ---------------------------------------------------------------------------

def analyze_label(df: pd.DataFrame) -> dict:
    """Sepsis etiket dengesini ve onset saatini analiz eder.

    Args:
        df: Patient_ID, SepsisLabel ve Hour sutunlari olan DataFrame.

    Returns:
        Etiket istatistiklerini iceren sozluk.
    """
    if "SepsisLabel" not in df.columns:
        logger.warning("SepsisLabel sutunu bulunamadi; etiket analizi atlanıyor.")
        return {}

    total_records = len(df)
    total_patients = df["Patient_ID"].nunique()

    patient_label = df.groupby("Patient_ID")["SepsisLabel"].max()
    sepsis_patients = int((patient_label == 1).sum())
    non_sepsis_patients = int((patient_label == 0).sum())

    sepsis_records = int((df["SepsisLabel"] == 1).sum())

    # Onset saati: sepsis baslangic saatinin tahmini (ICULOS bazli ilk sepsis satiri)
    onset_hours: list[float] = []
    if "Hour" in df.columns:
        sepsis_df = df[df["SepsisLabel"] == 1]
        if not sepsis_df.empty:
            first_onset = sepsis_df.groupby("Patient_ID")["Hour"].min()
            onset_hours = first_onset.dropna().tolist()

    onset_median = float(np.median(onset_hours)) if onset_hours else float("nan")

    result = {
        "toplam_hasta": total_patients,
        "sepsis_pozitif_hasta": sepsis_patients,
        "sepsis_negatif_hasta": non_sepsis_patients,
        "sepsis_hasta_orani_pct": round(sepsis_patients / total_patients * 100, 2),
        "sepsis_kayit_sayisi": sepsis_records,
        "sepsis_kayit_orani_pct": round(sepsis_records / total_records * 100, 2),
        "onset_median_saat": onset_median,
        "onset_n": len(onset_hours),
    }

    logger.info(
        "Etiket: %d/%d hasta sepsis (%%%.2f); onset medyani %.1f saat",
        sepsis_patients, total_patients, result["sepsis_hasta_orani_pct"], onset_median,
    )
    return result


# ---------------------------------------------------------------------------
# 6. Grafik uretimi — 6 PNG
# ---------------------------------------------------------------------------

def make_figures(
    df: pd.DataFrame,
    categories: dict[str, list[str]],
    missing_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """6 standart PNG uretir ve output_dir altina kaydeder.

    Uretilen dosyalar:
        missing_heatmap.png, missing_bar.png, length_dist.png,
        label_balance.png, vital_boxplots.png, lab_boxplots.png

    Args:
        df: Tam hasta DataFrame'i.
        categories: categorize_features() ciktisi.
        missing_df: analyze_missing() ciktisi.
        output_dir: PNG'lerin kaydedilecegi klasor.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sns.set_palette("colorblind")

    # --- 1. missing_heatmap.png ---
    analysis_feats = [c for cat, feats in categories.items() if cat != "meta" for c in feats]
    # Ornek al (max 2000 satir) isisi haritasi icin
    sample = df[analysis_feats].sample(min(2000, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(14, 8))
    sns.heatmap(
        sample.isna().T,
        ax=ax,
        cbar_kws={"label": "Eksik (1=Evet)"},
        cmap="RdYlGn_r",
        xticklabels=False,
        yticklabels=True,
    )
    ax.set_xlabel("Hasta Ornekleri")
    ax.set_ylabel("Ozellik")
    ax.set_title("Eksik Veri Isisi Haritasi — PhysioNet 2019")
    plt.tight_layout()
    plt.savefig(output_dir / "missing_heatmap.png")
    plt.close(fig)
    logger.info("missing_heatmap.png kaydedildi")

    # --- 2. missing_bar.png ---
    top_missing = missing_df[missing_df["missing_pct"] > 0].head(30)
    fig, ax = plt.subplots(figsize=(9, 8))
    colors = ["tab:red" if v > 80 else "tab:orange" if v > 40 else "tab:blue"
              for v in top_missing["missing_pct"]]
    ax.barh(top_missing["feature"], top_missing["missing_pct"], color=colors)
    ax.axvline(80, color="red", linestyle="--", linewidth=1, label=">%80 esik")
    ax.set_xlabel("Eksik Veri Orani (%)")
    ax.set_ylabel("Ozellik")
    ax.set_title("Feature Bazinda Eksik Veri Orani (Sirali)")
    ax.legend()
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(output_dir / "missing_bar.png")
    plt.close(fig)
    logger.info("missing_bar.png kaydedildi")

    # --- 3. length_dist.png ---
    ts_lengths = df.groupby("Patient_ID")["Hour"].count()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(ts_lengths, bins=60, color="steelblue", edgecolor="white", alpha=0.85)
    ax.axvline(ts_lengths.median(), color="red", linestyle="--", label=f"Medyan={ts_lengths.median():.0f}h")
    ax.axvline(ts_lengths.quantile(0.05), color="orange", linestyle=":", label=f"P5={ts_lengths.quantile(0.05):.0f}h")
    ax.axvline(ts_lengths.quantile(0.95), color="orange", linestyle=":", label=f"P95={ts_lengths.quantile(0.95):.0f}h")
    ax.set_xlabel("ICU Saat Sayisi (hasta basina)")
    ax.set_ylabel("Hasta Sayisi")
    ax.set_title("Zaman Serisi Uzunluk Dagilimi — PhysioNet 2019")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "length_dist.png")
    plt.close(fig)
    logger.info("length_dist.png kaydedildi")

    # --- 4. label_balance.png ---
    patient_sepsis = df.groupby("Patient_ID")["SepsisLabel"].max()
    counts = patient_sepsis.value_counts().sort_index()
    labels = ["Sepsis Yok", "Sepsis Var"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].bar(labels, [counts.get(0, 0), counts.get(1, 0)], color=["steelblue", "tomato"])
    for i, (lbl, val) in enumerate(zip(labels, [counts.get(0, 0), counts.get(1, 0)])):
        axes[0].text(i, val + 50, f"{val:,}", ha="center", fontsize=10)
    axes[0].set_ylabel("Hasta Sayisi")
    axes[0].set_title("Sepsis Etiket Dengesi (Hasta Bazinda)")

    if "Hour" in df.columns:
        sepsis_df = df[df["SepsisLabel"] == 1]
        onset = sepsis_df.groupby("Patient_ID")["Hour"].min().dropna()
        axes[1].hist(onset, bins=40, color="tomato", edgecolor="white", alpha=0.85)
        axes[1].axvline(onset.median(), color="darkred", linestyle="--",
                        label=f"Medyan={onset.median():.0f}h")
        axes[1].set_xlabel("Sepsis Baslangic Saati (ICULOS)")
        axes[1].set_ylabel("Hasta Sayisi")
        axes[1].set_title("Sepsis Onset Saati Dagilimi")
        axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_dir / "label_balance.png")
    plt.close(fig)
    logger.info("label_balance.png kaydedildi")

    # --- 5. vital_boxplots.png ---
    vitals = categories.get("vitals", [])
    if vitals and "SepsisLabel" in df.columns:
        melt_df = df[vitals + ["SepsisLabel"]].melt(
            id_vars="SepsisLabel", var_name="Ozellik", value_name="Deger"
        )
        melt_df["Sepsis"] = melt_df["SepsisLabel"].map({0: "Hayir", 1: "Evet"})
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.boxplot(data=melt_df, x="Ozellik", y="Deger", hue="Sepsis",
                    ax=ax, showfliers=False)
        ax.set_xlabel("Vital Ozellik")
        ax.set_ylabel("Deger")
        ax.set_title("Vital Bulgular — Sepsis Durumuna Gore Dagilim")
        ax.legend(title="Sepsis")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(output_dir / "vital_boxplots.png")
        plt.close(fig)
        logger.info("vital_boxplots.png kaydedildi")

    # --- 6. lab_boxplots.png ---
    labs = categories.get("labs", [])
    # En az veri olan lab'lari sec (ilk 14)
    if labs and "SepsisLabel" in df.columns:
        # Eksiklik azina gore sirala
        lab_missing = {lab: df[lab].isna().mean() for lab in labs}
        selected_labs = sorted(lab_missing, key=lambda x: lab_missing[x])[:14]
        melt_lab = df[selected_labs + ["SepsisLabel"]].melt(
            id_vars="SepsisLabel", var_name="Ozellik", value_name="Deger"
        )
        melt_lab["Sepsis"] = melt_lab["SepsisLabel"].map({0: "Hayir", 1: "Evet"})
        fig, ax = plt.subplots(figsize=(14, 6))
        sns.boxplot(data=melt_lab, x="Ozellik", y="Deger", hue="Sepsis",
                    ax=ax, showfliers=False)
        ax.set_xlabel("Lab Ozelligi")
        ax.set_ylabel("Deger")
        ax.set_title("Lab Degerleri — Sepsis Durumuna Gore Dagilim")
        ax.legend(title="Sepsis")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        plt.savefig(output_dir / "lab_boxplots.png")
        plt.close(fig)
        logger.info("lab_boxplots.png kaydedildi")


# ---------------------------------------------------------------------------
# 7. Ana pipeline
# ---------------------------------------------------------------------------

def main(
    set_a_dir: str,
    set_b_dir: str,
    output_dir: str,
    summary_path: str,
    n_patients: Optional[int] = None,
) -> dict:
    """PhysioNet 2019 EDA pipeline: yukle, analiz et, gorsellestir, ozetle.

    Args:
        set_a_dir: training_setA PSV klasoru.
        set_b_dir: training_setB PSV klasoru.
        output_dir: Grafik PNG cikti klasoru.
        summary_path: eda_summary.json dosyasi hedef yolu.
        n_patients: Her setten max yuklenecek hasta sayisi (None = tum).

    Returns:
        EDA ozet sozlugu (summary_path'e de yazilir).
    """
    logger.info("=== Faz 2 EDA Baslıyor ===")

    # --- Yukle ---
    df_a = load_psv_set(Path(set_a_dir), set_label="A", n_patients=n_patients)
    df_b = load_psv_set(Path(set_b_dir), set_label="B", n_patients=n_patients)
    df = pd.concat([df_a, df_b], ignore_index=True)
    logger.info("Birlesik veri: %d hasta, %d satir", df["Patient_ID"].nunique(), len(df))

    # --- Analiz ---
    categories = categorize_features(df)
    missing_df = analyze_missing(df, categories)
    lengths = analyze_lengths(df)
    label_stats = analyze_label(df)

    # --- Grafik ---
    make_figures(df, categories, missing_df, Path(output_dir))

    # --- Outlier onerileri (IQR) ---
    outlier_clips: dict[str, list[float]] = {}
    for feat in categories.get("vitals", []) + categories.get("labs", []):
        col = df[feat].dropna()
        if len(col) < 10:
            continue
        q1, q3 = col.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outlier_clips[feat] = [round(lo, 4), round(hi, 4)]

    # --- Ozet JSON ---
    summary: dict = {
        "kohort": {
            "toplam_hasta": df["Patient_ID"].nunique(),
            "set_A": int(df_a["Patient_ID"].nunique()),
            "set_B": int(df_b["Patient_ID"].nunique()),
            "toplam_satir": int(len(df)),
        },
        "etiket": label_stats,
        "uzunluk": lengths,
        "missing": {
            cat: missing_df[missing_df["category"] == cat][
                ["feature", "missing_pct", "missing_pct_pos", "missing_pct_neg"]
            ].round(2).to_dict(orient="records")
            for cat in ("vitals", "labs", "demographics", "clinical")
        },
        "outlier_clip_onerileri": outlier_clips,
    }

    summary_path_obj = Path(summary_path)
    summary_path_obj.parent.mkdir(parents=True, exist_ok=True)
    summary_path_obj.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    logger.info("eda_summary.json yazildi: %s", summary_path_obj)

    logger.info("=== Faz 2 EDA Tamamlandi ===")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Faz 2 — PhysioNet 2019 EDA")
    parser.add_argument("--set-a", required=True, help="training_setA klasoru")
    parser.add_argument("--set-b", required=True, help="training_setB klasoru")
    parser.add_argument("--output-dir", required=True, help="Grafik PNG cikti klasoru")
    parser.add_argument("--summary", required=True, help="eda_summary.json hedef yolu")
    parser.add_argument("--n-patients", type=int, default=None,
                        help="Her setten max hasta sayisi (test/hiz icin)")
    args = parser.parse_args()

    result = main(
        set_a_dir=args.set_a,
        set_b_dir=args.set_b,
        output_dir=args.output_dir,
        summary_path=args.summary,
        n_patients=args.n_patients,
    )
    print(json.dumps(result["kohort"], indent=2, ensure_ascii=False))
