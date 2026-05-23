"""Faz 3 — Preprocessing Pipeline (PhysioNet 2019 setA + setB).

Provenance:
    load_and_merge  : adim_2/kod/run_eda.py::load_psv_set uyarlamasi
    preprocess      : experiments/common.py::apply_notebook_preprocessing uyarlamasi
                      (import bagimlilik kaldirildi, scaler parametresi eklendi)
    create_horizon_labels : experiments/common.py aynen al
    patient_based_split   : experiments/common.py uyarlamasi (dict doner)
    build_windows         : experiments/common.py::build_windows_padded uyarlamasi
    Sabitler (FEATURE_ORDER, LOG_COLS, SCALE_COLS):
                      scripts/build_inference_scaler.py aynen alinmis

Ciktilar:
    sepsis-son/data/processed/processed_setAB.csv  (buyuk, gitignored)
    sepsis-son/data/processed/windows_train.npz    (buyuk, gitignored)
    adim_3_*/ciktilar/feature_stats.json
    adim_3_*/ciktilar/splits.json
    adim_3_*/grafik_diagramlar/*.png               (4 PNG)
"""

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Optional

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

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
# Sabitler — scripts/build_inference_scaler.py'den alinmis
# ---------------------------------------------------------------------------

FEATURE_ORDER = [
    "HR", "O2Sat", "Temp", "MAP", "Resp", "BUN", "Chloride", "Creatinine",
    "Glucose", "Hct", "Hgb", "WBC", "Platelets",
    "Age", "HospAdmTime", "ICULOS",
    "Gender_0", "Gender_1",
]

LOG_COLS = ["MAP", "BUN", "Creatinine", "Glucose", "WBC", "Platelets"]

SCALE_COLS = [
    "HR", "O2Sat", "Temp", "MAP", "Resp", "BUN", "Chloride", "Creatinine",
    "Glucose", "Hct", "Hgb", "WBC", "Platelets",
]

# experiments/common.py::_COLUMNS_TO_DROP + _HIGH_MISSING_COLUMNS
_DROP_COLS = {
    "Unnamed: 0", "SBP", "DBP", "EtCO2", "BaseExcess", "HCO3", "pH", "PaCO2",
    "Alkalinephos", "Calcium", "Magnesium", "Phosphate", "Potassium",
    "PTT", "Fibrinogen", "Unit1", "Unit2",
    "TroponinI", "Bilirubin_direct", "AST", "Bilirubin_total",
    "Lactate", "SaO2", "FiO2",
}

META_COLS = {"Patient_ID", "Hour", "SepsisLabel", "HorizonLabel", "set_label", "ICULOS"}


# ---------------------------------------------------------------------------
# 1. PSV yukleme + birlestirme
# ---------------------------------------------------------------------------

def load_and_merge(
    set_a_dir: Path,
    set_b_dir: Path,
    n_patients: Optional[int] = None,
) -> pd.DataFrame:
    """SetA ve setB PSV dosyalarini yukler ve birlestir.

    Args:
        set_a_dir: training_setA klasor yolu.
        set_b_dir: training_setB klasor yolu.
        n_patients: Her setten max yuklenecek hasta (test icin).

    Returns:
        Birlestirilmis ham DataFrame (Patient_ID, Hour, set_label sutunlari dahil).
    """
    def _load_set(psv_dir: Path, label: str) -> pd.DataFrame:
        """Tek bir set klasorunden PSV dosyalarini yukler."""
        psv_dir = Path(psv_dir)
        files = sorted(psv_dir.glob("*.psv"))
        if not files:
            raise FileNotFoundError(f"PSV bulunamadi: {psv_dir}")
        if n_patients:
            files = files[:n_patients]
        frames = []
        errors = 0
        for fp in files:
            try:
                df = pd.read_csv(fp, sep="|")
                df["Patient_ID"] = fp.stem
                df["Hour"] = df["ICULOS"] if "ICULOS" in df.columns else range(1, len(df) + 1)
                df["set_label"] = label
                frames.append(df)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Yuklenemedi %s: %s", fp.name, exc)
                errors += 1
        result = pd.concat(frames, ignore_index=True)
        logger.info("set%s: %d hasta, %d satir, %d hata", label, result["Patient_ID"].nunique(), len(result), errors)
        return result

    df_a = _load_set(set_a_dir, "A")
    df_b = _load_set(set_b_dir, "B")
    df = pd.concat([df_a, df_b], ignore_index=True)
    logger.info("Birlesik ham veri: %d hasta, %d satir", df["Patient_ID"].nunique(), len(df))
    return df


# ---------------------------------------------------------------------------
# 2. Preprocessing
# ---------------------------------------------------------------------------

def preprocess(
    df: pd.DataFrame,
    scaler: Optional[StandardScaler] = None,
    fit_scaler: bool = True,
) -> tuple[pd.DataFrame, StandardScaler]:
    """Ham DataFrame'e 6 adimli preprocessing uygular.

    Adimlar: sutun eleme → ffill+bfill → log1p → StandardScaler → Gender one-hot → dropna

    Args:
        df: Ham hasta DataFrame'i (Patient_ID, SepsisLabel sutunlari olmali).
        scaler: Verilen scaler ile transform (val/test icin). None ise yeni fit.
        fit_scaler: True ise scaler fit edilir (yalniz train icin True olmali).

    Returns:
        (islenmi DataFrame, kullanilan/fitlenmis StandardScaler)
    """
    df = df.copy()

    # Metadata yedekle
    meta_present = {c: df[c].copy() for c in META_COLS if c in df.columns}

    # Unit sutunu turet (Unit1 + Unit2 birlesimi)
    if "Unit1" in df.columns and "Unit2" in df.columns:
        df["Unit"] = df["Unit1"].fillna(0) + df["Unit2"].fillna(0)

    # Gereksiz sutunlari dusur
    df = df.drop(columns=[c for c in _DROP_COLS if c in df.columns], errors="ignore")

    # Hasta bazli forward-fill + back-fill (pandas 2.x uyumlu)
    if "Patient_ID" in df.columns:
        df = df.sort_values(["Patient_ID", "Hour"]).copy()
        non_id_cols = [c for c in df.columns if c != "Patient_ID"]
        df[non_id_cols] = (
            df.groupby("Patient_ID")[non_id_cols]
            .transform(lambda x: x.ffill().bfill())
        )
        df = df.reset_index(drop=True)

    # log1p donusumu
    for col in LOG_COLS:
        if col in df.columns:
            vals = df[col].fillna(0).clip(lower=0)
            df[col] = np.log1p(vals).replace([np.inf, -np.inf], 0).fillna(0)

    # StandardScaler
    existing_scale = [c for c in SCALE_COLS if c in df.columns]
    if existing_scale:
        for col in existing_scale:
            df[col] = df[col].replace([np.inf, -np.inf], 0).fillna(0)
        if fit_scaler or scaler is None:
            scaler = StandardScaler()
            df[existing_scale] = scaler.fit_transform(df[existing_scale])
        else:
            df[existing_scale] = scaler.transform(df[existing_scale])
        df[existing_scale] = df[existing_scale].replace([np.inf, -np.inf], 0).fillna(0)

    # Gender one-hot
    if "Gender" in df.columns:
        dummies = pd.get_dummies(df["Gender"].fillna(0), prefix="Gender")
        for col in ["Gender_0", "Gender_1"]:
            if col not in dummies.columns:
                dummies[col] = 0
        df = pd.concat([df.drop(columns=["Gender"]), dummies[["Gender_0", "Gender_1"]]], axis=1)

    # NaN satirlari dusur
    df = df.dropna()

    # Metadata geri ekle
    for col, vals in meta_present.items():
        if col not in df.columns:
            df[col] = vals.loc[df.index].values

    return df, scaler


# ---------------------------------------------------------------------------
# 3. Horizon etiket olusturma — experiments/common.py aynen al
# ---------------------------------------------------------------------------

def create_horizon_labels(df: pd.DataFrame, horizon: int = 6) -> pd.DataFrame:
    """Horizon saat ilerideki SepsisLabel'i HorizonLabel olarak ekler.

    horizon=0 ise hasta-duzey etiket: o hastanin herhangi bir saatinde sepsis
    varsa tum satirlari 1 olarak isaretlenir (patient-level classification).

    Args:
        df: Patient_ID, Hour, SepsisLabel sutunlari olan DataFrame.
        horizon: Tahmin ufku (saat). 0 = hasta-duzey etiket. Default=6.

    Returns:
        HorizonLabel sutunu eklenmis DataFrame.
    """
    df = df.sort_values(["Patient_ID", "Hour"]).reset_index(drop=True)
    if horizon == 0:
        # Hasta-duzey etiket: hastanin ICU stay boyunca sepsis gelisecek mi?
        patient_max = df.groupby("Patient_ID")["SepsisLabel"].transform("max")
        df["HorizonLabel"] = patient_max.astype(int)
    else:
        grouped = df.groupby("Patient_ID")["SepsisLabel"]
        shifted = grouped.shift(-horizon)
        last_label = grouped.transform("last")
        df["HorizonLabel"] = shifted.fillna(last_label).astype(int)
    return df


# ---------------------------------------------------------------------------
# 4. Hasta bazli stratified split — experiments/common.py uyarlamasi
# ---------------------------------------------------------------------------

def patient_based_split(
    df: pd.DataFrame,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict:
    """Hasta bazli stratified split uretir (train/val/test).

    Ayni hastanin verileri tek bir split'te kalir; data leakage onlenir.
    Stratification: hasta sepsis pozitifligine gore (Patient_ID bazinda max SepsisLabel).

    Args:
        df: Patient_ID ve SepsisLabel sutunlari olan DataFrame.
        val_ratio: Validation orani.
        test_ratio: Test orani.
        seed: Tekrar uretilebilirlik icin.

    Returns:
        dict: train_patients, val_patients, test_patients listeleri + sayilar.
    """
    rng = np.random.default_rng(seed)
    patient_labels = df.groupby("Patient_ID")["SepsisLabel"].max()

    pos = patient_labels[patient_labels == 1].index.to_numpy()
    neg = patient_labels[patient_labels == 0].index.to_numpy()
    rng.shuffle(pos)
    rng.shuffle(neg)

    def _split(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Diziyi test/val/train olarak boler."""
        n = len(arr)
        n_test = int(round(n * test_ratio))
        n_val = int(round(n * val_ratio))
        return arr[n_test + n_val:], arr[n_test:n_test + n_val], arr[:n_test]

    pos_train, pos_val, pos_test = _split(pos)
    neg_train, neg_val, neg_test = _split(neg)

    train_patients = sorted(set(pos_train.tolist()) | set(neg_train.tolist()))
    val_patients = sorted(set(pos_val.tolist()) | set(neg_val.tolist()))
    test_patients = sorted(set(pos_test.tolist()) | set(neg_test.tolist()))

    # Sepsis orani her split icin
    def _sepsis_rate(pids: list) -> float:
        """Verilen hasta listesindeki sepsis oranini hesaplar."""
        sub = patient_labels.loc[pids]
        return float(sub.mean())

    result = {
        "seed": seed,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "train_patients": train_patients,
        "val_patients": val_patients,
        "test_patients": test_patients,
        "train_n": len(train_patients),
        "val_n": len(val_patients),
        "test_n": len(test_patients),
        "train_sepsis_rate": round(_sepsis_rate(train_patients), 4),
        "val_sepsis_rate": round(_sepsis_rate(val_patients), 4),
        "test_sepsis_rate": round(_sepsis_rate(test_patients), 4),
        "frozen": True,
    }

    logger.info(
        "Split: train=%d (sep=%.2f%%), val=%d (sep=%.2f%%), test=%d (sep=%.2f%%)",
        result["train_n"], result["train_sepsis_rate"] * 100,
        result["val_n"], result["val_sepsis_rate"] * 100,
        result["test_n"], result["test_sepsis_rate"] * 100,
    )
    return result


# ---------------------------------------------------------------------------
# 5. Sliding window — experiments/common.py::build_windows_padded uyarlamasi
# ---------------------------------------------------------------------------

def build_windows(
    df: pd.DataFrame,
    feature_cols: list[str],
    window: int = 24,
    stride: int = 6,
    label_col: str = "HorizonLabel",
    min_hours: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sliding window tensoru uretir; kisa hastalar zero-pad edilir.

    Args:
        df: Patient_ID, Hour, label_col sutunlari olan DataFrame.
        feature_cols: Feature sutun isimleri.
        window: Pencere boyutu (saat). Default=24.
        stride: Sliding step. Default=6.
        label_col: Hedef etiket sutunu.
        min_hours: Bu saatin altindaki hastalar atilir.

    Returns:
        X: (N, T, F) float32 — zero-padded pencereler
        y: (N,) int32 — etiketler
        pids: (N,) hasta kimlikleri
        mask: (N, T) bool — True=gecerli, False=padding
    """
    df = df.sort_values(["Patient_ID", "Hour"]).reset_index(drop=True)
    F = len(feature_cols)

    X_list, y_list, p_list, m_list = [], [], [], []

    for pid, pdf in df.groupby("Patient_ID", sort=False):
        L = len(pdf)
        if L < min_hours:
            continue
        feats = pdf[feature_cols].to_numpy(dtype=np.float32)
        labels = pdf[label_col].to_numpy(dtype=np.int32)

        if L < window:
            # Kisa hasta: tek pencere, zero-pad basa
            pad_len = window - L
            X_w = np.zeros((window, F), dtype=np.float32)
            X_w[pad_len:] = feats
            msk = np.zeros(window, dtype=bool)
            msk[pad_len:] = True
            X_list.append(X_w)
            y_list.append(int(labels[-1]))
            p_list.append(pid)
            m_list.append(msk)
        else:
            for start in range(0, L - window + 1, stride):
                end = start + window
                X_list.append(feats[start:end])
                y_list.append(int(labels[end - 1]))
                p_list.append(pid)
                m_list.append(np.ones(window, dtype=bool))

    if not X_list:
        return (
            np.zeros((0, window, F), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
            np.array([], dtype=object),
            np.zeros((0, window), dtype=bool),
        )

    return (
        np.stack(X_list).astype(np.float32),
        np.asarray(y_list, dtype=np.int32),
        np.asarray(p_list),
        np.stack(m_list),
    )


# ---------------------------------------------------------------------------
# 6. Grafik uretimi
# ---------------------------------------------------------------------------


def _histogram_input_array(values: Any) -> np.ndarray:
    """Dagilim grafikleri icin 1 boyutlu ``float64`` NumPy dizisi uretir.

    Args:
        values: Tek boyutlu seri benzeri (Series, ndarray vb.) sayisal ornekler.

    Returns:
        Sonlu (+/-Inf haric) degerleri iceren 1 boyut ndarray (float64).
    """
    arr = np.asarray(pd.Series(values, copy=False).to_numpy(copy=False))
    arr = np.ravel(np.asarray(arr, dtype=np.float64))
    return arr[np.isfinite(arr)]


def _histogram_uniform_counts_edges(arr: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Esit genislikli bin kenarlari ile histogram sayimi (``np.histogram`` alternatifi).

    Python 3.14 ile bazi NumPy surumlerinde ``np.histogram`` ic dongusunde yayin hatası
    goruldugu icin ``searchsorted`` + ``bincount`` kullanilir (on-isleme rapor grafikleri).

    Args:
        arr: Tek boyut, sonlu `float64` degerler.
        bins: Pozitif bin sayisi.

    Returns:
        ``(counts, edges)``: ``counts`` boyutu ``bins``, ``edges`` boyutu ``bins + 1``.
    """
    if arr.size == 0 or bins < 1:
        return np.zeros(0), np.linspace(0.0, 1.0, max(bins + 1, 2))
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if not np.isfinite(lo) or not np.isfinite(hi):
        edges = np.linspace(0.0, 1.0, bins + 1, dtype=np.float64)
        return np.zeros(bins, dtype=np.float64), edges
    if hi <= lo:
        eps = np.finfo(np.float64).eps
        edges = np.array([lo, lo + eps], dtype=np.float64)
        return np.array([float(arr.size)], dtype=np.float64), edges
    edges = np.linspace(lo, hi, bins + 1, dtype=np.float64)
    ix = np.searchsorted(edges, arr, side="right") - 1
    ix = np.clip(ix, 0, bins - 1)
    counts = np.bincount(ix, minlength=bins).astype(np.float64)
    return counts, edges


def _draw_histogram_bins(
    ax: Axes,
    values: Any,
    *,
    bins: int,
    color: str,
    edgecolor: str,
    alpha: float,
) -> None:
    """``Axes.hist`` yerine düz çubuk + güvenli bin sayimi ile histogram çizer.

    Matplotlib dahili histogramu ve bazı ortamlarda ``np.histogram`` Python 3.14 ile yayin hatasına
    düşebiliyor; ``_histogram_uniform_counts_edges`` kullanilir.

    Args:
        ax: Hedef eksen.
        values: Seri-benzeri 1 boyutlu ham sayilar.
        bins: Kutucuk sayisi.
        color: Çubuk dolgu rengi.
        edgecolor: Çubuk çerçeve rengi.
        alpha: Opaklık.
    """
    arr = _histogram_input_array(values)
    if arr.size == 0:
        return
    counts, edges = _histogram_uniform_counts_edges(arr, bins)
    widths = np.diff(edges)
    centers = edges[:-1] + widths / 2.0
    ax.bar(
        centers,
        counts,
        width=widths,
        align="center",
        color=color,
        edgecolor=edgecolor,
        alpha=alpha,
    )


def make_figures(
    df_raw: pd.DataFrame,
    df_proc: pd.DataFrame,
    split_info: dict,
    output_dir: Path,
) -> None:
    """4 standart PNG uretir (standardize-figure rcParams, Turkce, 300dpi).

    Uretilen dosyalar:
        dist_before_after_HR.png, dist_before_after_Temp.png,
        dist_before_after_Lactate.png, train_val_test_split.png

    Args:
        df_raw: Ham birlesik DataFrame (preprocessing oncesi).
        df_proc: Islenip scale edilmis DataFrame (train).
        split_info: patient_based_split() ciktisi.
        output_dir: PNG hedef klasoru.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sns.set_palette("colorblind")

    # --- dist_before_after_HR.png ---
    if "HR" in df_raw.columns and "HR" in df_proc.columns:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        hr_raw = df_raw["HR"].dropna()
        hr_proc = df_proc["HR"].dropna()
        _draw_histogram_bins(
            axes[0],
            hr_raw.clip(0, 250),
            bins=60,
            color="steelblue",
            edgecolor="white",
            alpha=0.85,
        )
        axes[0].set_xlabel("HR (bpm)")
        axes[0].set_ylabel("Satir Sayisi")
        axes[0].set_title("HR — Ham Dagilim")
        _draw_histogram_bins(
            axes[1],
            hr_proc,
            bins=60,
            color="tomato",
            edgecolor="white",
            alpha=0.85,
        )
        axes[1].set_xlabel("HR (z-score)")
        axes[1].set_ylabel("Satir Sayisi")
        axes[1].set_title("HR — StandardScaler Sonrasi")
        plt.tight_layout()
        plt.savefig(output_dir / "dist_before_after_HR.png")
        plt.close(fig)
        logger.info("dist_before_after_HR.png kaydedildi")

    # --- dist_before_after_Temp.png ---
    if "Temp" in df_raw.columns and "Temp" in df_proc.columns:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        t_raw = df_raw["Temp"].dropna()
        t_proc = df_proc["Temp"].dropna()
        _draw_histogram_bins(
            axes[0],
            t_raw.clip(30, 43),
            bins=60,
            color="steelblue",
            edgecolor="white",
            alpha=0.85,
        )
        axes[0].set_xlabel("Sicaklik (°C)")
        axes[0].set_ylabel("Satir Sayisi")
        axes[0].set_title("Temp — Ham Dagilim")
        _draw_histogram_bins(
            axes[1],
            t_proc,
            bins=60,
            color="tomato",
            edgecolor="white",
            alpha=0.85,
        )
        axes[1].set_xlabel("Temp (z-score)")
        axes[1].set_ylabel("Satir Sayisi")
        axes[1].set_title("Temp — StandardScaler Sonrasi")
        plt.tight_layout()
        plt.savefig(output_dir / "dist_before_after_Temp.png")
        plt.close(fig)
        logger.info("dist_before_after_Temp.png kaydedildi")

    # --- dist_before_after_Lactate.png ---
    # Lactate drop listesinde; ham verinin log1p uygulansaydi simulasyonu
    if "Lactate" in df_raw.columns:
        lac_raw = df_raw["Lactate"].dropna().clip(lower=0)
        lac_log = np.log1p(lac_raw)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        _draw_histogram_bins(
            axes[0],
            lac_raw.clip(0, 30),
            bins=50,
            color="steelblue",
            edgecolor="white",
            alpha=0.85,
        )
        axes[0].set_xlabel("Laktat (mmol/L)")
        axes[0].set_ylabel("Satir Sayisi")
        axes[0].set_title("Lactate — Ham Dagilim")
        _draw_histogram_bins(
            axes[1],
            lac_log,
            bins=50,
            color="mediumseagreen",
            edgecolor="white",
            alpha=0.85,
        )
        axes[1].set_xlabel("log1p(Laktat)")
        axes[1].set_ylabel("Satir Sayisi")
        axes[1].set_title("Lactate — log1p Sonrasi")
        plt.tight_layout()
        plt.savefig(output_dir / "dist_before_after_Lactate.png")
        plt.close(fig)
        logger.info("dist_before_after_Lactate.png kaydedildi")
    else:
        # Lactate column dropped — use BUN as log1p example instead
        if "BUN" in df_raw.columns and "BUN" in df_proc.columns:
            bun_raw = df_raw["BUN"].dropna().clip(lower=0)
            bun_log = np.log1p(bun_raw)
            bun_scaled = df_proc["BUN"].dropna()
            fig, axes = plt.subplots(1, 3, figsize=(14, 4))
            _draw_histogram_bins(
                axes[0],
                bun_raw.clip(0, 150),
                bins=50,
                color="steelblue",
                edgecolor="white",
                alpha=0.85,
            )
            axes[0].set_xlabel("BUN (mg/dL)")
            axes[0].set_title("BUN — Ham Dagilim")
            _draw_histogram_bins(
                axes[1],
                bun_log,
                bins=50,
                color="mediumseagreen",
                edgecolor="white",
                alpha=0.85,
            )
            axes[1].set_xlabel("log1p(BUN)")
            axes[1].set_title("BUN — log1p Sonrasi")
            _draw_histogram_bins(
                axes[2],
                bun_scaled,
                bins=50,
                color="tomato",
                edgecolor="white",
                alpha=0.85,
            )
            axes[2].set_xlabel("BUN (z-score)")
            axes[2].set_title("BUN — Scaled")
            for ax in axes:
                ax.set_ylabel("Satir Sayisi")
            plt.tight_layout()
            plt.savefig(output_dir / "dist_before_after_Lactate.png")
            plt.close(fig)
            logger.info("dist_before_after_Lactate.png (BUN ornegi) kaydedildi")

    # --- train_val_test_split.png ---
    splits = ["Train", "Val", "Test"]
    totals = [split_info["train_n"], split_info["val_n"], split_info["test_n"]]
    sep_rates = [
        split_info["train_sepsis_rate"],
        split_info["val_sepsis_rate"],
        split_info["test_sepsis_rate"],
    ]
    sep_counts = [int(t * r) for t, r in zip(totals, sep_rates)]
    non_sep = [t - s for t, s in zip(totals, sep_counts)]

    x = np.arange(len(splits))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    bars_non = axes[0].bar(x, non_sep, label="Sepsis Yok", color="steelblue")
    bars_sep = axes[0].bar(x, sep_counts, bottom=non_sep, label="Sepsis Var", color="tomato")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(splits)
    axes[0].set_ylabel("Hasta Sayisi")
    axes[0].set_title("Train/Val/Test — Hasta Sayisi ve Sepsis Dengesi")
    axes[0].legend()
    for bar, total in zip(bars_non, totals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, total + 30, f"{total:,}", ha="center", fontsize=9)

    axes[1].bar(splits, [r * 100 for r in sep_rates], color=["steelblue", "darkorange", "mediumseagreen"])
    axes[1].set_ylabel("Sepsis Orani (%)")
    axes[1].set_title("Split Bazinda Sepsis Orani (%)")
    axes[1].set_ylim(0, max(sep_rates) * 100 * 1.3)
    for i, rate in enumerate(sep_rates):
        axes[1].text(i, rate * 100 + 0.1, f"{rate * 100:.2f}%", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_dir / "train_val_test_split.png")
    plt.close(fig)
    logger.info("train_val_test_split.png kaydedildi")


# ---------------------------------------------------------------------------
# 7. Ana pipeline
# ---------------------------------------------------------------------------

def main(
    set_a_dir: str,
    set_b_dir: str,
    output_dir: str,
    figure_dir: str,
    feature_stats_path: str,
    splits_path: str,
    horizon: int = 6,
    window: int = 24,
    stride: int = 6,
    seed: int = 42,
    n_patients: Optional[int] = None,
    save_windows: bool = True,
) -> dict:
    """8 adimli preprocessing pipeline: yukle, isle, bolet, pencerele, kaydet.

    Args:
        set_a_dir: training_setA klasoru.
        set_b_dir: training_setB klasoru.
        output_dir: Buyuk cikti dosyalari (CSV, NPZ) icin klasor.
        figure_dir: PNG grafikleri icin klasor.
        feature_stats_path: feature_stats.json hedef yolu.
        splits_path: splits.json hedef yolu.
        horizon: Tahmin ufku (saat).
        window: DL pencere boyutu (saat).
        stride: DL stride.
        seed: Tekrar uretilebilirlik.
        n_patients: Her setten max hasta (test icin, None=tum).
        save_windows: True ise windows_train.npz kaydeder (zaman alir).

    Returns:
        Pipeline ozet sozlugu.
    """
    logger.info("=== Faz 3 Preprocessing Baslıyor ===")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Adim 1: Ham veri yukle ---
    df_raw = load_and_merge(Path(set_a_dir), Path(set_b_dir), n_patients=n_patients)

    # --- Adim 7: Hasta bazli split (preprocessing oncesi — patient ID'ler lazim) ---
    split_info = patient_based_split(df_raw, val_ratio=0.15, test_ratio=0.15, seed=seed)
    Path(splits_path).parent.mkdir(parents=True, exist_ok=True)
    Path(splits_path).write_text(json.dumps(split_info, indent=2, ensure_ascii=False))
    logger.info("splits.json kaydedildi: %s", splits_path)

    train_pids = set(split_info["train_patients"])
    val_pids = set(split_info["val_patients"])
    test_pids = set(split_info["test_patients"])

    df_train_raw = df_raw[df_raw["Patient_ID"].isin(train_pids)].copy()
    df_val_raw = df_raw[df_raw["Patient_ID"].isin(val_pids)].copy()
    df_test_raw = df_raw[df_raw["Patient_ID"].isin(test_pids)].copy()

    # --- Adim 2-6: Preprocessing (scaler train'den fit) ---
    logger.info("Train preprocessing (fit scaler)...")
    df_train_proc, scaler = preprocess(df_train_raw, scaler=None, fit_scaler=True)

    logger.info("Val preprocessing (transform only)...")
    df_val_proc, _ = preprocess(df_val_raw, scaler=scaler, fit_scaler=False)

    logger.info("Test preprocessing (transform only)...")
    df_test_proc, _ = preprocess(df_test_raw, scaler=scaler, fit_scaler=False)

    # Birlesik islenmi veri
    df_proc_all = pd.concat([df_train_proc, df_val_proc, df_test_proc], ignore_index=True)

    # --- Adim 7: Horizon etiket ---
    logger.info("Horizon etiketi olusturuluyor (h=%d)...", horizon)
    df_proc_all = create_horizon_labels(df_proc_all, horizon=horizon)

    # --- CSV kaydet ---
    csv_path = out_dir / "processed_setAB.csv"
    df_proc_all.to_csv(csv_path, index=False)
    logger.info("processed_setAB.csv kaydedildi: %s (%d satir)", csv_path, len(df_proc_all))

    # --- feature_stats.json ---
    feature_cols = [c for c in FEATURE_ORDER if c in df_proc_all.columns]
    scaler_stats = {}
    for i, col in enumerate(SCALE_COLS):
        if hasattr(scaler, "mean_") and i < len(scaler.mean_):
            scaler_stats[col] = {
                "mean": float(scaler.mean_[i]),
                "std": float(scaler.scale_[i]),
            }

    feature_stats = {
        "feature_order": feature_cols,
        "log_transform_cols": LOG_COLS,
        "scale_cols": SCALE_COLS,
        "scaler_stats": scaler_stats,
        "source": "train split fit — PhysioNet 2019 setA+B",
        "horizon": horizon,
        "n_train_patients": split_info["train_n"],
    }
    Path(feature_stats_path).parent.mkdir(parents=True, exist_ok=True)
    Path(feature_stats_path).write_text(json.dumps(feature_stats, indent=2, ensure_ascii=False))
    logger.info("feature_stats.json kaydedildi: %s", feature_stats_path)

    # --- Adim 8: Windowing (train) ---
    if save_windows:
        logger.info("Sliding window uretiliyor (W=%d, stride=%d)...", window, stride)
        df_train_labeled = df_proc_all[df_proc_all["Patient_ID"].isin(train_pids)].copy()
        X, y, pids, mask = build_windows(df_train_labeled, feature_cols, window=window, stride=stride)
        npz_path = out_dir / "windows_train.npz"
        np.savez_compressed(npz_path, X=X, y=y, pids=pids, mask=mask)
        logger.info("windows_train.npz: X=%s, y=%s -> %s", X.shape, y.shape, npz_path)
    else:
        X = np.zeros((0,), dtype=np.float32)
        logger.info("Windowing atlanıyor (save_windows=False)")

    # --- Grafikler ---
    make_figures(df_raw, df_train_proc, split_info, Path(figure_dir))

    # --- Ozet ---
    horizon_pos_rate = float(df_proc_all["HorizonLabel"].mean()) if "HorizonLabel" in df_proc_all.columns else float("nan")
    summary = {
        "kohort": {
            "toplam_hasta": df_raw["Patient_ID"].nunique(),
            "toplam_satir": len(df_raw),
        },
        "split": {
            "train_n": split_info["train_n"],
            "val_n": split_info["val_n"],
            "test_n": split_info["test_n"],
            "train_sepsis_rate": split_info["train_sepsis_rate"],
        },
        "features": {"n_features": len(feature_cols), "feature_order": feature_cols},
        "horizon": horizon,
        "horizon_pos_rate": round(horizon_pos_rate, 4),
        "windows_train_n": int(X.shape[0]) if len(X.shape) > 0 else 0,
        "processed_csv": str(csv_path),
    }
    summary_path = out_dir / "preprocessing_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    logger.info("=== Faz 3 Preprocessing Tamamlandı ===")
    logger.info(
        "Train=%d, Val=%d, Test=%d | Features=%d | HorizonPos=%.2f%%",
        split_info["train_n"], split_info["val_n"], split_info["test_n"],
        len(feature_cols), horizon_pos_rate * 100,
    )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Faz 3 — PhysioNet 2019 Preprocessing")
    parser.add_argument("--set-a", required=True)
    parser.add_argument("--set-b", required=True)
    parser.add_argument("--output-dir", required=True, help="CSV + NPZ cikti klasoru")
    parser.add_argument("--figure-dir", required=True, help="PNG grafik klasoru")
    parser.add_argument("--feature-stats", required=True, help="feature_stats.json yolu")
    parser.add_argument("--splits", required=True, help="splits.json yolu")
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--window", type=int, default=24)
    parser.add_argument("--stride", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-patients", type=int, default=None)
    parser.add_argument("--no-windows", action="store_true", help="Windowing NPZ uretme")
    args = parser.parse_args()

    result = main(
        set_a_dir=args.set_a,
        set_b_dir=args.set_b,
        output_dir=args.output_dir,
        figure_dir=args.figure_dir,
        feature_stats_path=args.feature_stats,
        splits_path=args.splits,
        horizon=args.horizon,
        window=args.window,
        stride=args.stride,
        seed=args.seed,
        n_patients=args.n_patients,
        save_windows=not args.no_windows,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
