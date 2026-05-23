#!/usr/bin/env python3
"""Adim 10 — Genisletilmis on-isleme (v2 CSV + frozen split).

Ozellikler:
    1) Olcum yogunlugu: total_obs_count, inspection_freq (Zhao et al. uyumlu).
    2) ffill/bfill sonrasi train-ustunde fit IterativeImputer, val/test transform.

`splits.json` degistirilmez; hedef klasore frozen kopya yazilir.

Ciktilar (varsayilan yollar ile):
    - data/processed/processed_setAB_v2.csv
    - data/processed/windows_train_v2.npz
    - adim_10/ciktilar/feature_stats_v2.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Optional

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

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


def _histogram_bar_axis(
    ax: Any,
    values: Any,
    bins: int,
    *,
    color: str,
    edgecolor: str,
    alpha: float,
) -> None:
    """``Axes.hist`` / ``np.histogram`` yerine ``searchsorted`` + ``bar`` ile dagilim cizer.

    ``np.histogram`` bazi NumPy/Python 3.14 birlesimlerinde ic yayin hatasina dusebilir.

    Args:
        ax: Matplotlib eksen nesnesi.
        values: 1 boyutlu seri-benzeri degerler.
        bins: Bin sayisi.
        color: Bar dolgu rengi.
        edgecolor: Cerceve rengi.
        alpha: Opaklık.
    """
    arr = np.ravel(np.asarray(values, dtype=np.float64))
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if not np.isfinite(lo) or not np.isfinite(hi):
        return
    if hi <= lo:
        edges = np.array([lo, lo + np.finfo(np.float64).eps], dtype=np.float64)
        counts = np.array([float(arr.size)], dtype=np.float64)
    else:
        edges = np.linspace(lo, hi, bins + 1, dtype=np.float64)
        ix = np.searchsorted(edges, arr, side="right") - 1
        ix = np.clip(ix, 0, bins - 1)
        counts = np.bincount(ix, minlength=bins).astype(np.float64)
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


LOG_COLS = ["MAP", "BUN", "Creatinine", "Glucose", "WBC", "Platelets"]

FEATURE_ORDER_FINAL = [
    "HR",
    "O2Sat",
    "Temp",
    "MAP",
    "Resp",
    "BUN",
    "Chloride",
    "Creatinine",
    "Glucose",
    "Hct",
    "Hgb",
    "WBC",
    "Platelets",
    "total_obs_count",
    "inspection_freq",
    "Age",
    "HospAdmTime",
    "ICULOS",
    "Gender_0",
    "Gender_1",
]

SCALE_COLS_EXT = [
    "HR",
    "O2Sat",
    "Temp",
    "MAP",
    "Resp",
    "BUN",
    "Chloride",
    "Creatinine",
    "Glucose",
    "Hct",
    "Hgb",
    "WBC",
    "Platelets",
    "total_obs_count",
    "inspection_freq",
]

META_COLS = {"Patient_ID", "Hour", "SepsisLabel", "HorizonLabel", "set_label", "ICULOS"}

_DROP_COLS = {
    "Unnamed: 0",
    "SBP",
    "DBP",
    "EtCO2",
    "BaseExcess",
    "HCO3",
    "pH",
    "PaCO2",
    "Alkalinephos",
    "Calcium",
    "Magnesium",
    "Phosphate",
    "Potassium",
    "PTT",
    "Fibrinogen",
    "Unit1",
    "Unit2",
    "TroponinI",
    "Bilirubin_direct",
    "AST",
    "Bilirubin_total",
    "Lactate",
    "SaO2",
    "FiO2",
}


def load_faz3_module(repo_root: Path) -> Any:
    """Adim 3 run_preprocessing modulunu dinamik yukler."""

    mod_path = repo_root / "adim_3_2026-05-07" / "kod" / "run_preprocessing.py"
    spec = importlib.util.spec_from_file_location("faz3_run_preprocessing", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Modul bulunamadi: {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def attach_measurement_density(df: pd.DataFrame) -> pd.DataFrame:
    """Kumulu olcum sayisi ve inceleme frekansini tam kohorta ekler."""

    measured_candidates = [
        "HR",
        "O2Sat",
        "Temp",
        "SBP",
        "MAP",
        "DBP",
        "Resp",
        "HCO3",
        "pH",
        "PaCO2",
        "AST",
        "BUN",
        "Alkalinephos",
        "AlkalinePhos",
        "Chloride",
        "Creatinine",
        "Lactate",
        "Magnesium",
        "Potassium",
        "Bilirubin_direct",
        "Bilirubin_total",
        "PTT",
        "WBC",
        "Fibrinogen",
        "Platelets",
        "Glucose",
        "Hgb",
        "Hct",
        "TroponinI",
        "SaO2",
        "FiO2",
    ]
    seen: set[str] = set()
    present: list[str] = []
    for c in measured_candidates:
        if c in df.columns and c not in seen:
            seen.add(c)
            present.append(c)
    df = df.sort_values(["Patient_ID", "Hour"]).copy()
    if not present:
        logger.warning("Olculebilir kanal yok; yogunluk sifirlanir.")
        df["total_obs_count"] = 0.0
        df["inspection_freq"] = 0.0
        return df
    row_obs = df[present].notna().sum(axis=1).astype(np.float64)
    df["row_obs_count"] = row_obs
    df["total_obs_count"] = df.groupby("Patient_ID")["row_obs_count"].cumsum().astype(np.float64)
    iculos_num = pd.to_numeric(df["ICULOS"], errors="coerce").replace(0, np.nan).fillna(1.0).clip(
        lower=1.0
    )
    df["inspection_freq"] = (df["total_obs_count"] / iculos_num).astype(np.float64)
    df = df.drop(columns=["row_obs_count"])
    return df


def build_scaler_stats(
    scaler: StandardScaler, scaled_column_order: list[str]
) -> dict[str, dict[str, float]]:
    """StandardScaler'dan scaler_stats sozlugu uretir."""

    out: dict[str, dict[str, float]] = {}
    if not hasattr(scaler, "mean_"):
        return out
    for i, name in enumerate(scaled_column_order):
        if i < len(scaler.mean_):
            out[name] = {
                "mean": float(scaler.mean_[i]),
                "std": float(scaler.scale_[i]),
            }
    return out


def preprocess_with_imputer_v2(
    df: pd.DataFrame,
    scaler: Optional[StandardScaler],
    fit_scaler: bool,
    imputer: Optional[IterativeImputer],
    fit_imputer: bool,
    iter_imp_cols: list[str],
) -> tuple[pd.DataFrame, StandardScaler, Optional[IterativeImputer]]:
    """Faz 3 preprocess ile uyumlu is akisi + iterative imputer + iki yogunluk sutunu."""

    merged = df.copy()
    meta_present = {c: merged[c].copy() for c in META_COLS if c in merged.columns}

    if "Unit1" in merged.columns and "Unit2" in merged.columns:
        merged["Unit"] = merged["Unit1"].fillna(0) + merged["Unit2"].fillna(0)

    merged = merged.drop(columns=[c for c in _DROP_COLS if c in merged.columns], errors="ignore")

    if "Patient_ID" in merged.columns:
        merged = merged.sort_values(["Patient_ID", "Hour"]).copy()
        non_pid = [c for c in merged.columns if c != "Patient_ID"]
        merged[non_pid] = merged.groupby("Patient_ID")[non_pid].transform(lambda s: s.ffill().bfill())
        merged = merged.reset_index(drop=True)

    iter_existing = [c for c in iter_imp_cols if c in merged.columns]
    imputer_out: Optional[IterativeImputer]
    if iter_existing:
        if fit_imputer or imputer is None:
            imp_inst = IterativeImputer(random_state=42, max_iter=8, tol=1e-3)
            merged[iter_existing] = np.asarray(imp_inst.fit_transform(merged[iter_existing]))
            imputer_out = imp_inst
        else:
            merged[iter_existing] = np.asarray(imputer.transform(merged[iter_existing]))
            imputer_out = imputer
    else:
        imputer_out = imputer if not fit_imputer else None

    for col in LOG_COLS:
        if col in merged.columns:
            vals = merged[col].fillna(0).clip(lower=0)
            merged[col] = np.log1p(vals).replace([np.inf, -np.inf], 0).fillna(0)

    scale_cols_here = [c for c in SCALE_COLS_EXT if c in merged.columns]
    scaler_out: StandardScaler | None = None
    if scale_cols_here:
        for col in scale_cols_here:
            merged[col] = merged[col].replace([np.inf, -np.inf], 0).fillna(0)
        if fit_scaler:
            scaler_out = StandardScaler()
            merged[scale_cols_here] = scaler_out.fit_transform(merged[scale_cols_here])
        elif scaler is not None:
            scaler_out = scaler
            merged[scale_cols_here] = scaler.transform(merged[scale_cols_here])
        else:
            raise ValueError("fit_scaler=False icin scaler gerekli")
        merged[scale_cols_here] = merged[scale_cols_here].replace([np.inf, -np.inf], 0).fillna(0)

    if scaler_out is None:
        raise ValueError("Scaler uretilemedi")

    if "Gender" in merged.columns:
        dummies = pd.get_dummies(merged["Gender"].fillna(0), prefix="Gender")
        for gc in ["Gender_0", "Gender_1"]:
            if gc not in dummies.columns:
                dummies[gc] = 0
        merged = pd.concat([merged.drop(columns=["Gender"]), dummies[["Gender_0", "Gender_1"]]], axis=1)

    merged = merged.dropna()

    for col, serie in meta_present.items():
        if col not in merged.columns:
            merged[col] = serie.loc[merged.index].values

    merged = merged.drop(columns=[c for c in ("Unit",) if c in merged.columns])
    merged = merged.reset_index(drop=True)
    return merged, scaler_out, imputer_out


def main() -> dict:
    """CLI — v2 preprocessing pipeline."""

    parser = argparse.ArgumentParser(description="Adim 10 genisletilmis preprocessing v2")
    parser.add_argument("--set-a", required=True)
    parser.add_argument("--set-b", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--figure-dir", required=True)
    parser.add_argument("--feature-stats", required=True)
    parser.add_argument("--splits-copy", required=True)
    parser.add_argument(
        "--source-splits",
        default="",
        help="frozen splits kaynagi (bos: adim_3/ciktilar/splits.json)",
    )
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--window", type=int, default=24)
    parser.add_argument("--stride", type=int, default=6)
    parser.add_argument("--n-patients", type=int, default=None)
    parser.add_argument("--no-windows", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    faz3_mod = load_faz3_module(repo_root)

    splits_src = Path(
        args.source_splits or repo_root / "adim_3_2026-05-07" / "ciktilar" / "splits.json"
    )
    if not splits_src.exists():
        raise FileNotFoundError(f"splits kaynagi yok: {splits_src}")

    splits_dst = Path(args.splits_copy)
    splits_dst.parent.mkdir(parents=True, exist_ok=True)
    splits_dst.write_text(splits_src.read_text(encoding="utf-8"), encoding="utf-8")

    split_info = json.loads(splits_src.read_text(encoding="utf-8"))
    train_pids = set(split_info["train_patients"])
    val_pids = set(split_info["val_patients"])
    test_pids = set(split_info["test_patients"])

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(args.figure_dir)
    art_dir = Path(args.feature_stats).parent
    art_dir.mkdir(parents=True, exist_ok=True)

    df_raw = faz3_mod.load_and_merge(Path(args.set_a), Path(args.set_b), n_patients=args.n_patients)
    df_raw = attach_measurement_density(df_raw)

    df_train_raw = df_raw[df_raw["Patient_ID"].isin(train_pids)].copy()
    df_val_raw = df_raw[df_raw["Patient_ID"].isin(val_pids)].copy()
    df_test_raw = df_raw[df_raw["Patient_ID"].isin(test_pids)].copy()

    iter_targets = ["BUN", "Chloride", "Creatinine", "Glucose", "Hct", "Hgb", "WBC", "Platelets"]

    logger.info("Train v2 (fit imputer + scaler)...")
    df_train_proc, scaler_fit, imp_fit = preprocess_with_imputer_v2(
        df_train_raw,
        scaler=None,
        fit_scaler=True,
        imputer=None,
        fit_imputer=True,
        iter_imp_cols=iter_targets,
    )
    logger.info("Val/test transform...")
    df_val_proc, _, _ = preprocess_with_imputer_v2(
        df_val_raw,
        scaler=scaler_fit,
        fit_scaler=False,
        imputer=imp_fit,
        fit_imputer=False,
        iter_imp_cols=iter_targets,
    )
    df_test_proc, _, _ = preprocess_with_imputer_v2(
        df_test_raw,
        scaler=scaler_fit,
        fit_scaler=False,
        imputer=imp_fit,
        fit_imputer=False,
        iter_imp_cols=iter_targets,
    )

    df_all = pd.concat([df_train_proc, df_val_proc, df_test_proc], ignore_index=True)
    df_all = faz3_mod.create_horizon_labels(df_all, horizon=args.horizon)

    csv_path = out_dir / "processed_setAB_v2.csv"
    df_all.to_csv(csv_path, index=False)

    scale_order = [c for c in SCALE_COLS_EXT if c in df_train_proc.columns]
    scaler_payload = build_scaler_stats(scaler_fit, scale_order)

    imputer_pkl = art_dir / "iterative_imputer_train.pkl"
    if imp_fit is not None:
        imputer_pkl.write_bytes(pickle.dumps(imp_fit))

    fs_path = Path(args.feature_stats)
    fs_payload = {
        "feature_order": FEATURE_ORDER_FINAL,
        "log_transform_cols": LOG_COLS,
        "scale_cols": scale_order,
        "scaler_stats": scaler_payload,
        "source": "Adim10 v2 — yogunluk + IterativeImputer",
        "horizon": args.horizon,
        "n_features": len(FEATURE_ORDER_FINAL),
        "frozen_split_source": str(splits_src.resolve()),
        "iterative_imputer_path": str(imputer_pkl.resolve()) if imp_fit is not None else "",
    }
    fs_path.write_text(json.dumps(fs_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    windows_shape = None
    if not args.no_windows:
        df_tl = df_all[df_all["Patient_ID"].isin(train_pids)].copy()
        x_w, y_w, pids_w, mask_w = faz3_mod.build_windows(
            df_tl,
            FEATURE_ORDER_FINAL,
            window=args.window,
            stride=args.stride,
        )
        np.savez_compressed(out_dir / "windows_train_v2.npz", X=x_w, y=y_w, pids=pids_w, mask=mask_w)
        windows_shape = list(x_w.shape)

    faz3_mod.make_figures(df_raw, df_train_proc, split_info, fig_dir)

    if "total_obs_count" in df_all.columns:
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig_meas, axe = plt.subplots(figsize=(8, 5))
        ser = pd.to_numeric(df_all["total_obs_count"], errors="coerce").dropna()
        cap_hi = float(ser.quantile(0.99)) if len(ser) else 1.0
        _histogram_bar_axis(
            axe,
            ser.clip(0, cap_hi),
            60,
            color="steelblue",
            edgecolor="white",
            alpha=0.85,
        )
        axe.set_title("total_obs_count (v2, tum split, P99 clip)")
        axe.set_xlabel("Kumulu olcum sayisi")
        axe.set_ylabel("Satir sayisi")
        plt.tight_layout()
        plt.savefig(fig_dir / "measurement_total_obs_dist.png")
        plt.close(fig_meas)

    hz = float(df_all["HorizonLabel"].mean())
    summ = {
        "processed_csv_v2": str(csv_path.resolve()),
        "feature_stats_v2": str(fs_path.resolve()),
        "frozen_splits_copy": str(splits_dst.resolve()),
        "n_features": len(FEATURE_ORDER_FINAL),
        "horizon_pos_rate": round(hz, 4),
        "windows_train_shape": windows_shape,
    }
    (art_dir / "preprocessing_v2_summary.json").write_text(
        json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summ


if __name__ == "__main__":
    summary = main()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    sys.exit(0)
