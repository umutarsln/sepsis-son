"""early-detection tarzinda genis feature on isleme (hizli surum).

IterativeImputer yerine hasta-ici ffill/bfill + medyan kullanilir;
MICE tam veride etkisi sinirli oldugu icin (Faz 4.5) ablation icin yeterlidir.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


_DROP_COLS = {
    "Unnamed: 0", "SBP", "DBP", "EtCO2", "BaseExcess", "HCO3", "pH", "PaCO2",
    "Alkalinephos", "Calcium", "Magnesium", "Phosphate", "Potassium",
    "PTT", "Fibrinogen",
    "TroponinI", "Bilirubin_direct", "AST", "Bilirubin_total",
    "Lactate", "SaO2", "FiO2",
}

_LOG_COLS = ["MAP", "BUN", "Creatinine", "Glucose", "WBC", "Platelets"]

_ROBUST_COLS = [
    "HR", "O2Sat", "Temp", "MAP", "Resp", "BUN", "Chloride", "Creatinine",
    "Glucose", "Hct", "Hgb", "WBC", "Platelets",
]


def preprocess_wide_theirs(df: pd.DataFrame) -> pd.DataFrame:
    """sepsis-early-detection feature_engineering.py mantigina yakin on isleme yapar.

    Args:
        df: Ham satirlar (Patient_ID, Hour, SepsisLabel dahil).

    Returns:
        On islenmis DataFrame.
    """
    out = df.copy()
    out = out.drop(columns=[c for c in _DROP_COLS if c in out.columns], errors="ignore")

    if "Gender" in out.columns:
        gender_ohe = pd.get_dummies(out["Gender"], prefix="Gender")
        out = out.drop(columns=["Gender"]).join(gender_ohe)

    num_cols = out.select_dtypes(include=[np.number]).columns.tolist()
    meta = {"Patient_ID", "Hour", "SepsisLabel", "HorizonLabel", "set_label"}
    num_cols = [c for c in num_cols if c not in meta]

    out = out.sort_values(["Patient_ID", "Hour"] if "Hour" in out.columns else ["Patient_ID"])
    for col in num_cols:
        if col in out.columns:
            out[col] = out.groupby("Patient_ID")[col].transform(lambda s: s.ffill().bfill())
            out[col] = out[col].fillna(out[col].median())

    for col in _LOG_COLS:
        if col in out.columns:
            out[col] = np.log1p(out[col].clip(lower=0))

    for col in _ROBUST_COLS:
        if col in out.columns:
            med = out[col].median()
            iqr = out[col].quantile(0.75) - out[col].quantile(0.25)
            iqr = iqr if iqr > 1e-6 else 1.0
            out[col] = (out[col] - med) / iqr

    out = out.dropna()
    return out


def build_feature_matrix(
    df: pd.DataFrame,
    label_col: str,
    feature_mode: str,
    include_patient_id: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """Feature moduna gore X, y matrisi olusturur.

    Args:
        df: On islenmis veya processed CSV satirlari.
        label_col: Hedef sutun (SepsisLabel veya HorizonLabel).
        feature_mode: 'ours18' | 'wide_theirs' | 'wide_plus_hour'.
        include_patient_id: Patient_ID sayisal kod olarak eklensin mi.

    Returns:
        (X, y) pandas objeleri.
    """
    ours18 = [
        "HR", "O2Sat", "Temp", "MAP", "Resp", "BUN", "Chloride", "Creatinine",
        "Glucose", "Hct", "Hgb", "WBC", "Platelets", "Age", "HospAdmTime", "ICULOS",
        "Gender_0", "Gender_1",
    ]

    if feature_mode == "ours18":
        cols = [c for c in ours18 if c in df.columns]
    elif feature_mode in ("wide_theirs", "wide_plus_hour"):
        exclude = {
            label_col, "HorizonLabel", "SepsisLabel", "set_label", "Patient_ID",
        }
        cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]
        # early-detection'da Hour, Unit, ICULOS, HospAdmTime kalir
        for extra in ("Hour", "ICULOS", "HospAdmTime", "Unit"):
            if extra in df.columns and extra not in cols:
                cols.append(extra)
    else:
        raise ValueError(f"Bilinmeyen feature_mode: {feature_mode}")

    X = df[cols].copy()
    if include_patient_id and "Patient_ID" in df.columns:
        X["Patient_ID_code"] = pd.factorize(df["Patient_ID"].astype(str))[0]

    y = df[label_col].astype(int)
    return X, y
