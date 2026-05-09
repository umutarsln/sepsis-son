"""Katman 2 — Feature Genişletme (18 → 21).

Ham PSV'den SBP, miss_Lactate ve miss_FiO2 üretir; XGBoost ve RF modellerini
21 feature ile yeniden eğitir. VIF kontrolü ile SBP-MAP çoklu bağlantısını
doğrular. SHAP bar chart üretir.

Missingness flag leakage önlemi: flaglar ffill/bfill öncesinde ham PSV'den
üretilip Patient_ID + ICULOS üzerinden join edilir.

Kullanım:
    python 02_feature_expansion.py
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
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
PSV_DIR_A = Path("/Users/umut/Desktop/Desktop/Final-Proje/prediction-of-sepsis/training_setA/training")
CSV_PATH = BASE / "data" / "processed" / "processed_setAB.csv"
SPLITS_PATH = BASE / "adim_3_2026-05-07" / "ciktilar" / "splits.json"
FEATURE_STATS_PATH = BASE / "adim_3_2026-05-07" / "ciktilar" / "feature_stats.json"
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

FEATURE_ORDER_21 = FEATURE_ORDER_18 + ["SBP", "miss_Lactate", "miss_FiO2"]


# ---------------------------------------------------------------------------
# Ham PSV'den missingness flag üretimi
# ---------------------------------------------------------------------------

def build_raw_flags(psv_dir: Path) -> pd.DataFrame:
    """Ham PSV dosyalarından Lactate ve FiO2 eksiklik flaglarını üretir.

    ffill/bfill uygulanmadan ÖNCE eksiklik durumu kaydedilir; bu sayede
    missingness leakage önlenir.

    Args:
        psv_dir: PSV dosyalarının bulunduğu dizin.

    Returns:
        Patient_ID, ICULOS, miss_Lactate, miss_FiO2 sütunlarını içeren DataFrame.
    """
    records = []
    psv_files = list(psv_dir.glob("*.psv"))
    log.info("Ham PSV dosyaları yükleniyor: %d dosya", len(psv_files))

    for psv_path in psv_files:
        patient_id = psv_path.stem  # ör. 'p000001'
        try:
            df_raw = pd.read_csv(psv_path, sep="|")
        except Exception as e:
            log.warning("PSV okunamadı %s: %s", psv_path.name, e)
            continue

        # Eksiklik flagları: ffill ÖNCE hesaplanır
        df_raw["miss_Lactate"] = df_raw["Lactate"].isna().astype(int)
        df_raw["miss_FiO2"] = df_raw["FiO2"].isna().astype(int)
        df_raw["Patient_ID"] = patient_id

        records.append(
            df_raw[["Patient_ID", "ICULOS", "SBP", "miss_Lactate", "miss_FiO2"]].copy()
        )

    flags_df = pd.concat(records, ignore_index=True)
    log.info("Ham PSV flag DataFrame boyutu: %s", flags_df.shape)
    return flags_df


# ---------------------------------------------------------------------------
# Veri yükleme ve feature genişletme
# ---------------------------------------------------------------------------

def load_expanded_data(
    flags_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """21-feature seti ile train/val/test matrislerini hazırlar.

    SBP: ham PSV'den alınır, ffill/bfill + log1p + StandardScaler uygulanır.
    miss_Lactate, miss_FiO2: binary flag, scale edilmez.

    Args:
        flags_df: Ham PSV'den üretilen flag DataFrame'i.

    Returns:
        X_train_21, y_train, X_val_21, y_val, X_test_21, y_test.
    """
    df = pd.read_csv(CSV_PATH)
    splits = json.loads(SPLITS_PATH.read_text())

    train_ids = set(splits["train_patients"])
    val_ids = set(splits["val_patients"])
    test_ids = set(splits["test_patients"])

    # Flags + SBP'yi join et (Patient_ID string formatını eşleştir)
    # processed_setAB.csv'de Patient_ID integer ya da string olabilir
    flags_df = flags_df.copy()
    df["Patient_ID_str"] = df["Patient_ID"].astype(str)
    flags_df["Patient_ID_str"] = flags_df["Patient_ID"].astype(str)

    df_merged = df.merge(
        flags_df[["Patient_ID_str", "ICULOS", "SBP", "miss_Lactate", "miss_FiO2"]],
        on=["Patient_ID_str", "ICULOS"],
        how="left",
    )

    log.info(
        "SBP eksiklik oranı (birleştirme sonrası): %.1f%%",
        100 * df_merged["SBP"].isna().mean(),
    )
    log.info(
        "miss_Lactate eksiklik (join sonrası NaN): %.1f%% | miss_FiO2: %.1f%%",
        100 * df_merged["miss_Lactate"].isna().mean(),
        100 * df_merged["miss_FiO2"].isna().mean(),
    )

    # SBP: ffill/bfill (hasta bazlı), log1p dönüşüm — negatif SBP olamaz
    df_merged["SBP"] = (
        df_merged.groupby("Patient_ID")["SBP"]
        .transform(lambda x: x.fillna(method="ffill").fillna(method="bfill"))
    )
    # Hâlâ NaN kalan (hasta boyunca hiç SBP ölçümü yok) → median impute
    sbp_median = df_merged["SBP"].median()
    df_merged["SBP"] = df_merged["SBP"].fillna(sbp_median)
    df_merged["SBP"] = np.log1p(df_merged["SBP"])

    # miss_Lactate ve miss_FiO2: join eşleşmeyen (setB veya kayıp) → 0
    df_merged["miss_Lactate"] = df_merged["miss_Lactate"].fillna(0).astype(float)
    df_merged["miss_FiO2"] = df_merged["miss_FiO2"].fillna(0).astype(float)

    # Train/Val/Test split
    df_train = df_merged[df_merged["Patient_ID"].isin(train_ids)].copy()
    df_val = df_merged[df_merged["Patient_ID"].isin(val_ids)].copy()
    df_test = df_merged[df_merged["Patient_ID"].isin(test_ids)].copy()

    # SBP StandardScaler (yalnızca train üzerinden fit)
    sbp_scaler = StandardScaler()
    df_train["SBP"] = sbp_scaler.fit_transform(df_train[["SBP"]])
    df_val["SBP"] = sbp_scaler.transform(df_val[["SBP"]])
    df_test["SBP"] = sbp_scaler.transform(df_test[["SBP"]])

    label_col = "HorizonLabel"
    X_train_21 = df_train[FEATURE_ORDER_21].values.astype(np.float32)
    y_train = df_train[label_col].values.astype(int)
    X_val_21 = df_val[FEATURE_ORDER_21].values.astype(np.float32)
    y_val = df_val[label_col].values.astype(int)
    X_test_21 = df_test[FEATURE_ORDER_21].values.astype(np.float32)
    y_test = df_test[label_col].values.astype(int)

    log.info(
        "21-feature veri — train=%d val=%d test=%d",
        len(y_train), len(y_val), len(y_test),
    )
    return X_train_21, y_train, X_val_21, y_val, X_test_21, y_test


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
# VIF kontrolü
# ---------------------------------------------------------------------------

def compute_vif(X: np.ndarray, feature_names: list[str]) -> pd.DataFrame:
    """Variance Inflation Factor hesaplar (SBP-MAP çoklu bağlantı tespiti).

    Args:
        X: Feature matrisi.
        feature_names: Feature isimleri.

    Returns:
        Feature ve VIF değerlerini içeren DataFrame.
    """
    try:
        from statsmodels.stats.outliers_influence import variance_inflation_factor
        vif_data = []
        for i in range(X.shape[1]):
            vif = variance_inflation_factor(X, i)
            vif_data.append({"feature": feature_names[i], "vif": float(vif)})
        return pd.DataFrame(vif_data).sort_values("vif", ascending=False)
    except ImportError:
        log.warning("statsmodels kurulu değil, VIF hesaplaması atlanıyor.")
        return pd.DataFrame({"feature": feature_names, "vif": [float("nan")] * len(feature_names)})


# ---------------------------------------------------------------------------
# Model eğitimi
# ---------------------------------------------------------------------------

def train_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> XGBClassifier:
    """XGBoost modelini eğitir (mevcut Faz 4 hiperparametreleri).

    Args:
        X_train: Eğitim feature matrisi.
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
    log.info("XGBoost eğitildi (21f) — best_iteration=%d", model.best_iteration)
    return model


def train_rf(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> RandomForestClassifier:
    """Random Forest modelini eğitir (mevcut Faz 4 hiperparametreleri).

    Args:
        X_train: Eğitim feature matrisi.
        y_train: Eğitim etiketleri.

    Returns:
        Eğitilmiş RandomForestClassifier modeli.
    """
    scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        class_weight={0: 1, 1: int(scale_pos_weight)},
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    log.info("Random Forest eğitildi (21f)")
    return model


# ---------------------------------------------------------------------------
# SHAP hesaplama
# ---------------------------------------------------------------------------

def compute_shap_bar(
    model: XGBClassifier,
    X_test: np.ndarray,
    feature_names: list[str],
    fig_path: Path,
    n_sample: int = 1000,
) -> None:
    """XGBoost için SHAP bar chart üretir.

    Args:
        model: Eğitilmiş XGBoost modeli.
        X_test: Test feature matrisi.
        feature_names: Feature isimleri.
        fig_path: Grafik kayıt yolu.
        n_sample: SHAP için kullanılacak örnek sayısı.
    """
    idx = np.random.choice(len(X_test), size=min(n_sample, len(X_test)), replace=False)
    X_sample = X_test[idx]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    mean_abs = np.abs(shap_values).mean(axis=0)
    sorted_idx = np.argsort(mean_abs)[::-1]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["tab:orange" if feat in ["SBP", "miss_Lactate", "miss_FiO2"] else "tab:blue"
              for feat in np.array(feature_names)[sorted_idx]]
    ax.barh(
        [feature_names[i] for i in sorted_idx],
        mean_abs[sorted_idx],
        color=colors,
        alpha=0.85,
    )
    ax.set_xlabel("Ortalama |SHAP| Değeri")
    ax.set_title("XGBoost 21-Feature SHAP Önem Sıralaması\n(turuncu = yeni eklenen featurelar)")
    ax.invert_yaxis()

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="tab:orange", label="Yeni feature (SBP / missingness)"),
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

def run_expansion() -> None:
    """Feature genişletme analizini baştan sona çalıştırır."""
    # 1. Ham PSV'den flagları ve SBP'yi yükle
    flags_df = build_raw_flags(PSV_DIR_A)

    # 2. 21-feature veri hazırla
    X_train, y_train, X_val, y_val, X_test, y_test = load_expanded_data(flags_df)

    # 3. VIF kontrolü (train setinde, SBP-MAP çoklu bağlantı tespiti)
    log.info("VIF hesaplanıyor (SBP-MAP kontrolü)...")
    vif_df = compute_vif(X_train, FEATURE_ORDER_21)
    log.info("VIF sonuçları:\n%s", vif_df.to_string(index=False))
    sbp_vif = vif_df.loc[vif_df["feature"] == "SBP", "vif"]
    if not sbp_vif.empty and not np.isnan(sbp_vif.values[0]) and sbp_vif.values[0] > 10:
        log.warning("SBP VIF=%.2f > 10 — LR yorumlanabilirliği olumsuz etkilenebilir!", sbp_vif.values[0])
    else:
        log.info("SBP VIF=%.2f — kabul edilebilir sınırda.", sbp_vif.values[0] if not sbp_vif.empty else float("nan"))

    # 4. 18-feature baseline modelleri yükle
    log.info("18-feature baseline modelleri yükleniyor...")
    models_dir = BASE / "backend" / "artifacts" / "models"

    results: dict = {}

    for model_key, train_fn in [("xgboost", train_xgb), ("random_forest", None)]:
        # Baseline (18-feature)
        pkl_18 = models_dir / f"snapshot_{model_key}.pkl"
        with open(pkl_18, "rb") as f:
            model_18 = pickle.load(f)

        # Mevcut 18-feature X_test
        df_base = pd.read_csv(CSV_PATH)
        splits = json.loads(SPLITS_PATH.read_text())
        test_ids = set(splits["test_patients"])
        df_test_base = df_base[df_base["Patient_ID"].isin(test_ids)].copy()
        X_test_18 = df_test_base[FEATURE_ORDER_18].values.astype(np.float32)
        y_test_18 = df_test_base["HorizonLabel"].values.astype(int)

        val_ids = set(splits["val_patients"])
        df_val_base = df_base[df_base["Patient_ID"].isin(val_ids)].copy()
        X_val_18 = df_val_base[FEATURE_ORDER_18].values.astype(np.float32)
        y_val_18 = df_val_base["HorizonLabel"].values.astype(int)

        prob_val_18 = model_18.predict_proba(X_val_18)[:, 1]
        prob_test_18 = model_18.predict_proba(X_test_18)[:, 1]
        thresh_18 = threshold_at_spec(y_val_18, prob_val_18)
        metrics_18 = eval_metrics(y_test_18, prob_test_18, thresh_18)

        # 21-feature yeniden eğitim
        log.info("21-feature %s eğitiliyor...", model_key)
        if model_key == "xgboost":
            model_21 = train_xgb(X_train, y_train, X_val, y_val)
        else:
            model_21 = train_rf(X_train, y_train)

        prob_val_21 = model_21.predict_proba(X_val)[:, 1]
        prob_test_21 = model_21.predict_proba(X_test)[:, 1]
        thresh_21 = threshold_at_spec(y_val, prob_val_21)
        metrics_21 = eval_metrics(y_test, prob_test_21, thresh_21)

        results[model_key] = {
            "18_feature": metrics_18,
            "21_feature": metrics_21,
            "delta_auroc": round(metrics_21["auroc"] - metrics_18["auroc"], 6),
            "delta_auprc": round(metrics_21["auprc"] - metrics_18["auprc"], 6),
            "delta_f1": round(metrics_21["f1"] - metrics_18["f1"], 6),
        }

        log.info(
            "[%s] 18f → 21f: AUROC %.4f→%.4f Δ%+.4f | AUPRC %.4f→%.4f Δ%+.4f | F1 %.4f→%.4f Δ%+.4f",
            model_key,
            metrics_18["auroc"], metrics_21["auroc"], results[model_key]["delta_auroc"],
            metrics_18["auprc"], metrics_21["auprc"], results[model_key]["delta_auprc"],
            metrics_18["f1"], metrics_21["f1"], results[model_key]["delta_f1"],
        )

        # VIF tablosunu sonuçlara ekle
        results[model_key]["vif_table"] = vif_df.to_dict(orient="records")

        # SHAP (yalnızca XGBoost için)
        if model_key == "xgboost":
            compute_shap_bar(
                model_21, X_test, FEATURE_ORDER_21,
                FIG_DIR / "feature_importance_expanded.png",
            )

    # JSON kaydet
    out_path = OUT_DIR / "feature_expansion_metrics.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    log.info("Sonuçlar kaydedildi: %s", out_path)


# ---------------------------------------------------------------------------
# Giriş noktası
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_expansion()
    log.info("Katman 2 tamamlandı.")
