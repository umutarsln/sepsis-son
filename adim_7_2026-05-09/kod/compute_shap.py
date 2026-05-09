"""Adim 7 — SHAP global onem siralamasi.

XGB ve RF icin TreeExplainer; LR icin LinearExplainer + Independent masker
kullanarak 3 ML modelin global SHAP degerlerini hesaplar.
Tum test seti uzerinde batch=500 ile bellek verimli hesaplama yapilir.

Kullanim:
    python compute_shap.py
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

mpl.rcParams.update(
    {
        "font.size": 11,
        "font.family": "DejaVu Sans",
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 10,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

FEATURE_ORDER = [
    "HR", "O2Sat", "Temp", "MAP", "Resp",
    "BUN", "Chloride", "Creatinine", "Glucose", "Hct", "Hgb",
    "WBC", "Platelets",
    "Age", "HospAdmTime", "ICULOS",
    "Gender_0", "Gender_1",
]

BASE = Path(__file__).resolve().parents[2]
MODELS_DIR = BASE / "backend" / "artifacts" / "models"
SPLITS_PATH = BASE / "adim_3_2026-05-07" / "ciktilar" / "splits.json"
PROCESSED_CSV = BASE / "data" / "processed" / "processed_setAB.csv"
OUT_DIR = BASE / "adim_7_2026-05-09" / "ciktilar"
FIG_DIR = BASE / "adim_7_2026-05-09" / "grafik_diagramlar"
ARTIFACT_DIR = BASE / "backend" / "artifacts" / "results" / "explainability"

TREE_MODELS = {
    "xgboost":  "snapshot_xgboost.pkl",
    "random_forest": "snapshot_random_forest.pkl",
}

# RF TreeExplainer tum test setinde cok yavastir; max ornek sayisi
# XGB hizli (ensemble path-dependent), RF yavas (marginal independence)
MAX_SAMPLES: dict[str, int] = {
    "xgboost":            232788,  # tum test seti (hizli)
    "random_forest":      500,     # RF cok yavas — 500 ornek global onem icin yeterli
    "logistic_regression": 232788,
}
LINEAR_MODELS = {
    "logistic_regression": "snapshot_logistic_regression.pkl",
}
DISPLAY = {
    "xgboost":            "XGBoost",
    "random_forest":      "Rastgele Orman",
    "logistic_regression": "Lojistik Reg.",
}


def load_flat_data(
    processed_csv: Path,
    splits_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """processed_setAB.csv'den train/test hasta bazli duz feature matrisi uretir.

    Args:
        processed_csv: Islenmiş CSV dosyasi yolu.
        splits_path: splits.json yolu.

    Returns:
        (X_train, y_train, X_test, y_test) numpy dizileri.
    """
    df = pd.read_csv(processed_csv)
    splits = json.loads(splits_path.read_text())
    train_ids = set(splits.get("train_patients", splits.get("train", [])))
    test_ids  = set(splits.get("test_patients",  splits.get("test",  [])))

    tr = df[df["Patient_ID"].isin(train_ids)]
    te = df[df["Patient_ID"].isin(test_ids)]

    X_tr = tr[FEATURE_ORDER].to_numpy(dtype=np.float32)
    y_tr = tr["HorizonLabel"].to_numpy(dtype=np.int32)
    X_te = te[FEATURE_ORDER].to_numpy(dtype=np.float32)
    y_te = te["HorizonLabel"].to_numpy(dtype=np.int32)

    log.info(
        "Veri: train=%d (pos=%.2f%%) test=%d (pos=%.2f%%)",
        len(X_tr), 100 * y_tr.mean(),
        len(X_te), 100 * y_te.mean(),
    )
    return X_tr, y_tr, X_te, y_te


def load_model(model_id: str, model_file: str) -> object:
    """pkl modelini yukler.

    Args:
        model_id: Model kimlik kodu.
        model_file: .pkl dosya adi.

    Returns:
        Yuklenmiş sklearn model nesnesi.
    """
    path = MODELS_DIR / model_file
    with open(path, "rb") as f:
        model = pickle.load(f)
    log.info("Model yuklendi: %s (%s)", model_id, path.name)
    return model


def batch_shap(
    explainer: shap.Explainer,
    X: np.ndarray,
    batch_size: int = 500,
) -> np.ndarray:
    """SHAP degerlerini batch olarak hesaplar (bellek verimliligi).

    Cok sinifli (list veya 3D ndarray) SHAP ciktilari icin pozitif sinifi alir.

    Args:
        explainer: SHAP aciklayici nesnesi.
        X: (N, F) giris matrisi.
        batch_size: Her batch boyutu.

    Returns:
        (N, F) SHAP degerleri matrisi — her zaman 2D.
    """
    parts = []
    for i in range(0, len(X), batch_size):
        chunk = X[i : i + batch_size]
        sv = explainer.shap_values(chunk)
        # XGBClassifier list of arrays → pozitif sinif (indeks 1)
        if isinstance(sv, list):
            sv = sv[1]
        # RF TreeExplainer 3D (N, F, n_classes) → pozitif sinif
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        parts.append(sv)
        log.info("  SHAP batch %d/%d tamamlandi", min(i + batch_size, len(X)), len(X))
    result = np.vstack(parts)
    return result


def validate_shap(sv: np.ndarray, model_id: str) -> None:
    """SHAP matrisini NaN ve sekil kontrolunden gecirir.

    Args:
        sv: (N, 18) SHAP degerleri.
        model_id: Model kimlik kodu.

    Raises:
        AssertionError: NaN veya yanlis sekil durumunda.
    """
    assert not np.isnan(sv).any(), f"{model_id} SHAP NaN iceriyor"
    assert sv.shape[1] == len(FEATURE_ORDER), (
        f"{model_id} SHAP sekli yanlis: {sv.shape[1]} != {len(FEATURE_ORDER)}"
    )
    log.info("%s SHAP dogrulandi: shape=%s, NaN=0", model_id, sv.shape)


def save_shap_summary_png(
    sv: np.ndarray,
    X_test: np.ndarray,
    model_id: str,
    fig_dir: Path,
) -> None:
    """SHAP summary (beeswarm) grafigini kaydeder.

    Args:
        sv: (N, 18) SHAP degerleri.
        X_test: (N, 18) test feature matrisi.
        model_id: Model kimlik kodu.
        fig_dir: PNG kayit dizini.
    """
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / f"shap_summary_{model_id}.png"

    # Buyuk veri: max 2000 ornek goster (hiz)
    n = min(2000, len(sv))
    idx = np.random.choice(len(sv), n, replace=False)

    plt.figure(figsize=(9, 6))
    shap.summary_plot(
        sv[idx],
        X_test[idx],
        feature_names=FEATURE_ORDER,
        show=False,
        plot_size=None,
        max_display=18,
    )
    plt.title(f"{DISPLAY.get(model_id, model_id)} — SHAP Global Feature Importance")
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()
    log.info("PNG kaydedildi: %s", fig_path.name)


def save_shap_json(
    sv: np.ndarray,
    model_id: str,
    out_dir: Path,
    artifact_dir: Path,
) -> list[dict]:
    """SHAP global top-18 ranking JSON'unu kaydeder.

    Args:
        sv: (N, 18) SHAP degerleri.
        model_id: Model kimlik kodu.
        out_dir: adim_7 cikti dizini.
        artifact_dir: backend artifact dizini.

    Returns:
        Ranking listesi (dict listesi).
    """
    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    ranking = [
        {
            "feature": FEATURE_ORDER[i],
            "mean_abs_shap": float(mean_abs[i]),
            "rank": int(r + 1),
        }
        for r, i in enumerate(order)
    ]
    fname = f"shap_summary_{model_id}.json"
    for d in [out_dir, artifact_dir]:
        d.mkdir(parents=True, exist_ok=True)
        (d / fname).write_text(json.dumps(ranking, indent=2))
    log.info("JSON kaydedildi: %s", fname)
    return ranking


def save_global_ranking_png(
    rankings: dict[str, list[dict]],
    fig_dir: Path,
) -> None:
    """3 modelin ortalama |SHAP| ile global feature ranking grafigini kaydeder.

    Args:
        rankings: model_id -> ranking listesi sozlugu.
        fig_dir: PNG kayit dizini.
    """
    feat_scores: dict[str, list[float]] = {f: [] for f in FEATURE_ORDER}
    for ranking in rankings.values():
        for row in ranking:
            feat_scores[row["feature"]].append(row["mean_abs_shap"])

    avg_scores = {f: np.mean(v) for f, v in feat_scores.items()}
    sorted_feats = sorted(avg_scores, key=avg_scores.get, reverse=True)
    values = [avg_scores[f] for f in sorted_feats]

    fig, ax = plt.subplots(figsize=(9, 7))
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(sorted_feats)))
    ax.barh(sorted_feats[::-1], values[::-1], color=colors[::-1], edgecolor="gray", linewidth=0.4)
    ax.set_xlabel("Ortalama |SHAP| (XGB + RF + LR)")
    ax.set_title("Global Feature Importance — 3 Model Ortalamasi")
    plt.tight_layout()
    plt.savefig(fig_dir / "feature_ranking_global.png")
    plt.close(fig)
    log.info("PNG kaydedildi: feature_ranking_global.png")


def main() -> None:
    """SHAP hesaplamalarini calistirir ve tum ciktilari kaydeder."""
    np.random.seed(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    X_train, _y_train, X_test, _y_test = load_flat_data(PROCESSED_CSV, SPLITS_PATH)

    rankings: dict[str, list[dict]] = {}

    # --- Tree modeller (XGB, RF) ---
    for model_id, model_file in TREE_MODELS.items():
        log.info("=== %s (TreeExplainer) ===", model_id)
        model = load_model(model_id, model_file)
        explainer = shap.TreeExplainer(model)
        max_n = MAX_SAMPLES.get(model_id, len(X_test))
        if max_n < len(X_test):
            idx = np.random.choice(len(X_test), max_n, replace=False)
            X_use = X_test[idx]
            log.info("%s: ornek sayisi sinirli (%d / %d)", model_id, max_n, len(X_test))
        else:
            X_use = X_test
        sv = batch_shap(explainer, X_use)
        validate_shap(sv, model_id)
        save_shap_summary_png(sv, X_use, model_id, FIG_DIR)
        rankings[model_id] = save_shap_json(sv, model_id, OUT_DIR, ARTIFACT_DIR)

    # --- Linear model (LR) ---
    for model_id, model_file in LINEAR_MODELS.items():
        log.info("=== %s (LinearExplainer + Independent masker) ===", model_id)
        model = load_model(model_id, model_file)
        # Independent masker: korelasyonlu saglik verisi icin SHAP dogruluğunu artirır
        masker = shap.maskers.Independent(X_train, max_samples=200)
        explainer = shap.LinearExplainer(model, masker=masker)
        sv = batch_shap(explainer, X_test)
        validate_shap(sv, model_id)
        save_shap_summary_png(sv, X_test, model_id, FIG_DIR)
        rankings[model_id] = save_shap_json(sv, model_id, OUT_DIR, ARTIFACT_DIR)

    # --- Global ranking ---
    save_global_ranking_png(rankings, FIG_DIR)
    log.info("=== compute_shap.py tamamlandi ===")


if __name__ == "__main__":
    main()
