#!/usr/bin/env python3
"""Metodoloji ablation: sepsis-early-detection vs sepsis-son fark analizi.

Deneyler ayni frozen hasta split uzerinde (veya bilincli row-split) calisir;
her senaryo test AUROC/AUPRC/F1 raporlar.

Kullanim:
    cd sepsis-son/test/methodology_replication/kod
    python run_ablation.py
    python run_ablation.py --max-train-patients 2000 --xgb-trials 5
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Yerel modul
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import build_feature_matrix, preprocess_wide_theirs

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parents[1] / "ciktilar"
FIG_DIR = Path(__file__).resolve().parents[1] / "grafik_diagramlar"

# early-detection metadata referans (validation seti)
REF_EARLY = {
    "xgboost": {"auroc": 0.9583, "auprc": 0.6508, "source": "metadata v3 val"},
    "random_forest": {"auroc": 0.9723, "auprc": 0.6073, "source": "metadata v3 val"},
}

OURS_H6_REF = {
    "xgboost": {"auroc": 0.826, "auprc": 0.177, "source": "Faz 4.6 test"},
    "random_forest": {"auroc": 0.815, "auprc": 0.155, "source": "Faz 4.6 test"},
}


@dataclass
class ScenarioConfig:
    """Tek ablation senaryosu tanimi."""

    id: str
    description: str
    label_col: str
    feature_mode: str
    smote_strategy: float | None  # None = SMOTE yok
    split_mode: str  # 'patient_frozen' | 'row_random'
    include_patient_id: bool
    use_their_preprocess: bool
    optuna_row_cv: bool
    threshold: float


def load_splits() -> dict[str, set[str]]:
    """Frozen splits.json hasta kimliklerini yukler."""
    path = ROOT / "adim_3_2026-05-07" / "ciktilar" / "splits.json"
    data = json.loads(path.read_text())
    return {
        "train": set(data["train_patients"]),
        "val": set(data["val_patients"]),
        "test": set(data["test_patients"]),
    }


def load_raw_dataset() -> pd.DataFrame:
    """Kaggle Dataset.csv yukler (early-detection ile ayni kaynak)."""
    csv_path = ROOT.parent / "src" / "data" / "sepsis_kaggle" / "Dataset.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset.csv bulunamadi: {csv_path}")
    log.info("Ham veri yukleniyor: %s", csv_path)
    df = pd.read_csv(csv_path)
    df["Patient_ID"] = df["Patient_ID"].astype(str)
    return df


def load_processed_dataset() -> pd.DataFrame:
    """Faz 3 processed_setAB.csv yukler."""
    csv_path = ROOT / "data" / "processed" / "processed_setAB.csv"
    df = pd.read_csv(csv_path)
    df["Patient_ID"] = df["Patient_ID"].astype(str)
    return df


def load_base_dataframe(use_raw_wide: bool) -> pd.DataFrame:
    """Senaryo icin temel DataFrame yukler.

    Frozen split ile uyum icin varsayilan processed_setAB kullanilir.
    Ham Dataset.csv farkli Patient_ID formatinda oldugundan split eslesmez.

    Args:
        use_raw_wide: True ise genis feature icin processed uzerinde genisletme yapilir.

    Returns:
        Birlestirilmis DataFrame.
    """
    return load_processed_dataset()


def subsample_patients(patient_ids: set[str], max_patients: int, seed: int) -> set[str]:
    """Egitim hastalarini sinirlar (hiz icin).

    Args:
        patient_ids: Egitim hasta kimlikleri.
        max_patients: Max hasta sayisi (0 = hepsi).
        seed: Rastgele tohum.

    Returns:
        Alt küme hasta kimlikleri.
    """
    if max_patients <= 0 or len(patient_ids) <= max_patients:
        return patient_ids
    rng = np.random.default_rng(seed)
    chosen = rng.choice(sorted(patient_ids), size=max_patients, replace=False)
    return set(chosen)


def apply_smote(
    X: np.ndarray,
    y: np.ndarray,
    strategy: float,
) -> tuple[np.ndarray, np.ndarray]:
    """SMOTE ile egitim setini dengeler.

    Args:
        X: Ozellik matrisi.
        y: Etiketler.
        strategy: SMOTE sampling_strategy (1.0 = tam 1:1).

    Returns:
        (X_res, y_res)
    """
    smote = SMOTE(sampling_strategy=strategy, random_state=42)
    return smote.fit_resample(X, y)


def train_xgb_simple(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[XGBClassifier, dict]:
    """scale_pos_weight ile sabit XGB egitir (bizim Faz 4 tarzi).

    Args:
        X_train: Egitim X.
        y_train: Egitim y.
        X_val: Val X (log icin).
        y_val: Val y.

    Returns:
        (model, params)
    """
    spw = float((y_train == 0).sum()) / max(float((y_train == 1).sum()), 1.0)
    params = {
        "max_depth": 4,
        "learning_rate": 0.05,
        "n_estimators": 200,
        "scale_pos_weight": spw,
        "eval_metric": "logloss",
        "verbosity": 0,
        "random_state": 42,
    }
    model = XGBClassifier(**params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model, params


def train_xgb_theirs_optuna(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int,
) -> tuple[XGBClassifier, dict]:
    """early-detection tarzi: SMOTE sonrasi satir CV + F1 Optuna.

    Args:
        X_train: SMOTE uygulanmis egitim X.
        y_train: SMOTE uygulanmis egitim y.
        n_trials: Optuna trial sayisi.

    Returns:
        (model, best_params)
    """

    def objective(trial: optuna.Trial) -> float:
        """Satir-bazli CV F1 ortalamasini dondurur."""
        param = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        }
        pipe = ImbPipeline([
            ("scaler", StandardScaler()),
            ("xgb", XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=-1, **param)),
        ])
        cv = cross_validate(pipe, X_train, y_train, cv=3, scoring="f1", n_jobs=-1)
        return float(cv["test_score"].mean())

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    pipe = ImbPipeline([
        ("scaler", StandardScaler()),
        ("xgb", XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=-1, **best)),
    ])
    pipe.fit(X_train, y_train)
    return pipe, best


def evaluate_model(
    model,
    X: np.ndarray,
    y: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """AUROC, AUPRC, F1 hesaplar.

    Args:
        model: Egitilmis model veya pipeline.
        X: Ozellikler.
        y: Gercek etiketler.
        threshold: Siniflandirma esigi.

    Returns:
        Metrik sozlugu.
    """
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X)[:, 1]
    else:
        prob = model.decision_function(X)
        prob = (prob - prob.min()) / (prob.max() - prob.min() + 1e-9)

    pred = (prob >= threshold).astype(int)
    return {
        "auroc": float(roc_auc_score(y, prob)),
        "auprc": float(average_precision_score(y, prob)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "pos_rate": float(y.mean()),
        "n_samples": int(len(y)),
    }


def prepare_frames(
    cfg: ScenarioConfig,
    splits: dict[str, set[str]],
    max_train_patients: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Senaryo icin train/val/test DataFrame'leri hazirlar.

    Args:
        cfg: Senaryo yapilandirmasi.
        splits: Hasta split sozlugu.
        max_train_patients: Egitim hasta limiti.
        seed: Tohum.

    Returns:
        (df_train, df_val, df_test)
    """
    if cfg.use_their_preprocess:
        df = load_base_dataframe(use_raw_wide=True)
    else:
        df = load_processed_dataset()

    df["Patient_ID"] = df["Patient_ID"].astype(str)

    if cfg.split_mode == "row_random":
        train_df, temp = train_test_split(df, test_size=0.3, random_state=seed, stratify=df[cfg.label_col])
        val_df, test_df = train_test_split(temp, test_size=0.5, random_state=seed, stratify=temp[cfg.label_col])
        return train_df, val_df, test_df

    train_ids = subsample_patients(splits["train"], max_train_patients, seed)
    train_df = df[df["Patient_ID"].isin(train_ids)].copy()
    val_df = df[df["Patient_ID"].isin(splits["val"])].copy()
    test_df = df[df["Patient_ID"].isin(splits["test"])].copy()
    return train_df, val_df, test_df


def run_scenario(
    cfg: ScenarioConfig,
    splits: dict[str, set[str]],
    max_train_patients: int,
    xgb_trials: int,
    seed: int,
) -> dict:
    """Tek senaryoyu calistirir ve metrikleri dondurur.

    Args:
        cfg: Senaryo tanimi.
        splits: Hasta split.
        max_train_patients: Egitim limiti.
        xgb_trials: Optuna trial (theirs modu).
        seed: Tohum.

    Returns:
        Sonuc sozlugu.
    """
    t0 = time.time()
    train_df, val_df, test_df = prepare_frames(cfg, splits, max_train_patients, seed)

    X_train, y_train = build_feature_matrix(
        train_df, cfg.label_col, cfg.feature_mode, cfg.include_patient_id
    )
    X_val, y_val = build_feature_matrix(
        val_df, cfg.label_col, cfg.feature_mode, cfg.include_patient_id
    )
    X_test, y_test = build_feature_matrix(
        test_df, cfg.label_col, cfg.feature_mode, cfg.include_patient_id
    )

    n_features = X_train.shape[1]
    X_tr = X_train.values.astype(np.float32)
    y_tr = y_train.values.astype(int)
    X_va = X_val.values.astype(np.float32)
    y_va = y_val.values.astype(int)
    X_te = X_test.values.astype(np.float32)
    y_te = y_test.values.astype(int)

    if cfg.smote_strategy is not None:
        log.info("  SMOTE strategy=%.2f (once: %d satir)", cfg.smote_strategy, len(y_tr))
        X_tr, y_tr = apply_smote(X_tr, y_tr, cfg.smote_strategy)
        log.info("  SMOTE sonrasi: %d satir", len(y_tr))

    if cfg.optuna_row_cv:
        model, params = train_xgb_theirs_optuna(X_tr, y_tr, n_trials=xgb_trials)
    else:
        model, params = train_xgb_simple(X_tr, y_tr, X_va, y_va)

    val_metrics = evaluate_model(model, X_va, y_va, cfg.threshold)
    test_metrics = evaluate_model(model, X_te, y_te, cfg.threshold)

    elapsed = time.time() - t0
    return {
        "scenario": asdict(cfg),
        "n_features": n_features,
        "n_train_rows": len(y_tr),
        "n_val_rows": len(y_va),
        "n_test_rows": len(y_te),
        "params": params if isinstance(params, dict) else str(params),
        "val": val_metrics,
        "test": test_metrics,
        "elapsed_sec": round(elapsed, 1),
    }


def build_scenarios() -> list[ScenarioConfig]:
    """Tum ablation senaryolarini dondurur."""
    return [
        ScenarioConfig(
            id="S0_ours_h6",
            description="Bizim protokol: h=6, 18 feature, SMOTE yok, hasta split",
            label_col="HorizonLabel",
            feature_mode="ours18",
            smote_strategy=None,
            split_mode="patient_frozen",
            include_patient_id=False,
            use_their_preprocess=False,
            optuna_row_cv=False,
            threshold=0.5,
        ),
        ScenarioConfig(
            id="S1_theirs_h0_full",
            description="early-detection benzeri: h=0, genis feature, SMOTE 1:1, satir CV Optuna",
            label_col="SepsisLabel",
            feature_mode="wide_theirs",
            smote_strategy=1.0,
            split_mode="patient_frozen",
            include_patient_id=True,
            use_their_preprocess=True,
            optuna_row_cv=True,
            threshold=0.5,
        ),
        ScenarioConfig(
            id="S2_h0_only",
            description="Sadece etiket farki: h=0, 18 feature, bizim egitim",
            label_col="SepsisLabel",
            feature_mode="ours18",
            smote_strategy=None,
            split_mode="patient_frozen",
            include_patient_id=False,
            use_their_preprocess=False,
            optuna_row_cv=False,
            threshold=0.5,
        ),
        ScenarioConfig(
            id="S3_wide_no_smote",
            description="Genis feature, SMOTE yok, h=0",
            label_col="SepsisLabel",
            feature_mode="wide_theirs",
            smote_strategy=None,
            split_mode="patient_frozen",
            include_patient_id=True,
            use_their_preprocess=True,
            optuna_row_cv=False,
            threshold=0.5,
        ),
        ScenarioConfig(
            id="S4_smote_h6",
            description="SMOTE 1:1 + h=6 (erken teshis + onlarin dengeleme)",
            label_col="HorizonLabel",
            feature_mode="ours18",
            smote_strategy=1.0,
            split_mode="patient_frozen",
            include_patient_id=False,
            use_their_preprocess=False,
            optuna_row_cv=False,
            threshold=0.5,
        ),
        ScenarioConfig(
            id="S5_patient_id_leak",
            description="Patient_ID feature (sizinti testi), h=0, 18 feature",
            label_col="SepsisLabel",
            feature_mode="ours18",
            smote_strategy=None,
            split_mode="patient_frozen",
            include_patient_id=True,
            use_their_preprocess=False,
            optuna_row_cv=False,
            threshold=0.5,
        ),
        ScenarioConfig(
            id="S6_row_split_leak",
            description="Satir-bazli split (hasta sizintisi), h=6",
            label_col="HorizonLabel",
            feature_mode="ours18",
            smote_strategy=None,
            split_mode="row_random",
            include_patient_id=False,
            use_their_preprocess=False,
            optuna_row_cv=False,
            threshold=0.5,
        ),
        ScenarioConfig(
            id="S7_theirs_no_optuna",
            description="Genis feature + SMOTE 1:1 + h=0, Optuna yok (sabit XGB)",
            label_col="SepsisLabel",
            feature_mode="wide_theirs",
            smote_strategy=1.0,
            split_mode="patient_frozen",
            include_patient_id=True,
            use_their_preprocess=True,
            optuna_row_cv=False,
            threshold=0.5,
        ),
    ]


def save_comparison_chart(results: list[dict], fig_path: Path) -> None:
    """Test AUROC bar chart kaydeder."""
    ids = [r["scenario"]["id"] for r in results]
    test_auroc = [r["test"]["auroc"] for r in results]
    val_auroc = [r["val"]["auroc"] for r in results]

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(ids))
    w = 0.35
    ax.bar(x - w / 2, val_auroc, w, label="Validation AUROC", color="#1f77b4")
    ax.bar(x + w / 2, test_auroc, w, label="Test AUROC", color="#ff7f0e")
    ax.axhline(REF_EARLY["xgboost"]["auroc"], color="red", ls="--", alpha=0.7,
               label=f"early-det XGB ref (val)={REF_EARLY['xgboost']['auroc']:.3f}")
    ax.axhline(OURS_H6_REF["xgboost"]["auroc"], color="green", ls="--", alpha=0.7,
               label=f"bizim XGB ref (test)={OURS_H6_REF['xgboost']['auroc']:.3f}")
    ax.set_xticks(x)
    ax.set_xticklabels(ids, rotation=35, ha="right")
    ax.set_ylabel("AUROC")
    ax.set_title("Metodoloji Ablation — XGBoost AUROC")
    ax.legend(fontsize=8)
    ax.set_ylim(0.7, 1.0)
    plt.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=150)
    plt.close()


def write_report(results: list[dict], out_path: Path) -> None:
    """Markdown rapor yazar."""
    lines = [
        "# Metodoloji Ablation Raporu",
        "",
        "Amaç: sepsis-early-detection ile skor farkinin hangi bilesenden kaynaklandigini izole etmek.",
        "",
        "## Referans degerler",
        "",
        f"- early-detection XGB (val): AUROC **{REF_EARLY['xgboost']['auroc']:.3f}**",
        f"- sepsis-son h=6 XGB (test, Faz 4.6): AUROC **{OURS_H6_REF['xgboost']['auroc']:.3f}**",
        "",
        "## Sonuclar (XGBoost)",
        "",
        "| Senaryo | Aciklama | n_feat | val AUROC | test AUROC | test AUPRC | test F1 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in results:
        s = r["scenario"]
        lines.append(
            f"| {s['id']} | {s['description'][:50]}... | {r['n_features']} | "
            f"{r['val']['auroc']:.4f} | {r['test']['auroc']:.4f} | "
            f"{r['test']['auprc']:.4f} | {r['test']['f1']:.4f} |"
        )

    lines.extend([
        "",
        "## Yorum",
        "",
        "- **S0 vs S2**: Horizon (h=6) vs anlik (h=0) etiket farki",
        "- **S1 vs S3**: SMOTE + Optuna + genis feature etkisi",
        "- **S5**: Patient_ID sizintisi",
        "- **S6**: Satir-bazli split sizintisi",
        "",
        "Tam early-detection AUROC'suna ulasmak icin genelde S1 veya S6 kombinasyonu gerekir;",
        "hasta-bazli h=6 protokolunda (S0) daha dusuk ama klinik olarak gercekci metrikler beklenir.",
        "",
    ])
    out_path.write_text("\n".join(lines))


def main() -> None:
    """Tum ablation senaryolarini calistirir."""
    parser = argparse.ArgumentParser(description="Metodoloji ablation deneyleri")
    parser.add_argument("--max-train-patients", type=int, default=2500,
                        help="Egitim hasta limiti (0=tam train)")
    parser.add_argument("--xgb-trials", type=int, default=8,
                        help="S1 icin Optuna trial sayisi")
    parser.add_argument("--scenarios", type=str, default="all",
                        help="Virgulle ayrilmis senaryo id veya 'all'")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    splits = load_splits()
    all_scenarios = build_scenarios()
    if args.scenarios != "all":
        wanted = set(args.scenarios.split(","))
        all_scenarios = [s for s in all_scenarios if s.id in wanted]

    results: list[dict] = []
    for cfg in all_scenarios:
        log.info("=== %s: %s ===", cfg.id, cfg.description)
        try:
            res = run_scenario(cfg, splits, args.max_train_patients, args.xgb_trials, args.seed)
            results.append(res)
            log.info(
                "  val_AUROC=%.4f test_AUROC=%.4f test_AUPRC=%.4f (%.0fs)",
                res["val"]["auroc"], res["test"]["auroc"], res["test"]["auprc"], res["elapsed_sec"],
            )
        except Exception as exc:
            log.error("  HATA %s: %s", cfg.id, exc)
            results.append({"scenario": asdict(cfg), "error": str(exc)})

    payload = {
        "config": {
            "max_train_patients": args.max_train_patients,
            "xgb_trials": args.xgb_trials,
            "seed": args.seed,
        },
        "references": {"early_detection": REF_EARLY, "ours_h6": OURS_H6_REF},
        "results": results,
    }
    (OUT_DIR / "ablation_results.json").write_text(json.dumps(payload, indent=2))
    save_comparison_chart([r for r in results if "test" in r], FIG_DIR / "ablation_auroc.png")
    write_report([r for r in results if "test" in r], Path(__file__).resolve().parents[1] / "rapor.md")
    log.info("Tamamlandi: %s", OUT_DIR / "ablation_results.json")


if __name__ == "__main__":
    main()
