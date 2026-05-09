"""Katman 5 — Özet Script.

4 ayrı JSON çıktısını (threshold, feature expansion, temporal, ensemble) okuyarak
tek bir karşılaştırma tablosu ve bar chart üretir. Faz 7 global SHAP çıktısı ile
Katman 2 bağlantısını otomatik kontrol eder.

Kullanım:
    python 05_summary.py
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
OUT_DIR = BASE / "adim_7_5_2026-05-10" / "ciktilar"
FIG_DIR = BASE / "adim_7_5_2026-05-10" / "grafik_diagramlar"
FAZ7_SHAP_PATH = BASE / "adim_7_2026-05-09" / "ciktilar" / "shap_summary_xgboost.json"

OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Yeni featurelar (Faz 7 SHAP bağlantı kontrolü için)
NEW_FEATURES_K2 = {"SBP", "miss_Lactate", "miss_FiO2"}


# ---------------------------------------------------------------------------
# JSON yükleme yardımcısı
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> dict | None:
    """JSON dosyasını güvenli biçimde yükler.

    Args:
        path: Yüklenecek JSON dosya yolu.

    Returns:
        Yüklenen sözlük veya dosya yoksa None.
    """
    if not path.exists():
        log.warning("Dosya bulunamadı, atlanıyor: %s", path)
        return None
    return json.loads(path.read_text())


# ---------------------------------------------------------------------------
# Özet tablo oluşturma
# ---------------------------------------------------------------------------

def build_summary_table(
    threshold_data: dict | None,
    feature_data: dict | None,
    temporal_data: dict | None,
    ensemble_data: dict | None,
) -> pd.DataFrame:
    """Tüm katman sonuçlarından birleşik karşılaştırma tablosu oluşturur.

    Her katman için (baseline, en iyi strateji) çifti alınır; AUROC, AUPRC
    ve F1 sütunları ile tek DataFrame oluşturulur.

    Args:
        threshold_data: Katman 1 JSON verisi.
        feature_data: Katman 2 JSON verisi.
        temporal_data: Katman 3 JSON verisi.
        ensemble_data: Katman 4 JSON verisi.

    Returns:
        Karşılaştırma satırlarını içeren DataFrame.
    """
    rows: list[dict] = []

    # --- Katman 1: Eşik Analizi ---
    if threshold_data:
        # XGBoost referans modeli üzerinden 3 stratejiyi al
        xgb_thresh = threshold_data.get("xgboost", {})
        if xgb_thresh:
            baseline = xgb_thresh.get("spec_085", {})
            f1_max = xgb_thresh.get("f1_max", {})
            youden = xgb_thresh.get("youden", {})
            rows.append({
                "Katman": "K1: Eşik",
                "Yapılandırma": "XGB Spec=0.85 (baseline)",
                "AUROC": baseline.get("auroc", float("nan")),
                "AUPRC": baseline.get("auprc", float("nan")),
                "F1": baseline.get("f1", float("nan")),
                "F1 95% CI": f"[{baseline.get('f1_ci_lo', float('nan')):.3f}–{baseline.get('f1_ci_hi', float('nan')):.3f}]",
                "Not": f"FN={baseline.get('fn', '?')} FP={baseline.get('fp', '?')}",
            })
            rows.append({
                "Katman": "K1: Eşik",
                "Yapılandırma": "XGB F1-max",
                "AUROC": f1_max.get("auroc", float("nan")),
                "AUPRC": f1_max.get("auprc", float("nan")),
                "F1": f1_max.get("f1", float("nan")),
                "F1 95% CI": f"[{f1_max.get('f1_ci_lo', float('nan')):.3f}–{f1_max.get('f1_ci_hi', float('nan')):.3f}]",
                "Not": f"FN={f1_max.get('fn', '?')} FP={f1_max.get('fp', '?')}",
            })
            rows.append({
                "Katman": "K1: Eşik",
                "Yapılandırma": "XGB Youden",
                "AUROC": youden.get("auroc", float("nan")),
                "AUPRC": youden.get("auprc", float("nan")),
                "F1": youden.get("f1", float("nan")),
                "F1 95% CI": f"[{youden.get('f1_ci_lo', float('nan')):.3f}–{youden.get('f1_ci_hi', float('nan')):.3f}]",
                "Not": f"FN={youden.get('fn', '?')} FP={youden.get('fp', '?')}",
            })

    # --- Katman 2: Feature Genişletme ---
    if feature_data:
        for model_key in ["xgboost", "random_forest"]:
            m = feature_data.get(model_key, {})
            if not m:
                continue
            base_18 = m.get("18_feature", {})
            best_21 = m.get("21_feature", {})
            rows.append({
                "Katman": "K2: Feature Genişletme",
                "Yapılandırma": f"{model_key} 18-feature",
                "AUROC": base_18.get("auroc", float("nan")),
                "AUPRC": base_18.get("auprc", float("nan")),
                "F1": base_18.get("f1", float("nan")),
                "F1 95% CI": "—",
                "Not": "baseline",
            })
            rows.append({
                "Katman": "K2: Feature Genişletme",
                "Yapılandırma": f"{model_key} 21-feature (+SBP+miss)",
                "AUROC": best_21.get("auroc", float("nan")),
                "AUPRC": best_21.get("auprc", float("nan")),
                "F1": best_21.get("f1", float("nan")),
                "F1 95% CI": "—",
                "Not": f"ΔAUROC={m.get('delta_auroc', '?'):+.4f} ΔF1={m.get('delta_f1', '?'):+.4f}",
            })

    # --- Katman 3: Temporal Slope ---
    if temporal_data:
        xgb = temporal_data.get("xgboost", {})
        base_18 = xgb.get("18_feature", {})
        best_24 = xgb.get("24_feature", {})
        rows.append({
            "Katman": "K3: Temporal Slope",
            "Yapılandırma": "XGB 18-feature",
            "AUROC": base_18.get("auroc", float("nan")),
            "AUPRC": base_18.get("auprc", float("nan")),
            "F1": base_18.get("f1", float("nan")),
            "F1 95% CI": "—",
            "Not": "baseline",
        })
        rows.append({
            "Katman": "K3: Temporal Slope",
            "Yapılandırma": "XGB 24-feature (+slope+std)",
            "AUROC": best_24.get("auroc", float("nan")),
            "AUPRC": best_24.get("auprc", float("nan")),
            "F1": best_24.get("f1", float("nan")),
            "F1 95% CI": "—",
            "Not": f"ΔAUROC={xgb.get('delta_auroc', '?'):+.4f} ΔF1={xgb.get('delta_f1', '?'):+.4f}",
        })

    # --- Katman 4: Ensemble ---
    if ensemble_data:
        for strat in ["gru_baseline", "avg", "weighted", "rank_based"]:
            m = ensemble_data.get(strat, {})
            if not isinstance(m, dict):
                continue
            rows.append({
                "Katman": "K4: Ensemble",
                "Yapılandırma": f"DL {strat}",
                "AUROC": m.get("auroc", float("nan")),
                "AUPRC": m.get("auprc", float("nan")),
                "F1": m.get("f1", float("nan")),
                "F1 95% CI": "—",
                "Not": f"Sens={m.get('sens', float('nan')):.3f} Spec={m.get('spec', float('nan')):.3f}",
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Faz 7 SHAP bağlantı kontrolü
# ---------------------------------------------------------------------------

def check_faz7_shap_link(new_features: set[str]) -> dict:
    """Faz 7 global SHAP sıralamasında yeni featureların varlığını kontrol eder.

    Katman 2'de eklenen featurelar Faz 7 SHAP top-5'te yer alıyorsa,
    Katman 2 bulgusu Faz 7'yi doğrular; yoksa model bu bilgiyi zaten başka
    featurelardan çıkarıyor demektir (her iki sonuç da anlamlıdır).

    Args:
        new_features: Kontrol edilecek feature ismi seti.

    Returns:
        Kontrol sonucunu ve yorumunu içeren sözlük.
    """
    shap_data = _load_json(FAZ7_SHAP_PATH)
    if shap_data is None:
        return {"status": "faz7_shap_bulunamadi", "detail": str(FAZ7_SHAP_PATH)}

    top5_features = {entry["feature"] for entry in shap_data[:5]}
    found = new_features & top5_features
    missing = new_features - top5_features

    if found:
        interpretation = (
            f"Faz 7 SHAP top-5'te bulunanlar: {found}. "
            "Katman 2 bulgusu Faz 7'yi doğruluyor — model bu featureları kullanmaya hazır."
        )
    else:
        interpretation = (
            f"Faz 7 SHAP top-5'te {new_features} yok (bulunan: {top5_features}). "
            "Model bu bilgiyi zaten mevcut featurelardan çıkarıyor tezi güçleniyor."
        )

    log.info("Faz 7 SHAP bağlantı: %s", interpretation)
    return {
        "top5_faz7": list(top5_features),
        "new_features_checked": list(new_features),
        "found_in_top5": list(found),
        "not_in_top5": list(missing),
        "interpretation": interpretation,
    }


# ---------------------------------------------------------------------------
# Grafik: özet bar chart
# ---------------------------------------------------------------------------

def plot_summary(df: pd.DataFrame) -> None:
    """Katman bazlı AUROC, AUPRC ve F1 bar chart üretir.

    Args:
        df: Özet tablo DataFrame'i.
    """
    metrics = ["AUROC", "AUPRC", "F1"]
    katmanlar = df["Katman"].unique()
    n_katman = len(katmanlar)

    fig, axes = plt.subplots(1, len(metrics), figsize=(16, 6))

    colors_by_katman = {
        "K1: Eşik": "tab:blue",
        "K2: Feature Genişletme": "tab:orange",
        "K3: Temporal Slope": "tab:green",
        "K4: Ensemble": "tab:red",
    }

    for ax, metric in zip(axes, metrics):
        labels = df["Yapılandırma"].tolist()
        values = pd.to_numeric(df[metric], errors="coerce").tolist()
        colors = [colors_by_katman.get(k, "gray") for k in df["Katman"]]

        x = np.arange(len(labels))
        bars = ax.bar(x, values, color=colors, alpha=0.85)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel(metric)
        ax.set_title(metric)

        # Değer etiketleri
        for bar, val in zip(bars, values):
            if not np.isnan(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.002,
                    f"{val:.3f}",
                    ha="center", va="bottom", fontsize=6,
                )

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=c, label=k) for k, c in colors_by_katman.items()
    ]
    fig.legend(handles=legend_elements, loc="upper center", ncol=4, fontsize=9)
    fig.suptitle("adim_7_5 — Tüm Katmanlar Özet Karşılaştırması", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig_path = FIG_DIR / "summary_comparison.png"
    fig.savefig(fig_path)
    plt.close(fig)
    log.info("Özet grafik kaydedildi: %s", fig_path)


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def run_summary() -> None:
    """Özet tabloyu ve grafiği oluşturur, Faz 7 bağlantısını kontrol eder."""
    threshold_data = _load_json(OUT_DIR / "threshold_comparison.json")
    feature_data = _load_json(OUT_DIR / "feature_expansion_metrics.json")
    temporal_data = _load_json(OUT_DIR / "temporal_metrics.json")
    ensemble_data = _load_json(OUT_DIR / "ensemble_metrics.json")

    df = build_summary_table(threshold_data, feature_data, temporal_data, ensemble_data)

    if df.empty:
        log.error("Özet tablo boş — lütfen önce diğer 4 scripti çalıştırın.")
        return

    # CSV kaydet
    csv_path = OUT_DIR / "adim75_summary_table.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    log.info("Özet CSV kaydedildi: %s", csv_path)
    log.info("\n%s", df.to_string(index=False))

    # Grafik
    plot_summary(df)

    # Faz 7 SHAP bağlantı kontrolü
    shap_link = check_faz7_shap_link(NEW_FEATURES_K2)
    link_path = OUT_DIR / "faz7_shap_link_check.json"
    link_path.write_text(json.dumps(shap_link, indent=2, ensure_ascii=False))
    log.info("Faz 7 bağlantı kontrolü kaydedildi: %s", link_path)

    # Konsolda özet çıktı
    log.info("=" * 60)
    log.info("FAZ 7 → FAZ 7.5 BAĞLANTI KONTROLÜ")
    log.info("=" * 60)
    log.info(shap_link.get("interpretation", "—"))


# ---------------------------------------------------------------------------
# Giriş noktası
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_summary()
    log.info("Katman 5 tamamlandı.")
