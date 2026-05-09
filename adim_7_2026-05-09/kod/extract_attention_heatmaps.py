"""Adim 7 — BiGRU + Transformer attention heatmap uretici.

Faz 5/6'dan kaydedilen attention weight NPZ dosyalarindan ortalama
timestep agirlik bari grafigi ve attention_summary.json uretir.

Kullanim:
    python extract_attention_heatmaps.py
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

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

BASE = Path(__file__).resolve().parents[2]

ATTENTION_SOURCES = {
    "bigru_attn": {
        "npz":   BASE / "adim_5_2026-05-08" / "ciktilar" / "thorough" / "attention_weights_bigru.npz",
        "key":   "attn",
        "title": "BiGRU+Attention — CLS Attention Agirliklari (Test Pozitif Ornekler)",
        "png":   "attention_heatmap_bigru_24h.png",
        "label": "BiGRU Additive Attention",
    },
    "transformer": {
        "npz":   BASE / "adim_6_2026-05-09" / "ciktilar" / "transformer_attention_weights.npz",
        "key":   "attn",
        "title": "Temporal Transformer — CLS Attention Agirliklari (Test Pozitif Ornekler)",
        "png":   "attention_heatmap_transformer_24h.png",
        "label": "Transformer Multi-Head Attention (CLS)",
    },
}

FIG_DIR = BASE / "adim_7_2026-05-09" / "grafik_diagramlar"
OUT_DIR = BASE / "adim_7_2026-05-09" / "ciktilar"
ARTIFACT_DIR = BASE / "backend" / "artifacts" / "results" / "explainability"


def load_attention(npz_path: Path, key: str) -> np.ndarray:
    """NPZ dosyasindan attention agirliklarini yukler.

    Args:
        npz_path: .npz dosya yolu.
        key: NPZ icindeki array anahtari.

    Returns:
        (N, T) attention agirlik matrisi.
    """
    data = np.load(npz_path)
    attn = data[key]
    log.info("Attention yuklendi: shape=%s min=%.4f max=%.4f", attn.shape, attn.min(), attn.max())
    return attn.astype(np.float32)


def softmax_check(attn: np.ndarray, model_id: str) -> None:
    """Her satirin toplaminin 1'e yakin oldugunu dogrular.

    Args:
        attn: (N, T) attention matrisi.
        model_id: Model kimlik kodu.
    """
    row_sums = attn.sum(axis=1)
    mean_sum = float(row_sums.mean())
    log.info("%s attention satir toplamlari: mean=%.4f std=%.4f", model_id, mean_sum, row_sums.std())
    if abs(mean_sum - 1.0) > 0.1:
        log.warning(
            "%s attention sum=%.4f — softmax normalize edilmemis olabilir", model_id, mean_sum
        )
    else:
        log.info("%s attention softmax kontrol gecti (sum~1.0)", model_id)


def save_attention_bar(
    attn: np.ndarray,
    model_id: str,
    title: str,
    label: str,
    png_name: str,
    fig_dir: Path,
) -> dict:
    """Ortalama attention agirligi cubuk grafigini kaydeder.

    Args:
        attn: (N, T) attention matrisi.
        model_id: Model kimlik kodu.
        title: Grafik basligi.
        label: Y-eksen etiketi.
        png_name: Kayit dosya adi.
        fig_dir: PNG kayit dizini.

    Returns:
        {'mean': [...], 'iqr_lo': [...], 'iqr_hi': [...]} sozlugu.
    """
    T = attn.shape[1]
    hours = np.arange(1, T + 1)
    mean_attn = attn.mean(axis=0)
    q25 = np.percentile(attn, 25, axis=0)
    q75 = np.percentile(attn, 75, axis=0)

    top3 = np.argsort(mean_attn)[-3:][::-1]
    log.info("%s en yogun 3 saat: S%s", model_id, (top3 + 1).tolist())

    fig, ax = plt.subplots(figsize=(11, 4))
    norm = plt.Normalize(vmin=mean_attn.min(), vmax=mean_attn.max())
    colors = plt.cm.YlOrRd(norm(mean_attn))
    ax.bar(hours, mean_attn, color=colors, edgecolor="gray", linewidth=0.4, label="Ortalama")
    # IQR bant (gri, seffaf)
    ax.fill_between(hours, q25, q75, alpha=0.25, color="gray", label="IQR (Q25-Q75)")
    ax.set_xlabel("Saat (timestep)")
    ax.set_ylabel("Attention Agirligi")
    ax.set_title(title)
    ax.set_xticks(hours[::2])
    ax.set_xticklabels([f"S{h}" for h in hours[::2]], rotation=45, fontsize=8)
    ax.legend(fontsize=9)

    sm = plt.cm.ScalarMappable(cmap="YlOrRd", norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Normalize Agirlik")
    plt.tight_layout()
    plt.savefig(fig_dir / png_name)
    plt.close(fig)
    log.info("PNG kaydedildi: %s", png_name)

    return {
        "mean":   mean_attn.tolist(),
        "iqr_lo": q25.tolist(),
        "iqr_hi": q75.tolist(),
        "n_samples": int(attn.shape[0]),
        "top3_hours": (top3 + 1).tolist(),
    }


def main() -> None:
    """Attention heatmap hesaplarini calistirir."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    summary: dict = {}

    for model_id, cfg in ATTENTION_SOURCES.items():
        npz_path: Path = cfg["npz"]
        if not npz_path.exists():
            log.warning("%s NPZ bulunamadi: %s", model_id, npz_path)
            continue

        attn = load_attention(npz_path, cfg["key"])
        softmax_check(attn, model_id)

        stats = save_attention_bar(
            attn,
            model_id=model_id,
            title=cfg["title"],
            label=cfg["label"],
            png_name=cfg["png"],
            fig_dir=FIG_DIR,
        )
        summary[model_id] = stats

    # attention_summary.json (adim_7 + artifact)
    json_str = json.dumps(summary, indent=2)
    (OUT_DIR / "attention_summary.json").write_text(json_str)
    (ARTIFACT_DIR / "attention_summary.json").write_text(json_str)
    log.info("attention_summary.json kaydedildi (%d model)", len(summary))
    log.info("=== extract_attention_heatmaps.py tamamlandi ===")


if __name__ == "__main__":
    main()
