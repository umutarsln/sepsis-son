"""Adim 5 — BiGRU+Attention heatmap grafigi uretici.

attention_weights_bigru.npz dosyasini yukler, sepsis-pozitif ornek hastalar icin
24 saatlik attention bar grafigi olusturur. Eger .npz yoksa train_dl_models.py
--profile quick calistirildiktan sonra tekrar deneyin.

Kullanim:
    python extract_attention.py
    python extract_attention.py --npz ../../adim_5_2026-05-08/ciktilar/quick/attention_weights_bigru.npz
    python extract_attention.py --fig-dir ../grafik_diagramlar/quick
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# Grafik standardi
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

FEATURE_NAMES = [
    "HR", "O2Sat", "Temp", "MAP", "Resp",
    "BUN", "Chloride", "Creatinine", "Glucose", "Hct", "Hgb",
    "WBC", "Platelets",
    "Age", "HospAdmTime", "ICULOS",
    "Gender_0", "Gender_1",
]


def plot_attention_heatmap(
    attn: np.ndarray,
    fig_path: Path,
    patient_idx: int = 0,
) -> None:
    """Tek bir hasta icin 24 timestep attention bar grafigi olusturur.

    Args:
        attn: (N, 24) attention agirlik matrisi.
        fig_path: PNG kayit yolu.
        patient_idx: Gosterilecek hasta indeksi.
    """
    if patient_idx >= len(attn):
        patient_idx = 0

    weights = attn[patient_idx]  # (24,)
    hours = np.arange(1, 25)

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = plt.cm.YlOrRd(weights / (weights.max() + 1e-9))
    bars = ax.bar(hours, weights, color=colors, edgecolor="gray", linewidth=0.4)

    ax.set_xlabel("Saat (zaman adimi)")
    ax.set_ylabel("Attention Agirligi")
    ax.set_title(f"BiGRU+Attention — Sepsis Tahmininde Zamansal Odak (Hasta #{patient_idx + 1})")
    ax.set_xticks(hours)
    ax.set_xticklabels([f"S{h}" for h in hours], rotation=45, fontsize=8)

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap="YlOrRd", norm=plt.Normalize(vmin=0, vmax=weights.max()))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Normalize Edilmis Agirlik")

    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close(fig)
    log.info("Attention heatmap kaydedildi: %s", fig_path)


def main(
    npz_path: str,
    fig_dir: str,
) -> None:
    """attention_weights_bigru.npz yukler ve heatmap grafigi kaydeder.

    Args:
        npz_path: attention_weights_bigru.npz dosya yolu.
        fig_dir: PNG kayit dizini.
    """
    npz = Path(npz_path)
    fig_path = Path(fig_dir)
    fig_path.mkdir(parents=True, exist_ok=True)

    if not npz.exists():
        log.error("Dosya bulunamadi: %s", npz)
        log.error("Once 'python train_dl_models.py --profile quick' calistirin.")
        return

    data = np.load(npz)
    X = data["X"]       # (N, 24, 18)
    attn = data["attn"] # (N, 24)
    y = data["y"]       # (N,)

    log.info("NPZ yuklendi — %d ornek, y=%s", len(y), y.tolist())
    pos_count = int(y.sum())
    log.info("Pozitif ornek: %d", pos_count)

    # Attention heatmap — ilk pozitif hasta
    plot_attention_heatmap(attn, fig_path / "attention_heatmap_bigru.png", patient_idx=0)

    # Ozet: ortalama attention profili (log)
    mean_attn = attn.mean(axis=0)
    top3 = np.argsort(mean_attn)[-3:][::-1]
    log.info(
        "Ortalama attention — en yogun 3 saat: %s (agirliklar: %s)",
        (top3 + 1).tolist(),
        [f"{mean_attn[i]:.4f}" for i in top3],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BiGRU attention heatmap uretici")
    parser.add_argument(
        "--npz",
        default="../ciktilar/quick/attention_weights_bigru.npz",
    )
    parser.add_argument(
        "--fig-dir",
        default="../grafik_diagramlar/quick",
    )
    args = parser.parse_args()
    main(npz_path=args.npz, fig_dir=args.fig_dir)
