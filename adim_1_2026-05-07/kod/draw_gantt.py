"""Faz 1 zaman cizelgesi grafigi.

9 fazlik proje plani icin tahmini gun bazli yatay cubuk (Gantt benzeri)
grafigi uretir. Standart: PNG 300 dpi, DejaVu Sans 11pt, Turkce eksen.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


PHASES: list[tuple[int, str, int]] = [
    (1, "Kapsam + Altyapi + Literatur", 2),
    (2, "EDA", 3),
    (3, "Preprocessing", 3),
    (4, "Baseline ML (5 model)", 4),
    (5, "DL (LSTM/GRU/BiGRU) + Window", 5),
    (6, "Transformer + Karsilastirma", 4),
    (7, "Aciklanabilirlik (SHAP/LIME)", 3),
    (8, "Kod Finalizasyon + Tez", 3),
    (9, "Teslim + Sunum", 2),
]


def _apply_rcparams() -> None:
    """Tez standardiyla uyumlu matplotlib rcParams ayarlar."""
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


def build_gantt(output_path: str) -> dict[str, int]:
    """9-faz Gantt benzeri yatay cubuk grafigini olusturur ve PNG kaydeder.

    Args:
        output_path: PNG hedef yolu.

    Returns:
        Toplam gun sayisi ve faz adedi gibi ozet bilgi.
    """
    _apply_rcparams()
    starts: list[int] = []
    durations: list[int] = []
    labels: list[str] = []
    cursor = 0
    for number, name, days in PHASES:
        starts.append(cursor)
        durations.append(days)
        labels.append(f"Faz {number}: {name}")
        cursor += days

    y_positions = list(range(len(PHASES)))[::-1]

    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.barh(y_positions, durations, left=starts, height=0.6, edgecolor="black")
    for y, start, dur in zip(y_positions, starts, durations):
        ax.text(start + dur / 2.0, y, f"{dur}g", ha="center", va="center", fontsize=10)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Gun (kumulatif)")
    ax.set_title("Sepsis-Son Proje Zaman Cizelgesi (9 Faz)")
    ax.set_xlim(0, cursor + 1)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Gantt grafigi yazildi: %s", out)
    return {"toplam_gun": cursor, "faz_sayisi": len(PHASES)}


def _parse_args() -> argparse.Namespace:
    """CLI argumanlarini cozumler."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="sepsis-son/adim_1_2026-05-07/grafik_diagramlar/gantt_zaman_cizelgesi.png",
        help="PNG cikti yolu",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    args = _parse_args()
    summary = build_gantt(args.output)
    logger.info("Toplam gun: %d, faz: %d", summary["toplam_gun"], summary["faz_sayisi"])
