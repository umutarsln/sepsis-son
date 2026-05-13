"""Faz figür kopyalama scripti — 70 PNG'yi docs/thesis/figures/ altına kopyalar.

Kullanım:
    cd sepsis-son/
    python adim_8_2026-05-10/kod/copy_figures.py

Her adım için docs/thesis/figures/<adim_N_YYYY-MM-DD>/ alt dizini oluşturulur
ve o adıma ait tüm PNG'ler buraya kopyalanır.
"""

from __future__ import annotations

import shutil
from pathlib import Path

# ---------------------------------------------------------------------------
# Dizin sabitleri
# ---------------------------------------------------------------------------

_SEPSIS_SON_DIR = Path(__file__).resolve().parents[2]
_TARGET_ROOT = _SEPSIS_SON_DIR / "docs" / "thesis" / "figures"


def _collect_adim_dirs() -> list[Path]:
    """sepsis-son/ altındaki tüm adim_*/ dizinlerini sıralı döner."""
    return sorted(
        [d for d in _SEPSIS_SON_DIR.iterdir() if d.is_dir() and d.name.startswith("adim_")],
        key=lambda d: d.name,
    )


def copy_figures() -> None:
    """Tüm grafik_diagramlar/ dizinlerindeki PNG'leri hedef dizine kopyalar."""
    _TARGET_ROOT.mkdir(parents=True, exist_ok=True)

    total_copied = 0
    total_skipped = 0

    for adim_dir in _collect_adim_dirs():
        grafik_dir = adim_dir / "grafik_diagramlar"
        if not grafik_dir.exists():
            continue

        # Hem doğrudan hem de alt dizinlerdeki PNG'leri tara
        png_files = sorted(grafik_dir.rglob("*.png"))
        if not png_files:
            continue

        target_adim = _TARGET_ROOT / adim_dir.name
        target_adim.mkdir(parents=True, exist_ok=True)

        copied_in_adim = 0
        for src in png_files:
            # Alt dizin yapısını koruyarak hedef yolu oluştur
            rel = src.relative_to(grafik_dir)
            dst = target_adim / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
                total_skipped += 1
                continue
            shutil.copy2(src, dst)
            copied_in_adim += 1
            total_copied += 1

        print(
            f"  [{adim_dir.name}]  {copied_in_adim} PNG kopyalandı"
            f" → docs/thesis/figures/{adim_dir.name}/"
        )

    print(f"\nToplam: {total_copied} kopyalandı, {total_skipped} atlandı (güncel).")
    print(f"Hedef: {_TARGET_ROOT}")


if __name__ == "__main__":
    print(f"\n=== Faz Figürü Kopyalama Scripti ===")
    print(f"Kaynak: {_SEPSIS_SON_DIR}")
    print(f"Hedef:  {_TARGET_ROOT}\n")
    copy_figures()
    print("\n=== Tamamlandı ===")
