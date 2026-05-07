"""Faz 1 reuse envanteri.

`sepsis-final` referans havuzundaki islenmis veri, hazir model ve yardimci
script'leri tarayip her bir varligi `al-kullan / al-degistir-kullan /
sifirdan yaz / incelenecek` kararlarina baglayan bir JSON envanteri uretir.
Sonuc `ciktilar/reuse_envanteri.json` dosyasina yazilir.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


REUSE_TARGETS: list[dict[str, Any]] = [
    {
        "rel_path": "data/processed/processed_training_A.csv",
        "kategori": "islenmis_veri",
        "amac": "PhysioNet 2019 setA islenmis tablosu — Faz 2/3 reuse adayi",
        "varsayilan_karar": "al-degistir-kullan",
        "not": "Once feature siralamasi ve kaynak split politikasi dogrulanacak.",
    },
    {
        "rel_path": "data/processed/notebook_train_test_split_h6.json",
        "kategori": "split",
        "amac": "Hasta bazli train/test split (h=6 etiketleme) — karsilastirma adaleti",
        "varsayilan_karar": "al-degistir-kullan",
        "not": "Patient-stratified mi dogrulanacak; aksi halde Faz 3'te yeniden uretilir.",
    },
    {
        "rel_path": "data/processed/train_val_test_split.json",
        "kategori": "split",
        "amac": "60/20/20 hasta bazli bolum dosyasi — referans",
        "varsayilan_karar": "incelenecek",
        "not": "Faz 3'te yeniden uretim kararina kadar incelenecek.",
    },
    {
        "rel_path": "data/processed/summary_training_A.json",
        "kategori": "rapor",
        "amac": "Onceki EDA ozet metadatasi — Faz 2 baslangic referansi",
        "varsayilan_karar": "incelenecek",
        "not": "Faz 2 EDA'da yeniden uretim ile karsilastirilacak.",
    },
    {
        "rel_path": "artifacts/models/xgboost_h6.pkl",
        "kategori": "model",
        "amac": "Onceki XGBoost h=6 modeli — Faz 4 reuse adayi",
        "varsayilan_karar": "incelenecek",
        "not": "Faz 4'te ayni split uzerinde yeniden degerlendirilecek.",
    },
    {
        "rel_path": "artifacts/models/lr_h6.pkl",
        "kategori": "model",
        "amac": "Onceki Logistic Regression modeli — Faz 4 reuse adayi",
        "varsayilan_karar": "incelenecek",
        "not": "Provenance dogrulanacak.",
    },
    {
        "rel_path": "artifacts/models/rf_h6.pkl",
        "kategori": "model",
        "amac": "Onceki Random Forest modeli — Faz 4 reuse adayi",
        "varsayilan_karar": "incelenecek",
        "not": "Provenance dogrulanacak.",
    },
    {
        "rel_path": "artifacts/models/gb_h6.pkl",
        "kategori": "model",
        "amac": "Onceki GradientBoosting modeli — Faz 4 reuse adayi",
        "varsayilan_karar": "incelenecek",
        "not": "Provenance dogrulanacak.",
    },
    {
        "rel_path": "artifacts/models/nb_h6.pkl",
        "kategori": "model",
        "amac": "Onceki Gaussian Naive Bayes modeli — Faz 4 reuse adayi",
        "varsayilan_karar": "incelenecek",
        "not": "Provenance dogrulanacak.",
    },
    {
        "rel_path": "artifacts/models/snapshot_thresholds.json",
        "kategori": "esik",
        "amac": "Spec=0.85 hedefli model esik dosyasi — Faz 4 backend baglamasi",
        "varsayilan_karar": "al-degistir-kullan",
        "not": "Faz 4'te yeniden hesaplanir; format korunur.",
    },
    {
        "rel_path": "artifacts/models/snapshot_classics_meta.json",
        "kategori": "metadata",
        "amac": "Snapshot klasik model metadatasi — referans",
        "varsayilan_karar": "incelenecek",
        "not": "Faz 4'te kendi metadatamizla karsilastirilacak.",
    },
    {
        "rel_path": "scripts/build_inference_scaler.py",
        "kategori": "script_referans",
        "amac": "StandardScaler uretim scripti — Faz 3 referans algoritma",
        "varsayilan_karar": "al-degistir-kullan",
        "not": "sepsis-son/adim_3 kod/ icine kopyalanip sadelestirilir.",
    },
    {
        "rel_path": "scripts/build_snapshot_thresholds.py",
        "kategori": "script_referans",
        "amac": "Spec=0.85 esik hesabi — Faz 4 referans algoritma",
        "varsayilan_karar": "al-degistir-kullan",
        "not": "sepsis-son/adim_4 kod/ icine alinarak ayni split uzerinde calistirilacak.",
    },
    {
        "rel_path": "scripts/train_snapshot_classics.py",
        "kategori": "script_referans",
        "amac": "Snapshot LR/NB egitim scripti — Faz 4 referans algoritma",
        "varsayilan_karar": "al-degistir-kullan",
        "not": "5 ML modeli icin uyarlanacak.",
    },
]


def _short_sha1(file_path: Path, chunk: int = 65536) -> str | None:
    """Dosya icin kisa SHA1 hash (ilk 12 karakter) doner; klasor/eksik dosya icin None."""
    if not file_path.is_file():
        return None
    digest = hashlib.sha1()  # noqa: S324 — provenance ozeti, kriptografik degil
    with file_path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()[:12]


def scan_targets(base_dir: Path, targets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Hedef varliklari tarayip envanter kayitlari olusturur.

    Args:
        base_dir: Sepsis-final repo koku.
        targets: Tarama tanimlarinin listesi.

    Returns:
        Her hedef icin durum + meta bilgi listesi.
    """
    results: list[dict[str, Any]] = []
    for spec in targets:
        rel = spec["rel_path"]
        path = (base_dir / rel).resolve()
        record: dict[str, Any] = {
            "rel_path": rel,
            "kategori": spec["kategori"],
            "amac": spec["amac"],
            "exists": path.exists(),
            "type": None,
            "size_bytes": 0,
            "sha1_short": None,
            "karar": spec["varsayilan_karar"] if path.exists() else "yok",
            "not": spec["not"] if path.exists() else "Dosya bulunamadi; sifirdan uretilecek.",
        }
        if path.is_file():
            record["type"] = "file"
            record["size_bytes"] = path.stat().st_size
            record["sha1_short"] = _short_sha1(path)
        elif path.is_dir():
            record["type"] = "dir"
            record["entry_count"] = sum(1 for _ in path.iterdir())
        results.append(record)
    return results


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Karar dagilimi ozeti uretir."""
    counts: dict[str, int] = {}
    for rec in records:
        counts[rec["karar"]] = counts.get(rec["karar"], 0) + 1
    return {
        "toplam": len(records),
        "karar_dagilimi": counts,
    }


def main(output_path: str, sepsis_final_dir: str) -> dict[str, Any]:
    """Reuse envanterini olusturur ve JSON olarak kaydeder.

    Args:
        output_path: `reuse_envanteri.json` hedef yolu.
        sepsis_final_dir: Sepsis-final repo koku.

    Returns:
        Envanter ve ozet kayitlarini iceren sozluk.
    """
    base = Path(sepsis_final_dir).resolve()
    records = scan_targets(base, REUSE_TARGETS)
    payload = {
        "base_dir": str(base),
        "items": records,
        "ozet": summarize(records),
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Reuse envanteri yazildi: %s (%d kayit)", out, len(records))
    return payload


def _parse_args() -> argparse.Namespace:
    """CLI argumanlarini cozumler."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="sepsis-son/adim_1_2026-05-07/ciktilar/reuse_envanteri.json",
        help="JSON cikti yolu",
    )
    parser.add_argument(
        "--sepsis-final-dir",
        default=".",
        help="Sepsis-final repo koku",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    args = _parse_args()
    main(args.output, args.sepsis_final_dir)
