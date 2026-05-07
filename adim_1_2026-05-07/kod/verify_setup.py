"""Faz 1 ortam dogrulama scripti.

Python surumunu, gerekli paketleri, sepsis-final altindaki referans veri
yollarini ve sepsis-son backend'inin saglik durumunu kontrol eder. Sonucu
`ciktilar/setup_check.json` olarak kaydeder.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import platform
import sys
from pathlib import Path
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

logger = logging.getLogger(__name__)

REQUIRED_PACKAGES: list[str] = [
    "pandas",
    "numpy",
    "sklearn",
    "xgboost",
    "torch",
    "shap",
    "fastapi",
    "uvicorn",
    "matplotlib",
    "seaborn",
]

DEFAULT_DATA_PATHS: list[str] = [
    "data/processed/processed_training_A.csv",
    "data/raw/sepsis_sample.csv",
    "artifacts/models",
]

DEFAULT_HEALTH_URL = "http://localhost:8000/health"


def verify_python_version(min_major: int = 3, min_minor: int = 10) -> dict[str, Any]:
    """Python yorumlayici surumunu kontrol eder.

    Args:
        min_major: Minimum kabul edilen ana surum.
        min_minor: Minimum kabul edilen alt surum.

    Returns:
        Surum bilgisi ve `ok` durumunu iceren sozluk.
    """
    info = sys.version_info
    ok = (info.major, info.minor) >= (min_major, min_minor)
    return {
        "ok": ok,
        "current": f"{info.major}.{info.minor}.{info.micro}",
        "required": f">={min_major}.{min_minor}",
        "platform": platform.platform(),
    }


def verify_packages(packages: list[str]) -> dict[str, Any]:
    """Gerekli Python paketlerinin kurulu olup olmadigini import ederek dogrular.

    Args:
        packages: Import adi listesi (orn. `sklearn`, `xgboost`).

    Returns:
        Her paket icin durum ve versiyon bilgisi iceren sozluk.
    """
    results: dict[str, dict[str, Any]] = {}
    for name in packages:
        try:
            module = importlib.import_module(name)
            version = getattr(module, "__version__", "unknown")
            results[name] = {"ok": True, "version": version}
        except Exception as exc:  # noqa: BLE001 — paket eksikligi kontrolu
            results[name] = {"ok": False, "error": repr(exc)}
    all_ok = all(item["ok"] for item in results.values())
    return {"ok": all_ok, "details": results}


def verify_data_paths(paths: list[str], base_dir: Path) -> dict[str, Any]:
    """Referans veri ve model yollarini varlik+boyut acisindan dogrular.

    Args:
        paths: Goreli yollarin listesi (base_dir altina ekli okunur).
        base_dir: Goreli yollarin temel dizini (sepsis-final koku).

    Returns:
        Her yol icin varlik durumu, tip ve boyut bilgisi.
    """
    results: dict[str, dict[str, Any]] = {}
    for rel in paths:
        target = (base_dir / rel).resolve()
        if not target.exists():
            results[rel] = {"ok": False, "exists": False, "type": None, "size_bytes": 0}
            continue
        if target.is_file():
            results[rel] = {
                "ok": True,
                "exists": True,
                "type": "file",
                "size_bytes": target.stat().st_size,
            }
        else:
            entry_count = sum(1 for _ in target.iterdir())
            results[rel] = {
                "ok": True,
                "exists": True,
                "type": "dir",
                "entry_count": entry_count,
            }
    all_ok = all(item["ok"] for item in results.values())
    return {"ok": all_ok, "base_dir": str(base_dir), "details": results}


def verify_api_health(url: str = DEFAULT_HEALTH_URL, timeout_s: float = 2.0) -> dict[str, Any]:
    """Sepsis-son backend `/health` endpoint'inin yanit verip vermedigini kontrol eder.

    Args:
        url: Saglik endpoint URL'i.
        timeout_s: Istek zaman asimi (saniye).

    Returns:
        Status, JSON yanit ozeti ve hata bilgisi (varsa).
    """
    try:
        with urllib_request.urlopen(url, timeout=timeout_s) as response:
            status = response.status
            body = response.read().decode("utf-8")
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            payload = {"raw": body}
        return {"ok": status == 200, "url": url, "status_code": status, "payload": payload}
    except urllib_error.URLError as exc:
        return {"ok": False, "url": url, "error": repr(exc)}
    except Exception as exc:  # noqa: BLE001 — beklenmedik agis hatalari
        return {"ok": False, "url": url, "error": repr(exc)}


def main(
    output_path: str,
    sepsis_final_dir: str,
    health_url: str = DEFAULT_HEALTH_URL,
) -> dict[str, Any]:
    """Faz 1 ortam dogrulama sonucunu hesaplar ve JSON olarak yazar.

    Args:
        output_path: `setup_check.json` hedef yolu.
        sepsis_final_dir: Sepsis-final repo koku (referans varliklar icin).
        health_url: Backend saglik kontrolu URL'i.

    Returns:
        Tum kontrollerin birlestirilmis sonuc sozlugu.
    """
    base = Path(sepsis_final_dir).resolve()
    summary = {
        "python": verify_python_version(),
        "packages": verify_packages(REQUIRED_PACKAGES),
        "data_paths": verify_data_paths(DEFAULT_DATA_PATHS, base),
        "backend_health": verify_api_health(health_url),
    }
    summary["overall_ok"] = bool(
        summary["python"]["ok"]
        and summary["packages"]["ok"]
        and summary["data_paths"]["ok"]
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Ortam dogrulama sonucu yazildi: %s", out)
    return summary


def _parse_args() -> argparse.Namespace:
    """CLI argumanlarini cozumler."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="sepsis-son/adim_1_2026-05-07/ciktilar/setup_check.json",
        help="JSON cikti yolu",
    )
    parser.add_argument(
        "--sepsis-final-dir",
        default=".",
        help="Sepsis-final repo koku (referans veri/model dizini)",
    )
    parser.add_argument(
        "--health-url",
        default=DEFAULT_HEALTH_URL,
        help="Sepsis-son backend saglik URL'i",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    args = _parse_args()
    result = main(args.output, args.sepsis_final_dir, args.health_url)
    print(json.dumps(result, indent=2, ensure_ascii=False))
