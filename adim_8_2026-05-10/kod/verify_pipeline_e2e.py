"""E2E smoke test — 12 endpoint latency ve durum doğrulaması.

Kullanım:
    # Backend'i önce başlatın:
    cd sepsis-son/backend
    uvicorn app.main:app --reload

    # Ardından bu scripti çalıştırın:
    python adim_8_2026-05-10/kod/verify_pipeline_e2e.py

Çıktı: adim_8_2026-05-10/ciktilar/e2e_test_report.json
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import httpx

# ---------------------------------------------------------------------------
# Sabitler
# ---------------------------------------------------------------------------

BASE_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

OUTPUT_PATH = (
    Path(__file__).resolve().parents[1] / "ciktilar" / "e2e_test_report.json"
)

SAMPLE_SNAPSHOT: dict[str, Any] = {
    "HR": 95.0,
    "O2Sat": 96.0,
    "Temp": 38.5,
    "MAP": 72.0,
    "Resp": 20.0,
    "BUN": 18.0,
    "Chloride": 102.0,
    "Creatinine": 1.1,
    "Glucose": 128.0,
    "Hct": 38.0,
    "Hgb": 12.5,
    "WBC": 11.2,
    "Platelets": 210.0,
    "Age": 65.0,
    "HospAdmTime": -8.0,
    "ICULOS": 12.0,
    "Gender_0": 0.0,
    "Gender_1": 1.0,
}

# (method, path, body, expected_status, açıklama)
ENDPOINTS: list[tuple[str, str, Any, int, str]] = [
    ("GET",  "/health",                          None,                                 200, "Servis saglik kontrolu"),
    ("GET",  "/models/descriptors",              None,                                 200, "Model tanim metrikleri"),
    ("GET",  "/preprocessing/feature-stats",     None,                                 200, "Oznitelik on-islem istatistikleri"),
    ("GET",  "/patients/presets",                None,                                 200, "Klinik hasta on-ayarlari"),
    ("POST", "/predict/snapshot",                {"snapshot": SAMPLE_SNAPSHOT},        200, "Snapshot ML tahmini"),
    ("POST", "/predict/snapshot/explain",        {"snapshot": SAMPLE_SNAPSHOT},        200, "Snapshot + SHAP aciklamasi"),
    ("POST", "/predict/window",                  {"snapshot": SAMPLE_SNAPSHOT,
                                                  "repeat_hours": 24},                200, "Pencere DL tahmini"),
    ("GET",  "/artifacts/shap-summary/xgboost",  None,                                 200, "XGBoost SHAP global ozet"),
    ("GET",  "/artifacts/attention/bigru_attn",  None,                                 200, "BiGRU attention isi haritasi"),
    ("GET",  "/artifacts/feature-ranking",       None,                                 200, "Feature onem sirasi"),
    ("GET",  "/artifacts/lime",                  None,                                 200, "LIME ornek aciklamalari"),
    ("GET",  "/artifacts/version-comparison",    None,                                 200, "ML vs DL karsilastirma"),
    ("GET",  "/artifacts/lead-time",             None,                                 200, "Erken uyari sure analizi"),
]


def _run_request(
    client: httpx.Client,
    method: str,
    path: str,
    body: Any,
) -> tuple[int, float]:
    """Tek bir HTTP isteği gönderir; (status_code, latency_ms) döner."""
    url = BASE_URL + path
    t0 = time.perf_counter()
    if method == "GET":
        resp = client.get(url, timeout=30.0)
    else:
        resp = client.post(url, json=body, timeout=60.0)
    latency_ms = (time.perf_counter() - t0) * 1000
    return resp.status_code, round(latency_ms, 1)


def run_e2e() -> dict[str, Any]:
    """Tüm endpoint'leri sırayla test eder ve sonuçları bir dict olarak döner."""
    results: list[dict[str, Any]] = []
    passed = 0
    failed = 0

    print(f"\n{'='*60}")
    print(f"  Sepsis-son E2E Smoke Test — {BASE_URL}")
    print(f"{'='*60}")

    with httpx.Client() as client:
        # Backend erişim kontrolü
        try:
            health_resp = client.get(BASE_URL + "/health", timeout=5.0)
            if health_resp.status_code != 200:
                raise ConnectionError("Backend /health 200 dönmedi")
        except httpx.ConnectError:
            print(f"\n[HATA] Backend'e bağlanılamıyor: {BASE_URL}")
            print("       Önce 'uvicorn app.main:app' komutuyla backend'i başlatın.\n")
            raise SystemExit(1)

        for method, path, body, expected, description in ENDPOINTS:
            try:
                status, latency = _run_request(client, method, path, body)
                ok = status == expected
                icon = "PASS" if ok else "FAIL"
                if ok:
                    passed += 1
                else:
                    failed += 1
            except Exception as exc:
                status, latency, ok = 0, 0.0, False
                icon = "ERROR"
                description = f"{description} — {exc}"
                failed += 1

            row = {
                "method": method,
                "path": path,
                "description": description,
                "expected_status": expected,
                "actual_status": status,
                "latency_ms": latency,
                "passed": ok,
            }
            results.append(row)
            print(f"[{icon}]  {method:<5} {path:<40} {status}  ({latency} ms)")

    total = passed + failed
    summary = {
        "base_url": BASE_URL,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total": total,
        "passed": passed,
        "failed": failed,
        "pass_rate": f"{passed}/{total}",
        "results": results,
    }

    print(f"\n{'='*60}")
    print(f"  Sonuç: {passed}/{total} PASS  —  {failed} FAIL")
    print(f"{'='*60}\n")

    return summary


def main() -> None:
    """E2E testi çalıştır ve raporu kaydet."""
    report = run_e2e()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Rapor kaydedildi: {OUTPUT_PATH}")

    if report["failed"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
