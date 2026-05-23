"""Repeat vs gercek seri DL karsilastirmasi (demo hastalar)."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.inference_registry import InferenceRegistry  # noqa: E402
from app.services.patient_store import patient_store  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

OUT = Path(__file__).resolve().parents[1] / "ciktilar"
TARGET_SPEC = 0.85


def sens_at_spec(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Spec>=0.85 duyarliligi."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    mask = (1 - fpr) >= TARGET_SPEC
    return float(tpr[mask][-1]) if mask.any() else 0.0


def evaluate() -> dict:
    """Tum demo hastalarda repeat vs series DL skorlarini karsilastirir."""
    reg = InferenceRegistry()
    patients = patient_store.list_demo_patients()
    rows = []
    y_true = []
    repeat_probs: dict[str, list[float]] = {}
    series_probs: dict[str, list[float]] = {}

    for p in patients:
        pid = p["patient_id"]
        win = patient_store.get_window(pid, hours=24)
        series = win["series"]
        snap_only = {k: v for k, v in series[-1].items() if k != "hour"}
        series_snaps = [{k: v for k, v in step.items() if k != "hour"} for step in series]

        rep = reg.predict_window(snap_only, repeat_hours=24)
        ser = reg.predict_window(snap_only, repeat_hours=24, series=series_snaps)

        label = int(win["horizon_label_end"])
        y_true.append(label)
        row = {"patient_id": pid, "sepsis": win["sepsis"], "horizon_label": label}
        for m in rep["models"]:
            mid = m["model_id"]
            repeat_probs.setdefault(mid, []).append(m["risk_score"])
            row[f"{mid}_repeat"] = m["risk_score"]
        for m in ser["models"]:
            mid = m["model_id"]
            series_probs.setdefault(mid, []).append(m["risk_score"])
            row[f"{mid}_series"] = m["risk_score"]
            row[f"{mid}_delta"] = row[f"{mid}_series"] - row[f"{mid}_repeat"]
        rows.append(row)

    y = np.array(y_true)
    metrics = {"n_patients": len(rows), "models": {}}
    for mid in repeat_probs:
        rp = np.array(repeat_probs[mid])
        sp = np.array(series_probs[mid])
        metrics["models"][mid] = {
            "repeat_auroc": float(roc_auc_score(y, rp)) if len(np.unique(y)) > 1 else None,
            "series_auroc": float(roc_auc_score(y, sp)) if len(np.unique(y)) > 1 else None,
            "repeat_sens85": sens_at_spec(y, rp),
            "series_sens85": sens_at_spec(y, sp),
            "mean_abs_delta": float(np.mean(np.abs(sp - rp))),
        }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "repeat_vs_series_eval.json").write_text(
        json.dumps({"metrics": metrics, "per_patient": rows}, indent=2)
    )
    lines = [
        "# Repeat vs Gercek Seri — DL Degerlendirme (10 demo hasta)",
        "",
        "| Model | Repeat AUROC | Series AUROC | Repeat Sens@85 | Series Sens@85 | Ort |Δ| |",
        "|-------|--------------|--------------|----------------|----------------|--------|",
    ]
    for mid, m in metrics["models"].items():
        lines.append(
            f"| {mid} | {m['repeat_auroc']:.3f} | {m['series_auroc']:.3f} | "
            f"{m['repeat_sens85']:.3f} | {m['series_sens85']:.3f} | {m['mean_abs_delta']:.3f} |"
        )
    (OUT / "repeat_vs_series_eval.md").write_text("\n".join(lines))
    log.info("Cikti: %s", OUT / "repeat_vs_series_eval.md")
    return metrics


if __name__ == "__main__":
    evaluate()
