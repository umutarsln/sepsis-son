"""Mevcut processed CSV uzerinde HorizonLabel'i yeni ufuk (h) ile yeniden uretir.

Tam preprocessing tekrarlanmaz; SepsisLabel kaydirma mantigi Faz 3 ile aynidir.

Kullanim:
    python relabel_horizon.py --horizon 24 \\
        --in-csv ../../data/processed/processed_setAB.csv \\
        --out-csv ../../data/processed/processed_setAB_h24.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def create_horizon_labels(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """SepsisLabel'den horizon saat ileri HorizonLabel uretir.

    Args:
        df: Patient_ID, Hour, SepsisLabel iceren DataFrame.
        horizon: Tahmin ufku (saat). 0 = hasta duzeyi max label.

    Returns:
        HorizonLabel guncellenmis DataFrame.
    """
    out = df.copy()
    out = out.sort_values(["Patient_ID", "Hour"])
    grouped = out.groupby("Patient_ID")["SepsisLabel"]

    if horizon == 0:
        patient_max = grouped.transform("max")
        out["HorizonLabel"] = patient_max.astype(int)
    else:
        shifted = grouped.shift(-horizon)
        last_label = grouped.transform("last")
        out["HorizonLabel"] = shifted.fillna(last_label).astype(int)

    pos_rate = out["HorizonLabel"].mean()
    log.info("HorizonLabel h=%d — pozitif oran: %.2f%%", horizon, 100 * pos_rate)
    return out


def main(in_csv: str, out_csv: str, horizon: int) -> None:
    """CSV okur, etiketi yeniden uretir, kaydeder.

    Args:
        in_csv: Giris processed_setAB.csv yolu.
        out_csv: Cikis CSV yolu.
        horizon: Yeni ufuk (saat).
    """
    in_path = Path(in_csv)
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    log.info("Yukleniyor: %s", in_path)
    df = pd.read_csv(in_path)
    df = create_horizon_labels(df, horizon=horizon)
    df.to_csv(out_path, index=False)
    log.info("Kaydedildi: %s (%d satir)", out_path, len(df))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HorizonLabel yeniden etiketleme")
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--in-csv", default="../../data/processed/processed_setAB.csv")
    parser.add_argument("--out-csv", default="../../data/processed/processed_setAB_h24.csv")
    args = parser.parse_args()
    main(args.in_csv, args.out_csv, args.horizon)
