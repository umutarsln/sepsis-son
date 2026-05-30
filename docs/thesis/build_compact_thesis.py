#!/usr/bin/env python3
"""Build a compact thesis markdown with 20 figures and 10 numbered tables."""

import re
from pathlib import Path

SRC = Path(__file__).parent / "THESIS_DOCUMENT_v1.md"
DST = Path(__file__).parent / "THESIS_DOCUMENT_v1_compact.md"

# Figures retained in the compact edition (original numbering preserved).
KEEP_FIGURES = {
    "4.1",
    "4.2",
    "5.1",
    "5.2",
    "5.3",
    "5.4",
    "5.8",
    "5.11",
    "5.12",
    "6.1",
    "6.2",
    "6.3",
    "6.5",
    "6.6",
    "6.7",
    "6.9",
    "6.10",
    "6.11",
    "6.13",
    "6.14",
}

# Numbered thesis tables retained (Table X.Y in list of tables / body).
KEEP_TABLES = {
    "2.3",
    "3.2",
    "5.1",
    "5.2",
    "6.2",
    "6.3",
    "6.4",
    "6.5",
    "6.6",
    "4.1",
}

LIST_OF_FIGURES = """## LIST OF FIGURES

| Figure | Title | Section |
|--------|-------|---------|
| Figure 4.1 | Overall system architecture | §4.2.1 |
| Figure 4.2 | Project workflow | §4.2.3 |
| Figure 5.1 | Missing values in raw data | §5.1.2 |
| Figure 5.2 | HorizonLabel / class imbalance | §5.1.2 |
| Figure 5.3 | Patient-level train/val/test split | §5.1.4 |
| Figure 5.4 | Preprocessing pipeline | §5.1.4 |
| Figure 5.8 | Deep learning model comparison | §5.3.1 |
| Figure 5.11 | LIME local explanation example | §5.4 |
| Figure 5.12 | Demo application flow | §5.5.2 |
| Figure 6.1 | Optuna: baseline vs improved XGB/RF (h=6) | §6.3 |
| Figure 6.2 | ML ROC curves (five models) | §6.3 |
| Figure 6.3 | ML PR curves | §6.3 |
| Figure 6.5 | ML confusion matrices | §6.3 |
| Figure 6.6 | ROC Curves for ML and DL (combined) | §6.5 |
| Figure 6.7 | Precision-Recall Curves for ML and DL (combined) | §6.5 |
| Figure 6.9 | SHAP global summary (XGBoost) | §6.6 |
| Figure 6.10 | BiGRU time attention (24 hours) | §6.6 |
| Figure 6.11 | Transformer time attention | §6.6 |
| Figure 6.13 | Threshold choice in light of clinical cost | §6.7 |
| Figure 6.14 | Summary of advanced analyses | §6.7 |

*Compact edition: 20 figures. Additional plots are catalogued in [Appendix E](#e-extra-figure-catalog). Full figure set: `THESIS_DOCUMENT_v1.md`.*
"""

LIST_OF_TABLES = """## LIST OF TABLES

| Table | Title | Section |
|-------|-------|---------|
| Table 2.3 | Comparison with sepsis-early-detection | §2.4 |
| Table 3.2 | Performance metrics | §3.4 |
| Table 4.1 | Functional requirements | §4.1.1 |
| Table 5.1 | Feature groups (18 features) | §5.1.1 |
| Table 5.2 | Prediction horizon comparison (XGBoost) | §5.2.3 |
| Table 6.2 | Machine learning test results | §6.3 |
| Table 6.3 | Deep learning test results | §6.4 |
| Table 6.4 | SHAP global feature ranking | §6.6 |
| Table 6.5 | Threshold analysis (bootstrap) | §6.7 |
| Table 6.6 | DL ensemble comparison | §6.7 |

*Compact edition: 10 numbered tables. Full table set: `THESIS_DOCUMENT_v1.md`.*
"""

VERSION_NOTE = (
    "> **Document version:** `THESIS_DOCUMENT_v1_compact.md` — compact edition of "
    "`THESIS_DOCUMENT_v1.md` with **20 figures** and **10 numbered tables**. "
    "Removed items are summarized in prose or listed in Appendix E. "
    "Metrics, paths, and technical content are unchanged.\n"
)

TABLE_3_2 = """
| Metric | Role |
|--------|------|
| AUROC | General model ranking across thresholds |
| AUPRC | Performance on rare positives — main metric |
| Sens@Spec=0.85 | Sensitivity at 85% specificity — clinical alarm policy |
| F1 | Balance of precision and recall |
| Lead-time | Hours between first correct alarm and sepsis onset |
| Brier | Probabilistic calibration (tabular models only) |
"""

TABLE_4_1 = """
| ID | Requirement |
|----|-------------|
| FR-1 | ≥5 tabular ML models on snapshot inputs |
| FR-2 | ≥4 sequence models on 24-hour windows |
| FR-3 | Metrics on a fixed patient-level train/val/test split |
| FR-4 | Global SHAP, local LIME, and sequence attention maps |
| FR-5 | HTTP API plus demo UI for snapshot and window inference |
"""

REMOVED_FIGURE_NOTE = {
    "5.5": "Tabular feature-importance plots for XGBoost and Random Forest are omitted in this compact edition; global SHAP rankings appear in [Table 6.4](#table-64-shap-global-feature-ranking) and [Figure 6.9](#figure-69-global-shap-summary-for-xgboost).",
    "5.6": "The XGBoost hyperparameter heatmap is omitted here; Optuna gains are shown in [Figure 6.1](#figure-61-optuna-baseline-vs-improved-xgbrf-h6).",
    "5.7": "Horizon comparison chart omitted; see [Table 5.2](#table-52-prediction-horizon-comparison-xgboost).",
    "5.9": "Training-time BiGRU attention plot omitted; evaluation attention maps appear in [Figure 6.10](#figure-610-bigru-time-series-attention-last-24-hours).",
    "5.10": "Transformer training curves omitted; see [Figure 6.14](#figure-614-summary-of-advanced-analyses) and Appendix E.",
    "6.4": "ML lead-time distribution plots omitted; median lead times are reported in [Table 6.2](#table-62-machine-learning-test-results).",
    "6.8": "Temporal Transformer confusion matrix omitted; see [Figure 6.5](#figure-65-ml-confusion-matrices) for tabular confusion summaries.",
    "6.12": "DL ensemble ROC/PR overlay omitted; ensemble metrics appear in [Table 6.6](#table-66-dl-ensemble-comparison).",
}

REMOVED_TABLE_PROSE = {
    "2.1": (
        "Key tabular baselines in the literature include Reyna et al. [2] "
        "(XGBoost, validation AUROC ~0.80), Zhao et al. [6] on MIMIC-III, and "
        "this work (XGBoost h=6 test AUROC 0.822 baseline / 0.826 after Optuna)."
    ),
    "2.2": (
        "Representative deep models include Moor et al. [3] "
        "(AUROC 0.846 internal / 0.761 external), Goh et al. [5] SERA (AUROC 0.94, "
        "12 h ahead), and this work's GRU (test AUROC 0.841)."
    ),
    "5.3": (
        "Recurrent architectures share the 24×18 input tensor: LSTM and GRU "
        "(2-layer, hidden 128 in the thorough tier, ~10⁵ parameters) and "
        "BiGRU + additive attention (~10⁵ parameters)."
    ),
}


def figure_id_from_heading(line: str) -> str | None:
    """Extract figure id (e.g. 5.1) from a #### Figure heading."""
    match = re.match(r"^####\s+Figure\s+(\d+\.\d+)\.", line)
    return match.group(1) if match else None


def remove_figure_blocks(text: str) -> str:
    """Remove figure heading + image lines for figures not in KEEP_FIGURES."""
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        fig_id = figure_id_from_heading(line)
        if fig_id and fig_id not in KEEP_FIGURES:
            note = REMOVED_FIGURE_NOTE.get(fig_id)
            if note:
                out.append("")
                out.append(f"*{note}*")
                out.append("")
            i += 1
            while i < len(lines):
                if lines[i].startswith("![Figure"):
                    i += 1
                    continue
                if figure_id_from_heading(lines[i]) or (
                    lines[i].startswith("#### ") and not lines[i].startswith("#### Figure")
                ):
                    break
                if lines[i].startswith("### ") or lines[i].startswith("## "):
                    break
                i += 1
            continue
        out.append(line)
        i += 1
    return "\n".join(out)


def is_table_separator(line: str) -> bool:
    """Return True if line is a markdown table separator row."""
    stripped = line.strip()
    return bool(re.fullmatch(r"\|?[\s:\-|]+\|?", stripped) and "|" in stripped)


def table_block_end(lines: list[str], start: int) -> int:
    """Return index after a contiguous markdown table block."""
    i = start
    while i < len(lines) and lines[i].strip().startswith("|"):
        i += 1
    return i


def replace_table_2_1_2_2(text: str) -> str:
    """Convert literature comparison tables 2.1 and 2.2 to prose."""
    pattern_21 = (
        r"\| Study \| Data / method \| AUROC \| Note \|\n"
        r"\|[-| ]+\|\n"
        r"(?:\|[^\n]+\|\n)+"
    )
    text = re.sub(pattern_21, REMOVED_TABLE_PROSE["2.1"] + "\n", text, count=1)

    pattern_22 = (
        r"\| Study \| Architecture / data \| AUROC \| Note \|\n"
        r"\|[-| ]+\|\n"
        r"(?:\|[^\n]+\|\n)+"
    )
    text = re.sub(pattern_22, REMOVED_TABLE_PROSE["2.2"] + "\n", text, count=1)
    return text


def replace_table_5_3(text: str) -> str:
    """Convert recurrent model summary table to prose."""
    pattern = (
        r"\| Model \| Summary \| Parameter scale \|\n"
        r"\|[-| ]+\|\n"
        r"(?:\|[^\n]+\|\n)+"
    )
    return re.sub(pattern, REMOVED_TABLE_PROSE["5.3"] + "\n", text, count=1)


def inject_table_3_2(text: str) -> str:
    """Insert Table 3.2 after metrics bullet list in §3.4."""
    anchor = (
        "- **Brier:** Probabilistic score (calibration, only tabular models)\n\n"
        "All thresholds for Sens@Spec=0.85"
    )
    replacement = (
        "- **Brier:** Probabilistic score (calibration, only tabular models)\n\n"
        "#### Table 3.2. Performance metrics\n"
        + TABLE_3_2.strip()
        + "\n\nAll thresholds for Sens@Spec=0.85"
    )
    return text.replace(anchor, replacement, 1)


def inject_table_4_1(text: str) -> str:
    """Insert Table 4.1 after FR bullet list."""
    anchor = (
        "- **FR-5:** Implement an HTTP interface to return predictions with supporting metadata, "
        "while the demo frontend displays inference across both snapshot and sliding-window scenarios\n\n"
        "The combination of FR-1 and FR-2"
    )
    replacement = (
        "- **FR-5:** Implement an HTTP interface to return predictions with supporting metadata, "
        "while the demo frontend displays inference across both snapshot and sliding-window scenarios\n\n"
        "#### Table 4.1. Functional requirements\n"
        + TABLE_4_1.strip()
        + "\n\nThe combination of FR-1 and FR-2"
    )
    return text.replace(anchor, replacement, 1)


def update_front_matter(text: str) -> str:
    """Replace version note, list of figures, and list of tables."""
    text = re.sub(
        r"> \*\*Document version:\*\*[^\n]+(?:\n> [^\n]+)?\n",
        VERSION_NOTE,
        text,
        count=1,
    )
    text = re.sub(
        r"## LIST OF FIGURES\n.*?(?=\n---\n\n## LIST OF TABLES)",
        LIST_OF_FIGURES.rstrip(),
        text,
        flags=re.DOTALL,
    )
    text = re.sub(
        r"## LIST OF TABLES\n.*?(?=\n---\n\n\*vii\*)",
        LIST_OF_TABLES.rstrip(),
        text,
        flags=re.DOTALL,
    )
    return text


def soften_removed_figure_refs(text: str) -> str:
    """Adjust in-text references to removed figures."""
    replacements = [
        (
            "Figures 5.1 and 5.2 summarize missingness and label imbalance.",
            "Figures 5.1 and 5.2 summarize missingness and label imbalance "
            "(additional EDA plots are in Appendix E).",
        ),
        (
            "The diagrams below (Figures 4.1 and 4.2) illustrate the system in broad strokes;",
            "Figures 4.1 and 4.2 illustrate the system in broad strokes;",
        ),
    ]
    for old, new in replacements:
        text = text.replace(old, new)
    return text


def build_compact() -> None:
    """Generate the compact thesis markdown file."""
    text = SRC.read_text(encoding="utf-8")
    text = update_front_matter(text)
    text = replace_table_2_1_2_2(text)
    text = replace_table_5_3(text)
    text = inject_table_3_2(text)
    text = inject_table_4_1(text)
    text = remove_figure_blocks(text)
    text = soften_removed_figure_refs(text)
    DST.write_text(text, encoding="utf-8")
    fig_count = len(re.findall(r"!\[Figure", text))
    table_count = len(re.findall(r"^\| Table \d+\.\d+ \|", text, re.MULTILINE))
    print(f"Wrote {DST}")
    print(f"  Figures embedded: {fig_count} (target 20)")
    print(f"  Tables in list: {table_count} (target 10)")


if __name__ == "__main__":
    build_compact()
