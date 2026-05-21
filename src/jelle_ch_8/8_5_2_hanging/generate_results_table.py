"""
Generate the FEM static-validation results table.

This is a chapter-local version of the validation post-processing from:

    /home/jellepoland/ownCloud/phd/code/kite_fem/examples/validation/Comparedata.py

It reads FEM results from ``processed_data/fem_results``, compares characteristic
lengths against ``data/validation_data.csv``, and writes a LaTeX table to
``results/fem_results_table.tex``.
"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# Base directories
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
PROCESSED_DATA_DIR = SCRIPT_DIR / "processed_data"
RESULTS_DIR = SCRIPT_DIR / "results"

# Input files
FEM_GEOMETRY_PATH = DATA_DIR / "struc_geometry_hanging_test_fem.yaml"
VALIDATION_DATA_PATH = DATA_DIR / "validation_data.csv"
FEM_RESULTS_DIR = PROCESSED_DATA_DIR / "fem_results"
FEM_TIMING_CSV_PATH = FEM_RESULTS_DIR / "timing.csv"

# Optional fallback input copied into DATA_DIR when validation_data.csv is absent.
SOURCE_VALIDATION_DATA_PATH = (
    Path("/home/jellepoland/ownCloud/phd/code/kite_fem/examples/validation")
    / "validation_data.csv"
)

# Output files
MODEL_RESULTS_CSV_PATH = RESULTS_DIR / "fem_model_results.csv"
LATEX_TABLE_PATH = RESULTS_DIR / "fem_results_table.tex"


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

MODEL = "fem"
LOAD_CASES = list(range(1, 11))
PRESSURES_BAR = [0.15] * 5 + [0.25] * 5
CENTER_LOADS_KG = [0.0, 9.7, 25.2, 0.0, 0.0, 0.0, 9.7, 25.2, 0.0, 0.0]
TIP_LOADS_KG = [0.0, 0.0, 0.0, 2.0, 5.0, 0.0, 0.0, 0.0, 2.0, 5.0]
GRAVITY = 9.81

TABLE_CAPTION = (
    "Absolute and percentage errors of characteristic lengths for the various "
    "static load cases, including computational times."
)
TABLE_LABEL = "tab:results"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def ensure_validation_data():
    """Copy validation data from the kite_fem validation folder if needed."""
    if VALIDATION_DATA_PATH.exists():
        return
    if not SOURCE_VALIDATION_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing {VALIDATION_DATA_PATH} and source {SOURCE_VALIDATION_DATA_PATH}"
        )
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SOURCE_VALIDATION_DATA_PATH, VALIDATION_DATA_PATH)


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_validation_lengths(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", skiprows=1)[:, 1:]


def load_timing_minutes(path: Path, load_cases: list[int]) -> list[float]:
    timing = {case: np.nan for case in load_cases}
    if not path.exists():
        return [timing[case] for case in load_cases]

    with path.open("r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            try:
                case = int(float(row[0]))
                seconds = float(row[1])
            except ValueError:
                continue
            timing[case] = seconds / 60.0
    return [timing[case] for case in load_cases]


def strut_sections_from_fem_yaml(cfg: dict) -> list[list[int]]:
    sections = []
    for row in cfg.get("strut_tubes", {}).get("data", []):
        if len(row) > 6 and isinstance(row[6], list):
            sections.append([int(node_id) for node_id in row[6]])
        else:
            sections.append([int(row[1]), int(row[2])])
    if len(sections) < 2:
        raise ValueError("Expected at least two strut sections in the FEM YAML.")
    return sections


# ---------------------------------------------------------------------------
# Characteristic lengths
# ---------------------------------------------------------------------------


def extract_lengths_from_coords(coords: np.ndarray, strut_sections: list[list[int]]):
    """Return La..Li, b, LcsTL, LcsTR, matching Comparedata.py."""
    phi = []

    te_ids = np.array([section[-1] for section in strut_sections], dtype=int)[::-1]
    le_ids = np.array([section[0] for section in strut_sections], dtype=int)

    for id1, id2 in zip(te_ids[:-1], te_ids[1:]):
        phi.append(float(np.linalg.norm(coords[id1] - coords[id2])))

    span = float(np.linalg.norm(coords[te_ids[0]] - coords[te_ids[-1]]))
    phi.append(span)

    middle_idx = len(le_ids) // 2
    left_le_id = le_ids[middle_idx]
    right_le_id = le_ids[middle_idx - 1]

    right = float(np.linalg.norm(coords[right_le_id] - coords[te_ids[-1]]))
    left = float(np.linalg.norm(coords[left_le_id] - coords[te_ids[0]]))
    phi.append(right)
    phi.append(left)
    return phi


def compute_model_lengths(strut_sections: list[list[int]]) -> np.ndarray:
    rows = []
    for load_case in LOAD_CASES:
        result_path = FEM_RESULTS_DIR / f"load_case_{load_case}.npz"
        if not result_path.exists():
            raise FileNotFoundError(f"Missing FEM result: {result_path}")
        data = np.load(result_path, allow_pickle=True)
        coords = np.asarray(data["coords_current"], dtype=float).reshape((-1, 3))
        rows.append(extract_lengths_from_coords(coords, strut_sections))
    return np.asarray(rows, dtype=float)


def write_model_results_csv(model_lengths: np.ndarray):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    header = [
        "Load case",
        "La",
        "Lb",
        "Lc",
        "Ld",
        "Le",
        "Lf",
        "Lg",
        "Lh",
        "Li",
        "b",
        "LcsTL",
        "LcsTR",
    ]
    with MODEL_RESULTS_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for load_case, values in zip(LOAD_CASES, model_lengths):
            writer.writerow([load_case, *values])


# ---------------------------------------------------------------------------
# Table metrics
# ---------------------------------------------------------------------------


def aggregate_errors(model_lengths: np.ndarray, validation_lengths: np.ndarray):
    diff = model_lengths - validation_lengths

    trailing_edge_error = diff[:, :9].sum(axis=1)
    span_error = diff[:, 9]
    tip_center_error = diff[:, 10:12].mean(axis=1)

    trailing_edge_reference = validation_lengths[:, :9].sum(axis=1)
    span_reference = validation_lengths[:, 9]
    tip_center_reference = validation_lengths[:, 10:12].mean(axis=1)

    trailing_edge_percent = 100.0 * trailing_edge_error / trailing_edge_reference
    span_percent = 100.0 * span_error / span_reference
    tip_center_percent = 100.0 * tip_center_error / tip_center_reference
    average_percent = np.mean(
        np.abs(
            np.vstack([trailing_edge_percent, span_percent, tip_center_percent])
        ),
        axis=0,
    )

    return {
        "trailing_edge_error": trailing_edge_error,
        "span_error": span_error,
        "tip_center_error": tip_center_error,
        "trailing_edge_percent": trailing_edge_percent,
        "span_percent": span_percent,
        "tip_center_percent": tip_center_percent,
        "average_percent": average_percent,
    }


def fmt(values, decimals=1):
    formatted = []
    for value in values:
        if np.isnan(value):
            formatted.append("--")
        else:
            formatted.append(f"{value:.{decimals}f}")
    return formatted


def fmt_int_forces(loads_kg):
    return [str(int(round(load * GRAVITY))) for load in loads_kg]


def latex_row(label: str, unit: str, values: list[str]) -> str:
    return f"{label} & {unit} & " + " & ".join(values) + r" \\"


def make_latex_table(metrics: dict, timing_minutes: list[float]) -> str:
    load_cases = [str(case) for case in LOAD_CASES]
    pressure = [f"{p:.2f}" for p in PRESSURES_BAR]

    rows = [
        r"\begin{table}[h]",
        r"\centering",
        rf"\caption{{{TABLE_CAPTION}}}",
        rf"\label{{{TABLE_LABEL}}}",
        r"\begin{tabular}{llllllllllll}",
        r"\hline",
        "",
        latex_row("Load case", "", load_cases) + r" \hline",
        latex_row("Pressure", r"{(}$\unit{bar}${)}", pressure),
        latex_row("Center load", r"{(}$\unit{N}${)}", fmt_int_forces(CENTER_LOADS_KG)),
        latex_row("Tip load", r"{(}$\unit{N}${)}", fmt_int_forces(TIP_LOADS_KG)),
        latex_row("Computational time", r"{(}$\unit{min}${)}", fmt(timing_minutes)),
        latex_row("Trailing-edge error", r"{(}$\unit{m}${)}", fmt(metrics["trailing_edge_error"])),
        latex_row("Span error", r"{(}$\unit{m}${)}", fmt(metrics["span_error"])),
        latex_row("Tip-center error", r"{(}$\unit{m}${)}", fmt(metrics["tip_center_error"])),
        latex_row("Trailing-edge error", r"{(}$\unit{\%}${)}", fmt(metrics["trailing_edge_percent"])),
        latex_row("Span error", r"{(}$\unit{\%}${)}", fmt(metrics["span_percent"])),
        latex_row("Tip-center error", r"{(}$\unit{\%}${)}", fmt(metrics["tip_center_percent"])),
        latex_row("Average error", r"{(}$\unit{\%}${)}", fmt(metrics["average_percent"]))
        + r" \hline",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(rows)


def main():
    ensure_validation_data()
    cfg = load_yaml(FEM_GEOMETRY_PATH)
    strut_sections = strut_sections_from_fem_yaml(cfg)

    model_lengths = compute_model_lengths(strut_sections)
    validation_lengths = load_validation_lengths(VALIDATION_DATA_PATH)
    if model_lengths.shape != validation_lengths.shape:
        raise ValueError(
            f"Model lengths shape {model_lengths.shape} does not match validation "
            f"shape {validation_lengths.shape}."
        )

    write_model_results_csv(model_lengths)
    metrics = aggregate_errors(model_lengths, validation_lengths)
    timing_minutes = load_timing_minutes(FEM_TIMING_CSV_PATH, LOAD_CASES)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_TABLE_PATH.write_text(make_latex_table(metrics, timing_minutes), encoding="utf-8")

    print(f"[generate_results_table] wrote {MODEL_RESULTS_CSV_PATH}")
    print(f"[generate_results_table] wrote {LATEX_TABLE_PATH}")


if __name__ == "__main__":
    main()
