"""
Generate the chapter 8.5.2 static-validation table.

The table compares the FEM and PSS/PSM hanging-test results against the
measured characteristic lengths for the three representative load cases:

    FEM case 6  <-> PSS case 1
    FEM case 9  <-> PSS case 2
    FEM case 10 <-> PSS case 3

The output is written to ``results/table_8_5_2.tex``.
"""

from __future__ import annotations

import csv
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

FEM_CASES = [6, 9, 10]
PSS_CASE_BY_FEM_CASE = {6: 1, 9: 2, 10: 3}

PRESSURE_BAR_BY_FEM_CASE = {6: 0.25, 9: 0.25, 10: 0.25}
CENTER_LOAD_KG_BY_FEM_CASE = {6: 0.0, 9: 0.0, 10: 0.0}
TIP_LOAD_KG_BY_FEM_CASE = {6: 0.0, 9: 2.0, 10: 5.0}
GRAVITY = 9.81

TABLE_CAPTION = (
    "Absolute and percentage errors of characteristic lengths for the selected "
    "static load cases, including computational times."
)
TABLE_V2_CAPTION = (
    "Absolute values and percentage errors of characteristic lengths for the "
    "selected static load cases, including computational times."
)
TABLE_LABEL = "tab:results_8_5_2"


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
RESULTS_DIR = SCRIPT_DIR / "results"
PROCESSED_DATA_DIR = SCRIPT_DIR / "processed_data"
FEM_RESULTS_DIR = PROCESSED_DATA_DIR / "fem_results"
PSS_RESULTS_DIR = PROCESSED_DATA_DIR / "psm_results"

FEM_GEOMETRY_PATH = DATA_DIR / "struc_geometry_hanging_test_fem.yaml"
PSS_GEOMETRY_PATH = DATA_DIR / "struc_geometry_hanging_test_psm.yaml"
VALIDATION_DATA_PATH = DATA_DIR / "validation_data.csv"
SOURCE_VALIDATION_DATA_PATH = (
    Path("/home/jellepoland/ownCloud/phd/code/kite_fem/examples/validation")
    / "validation_data.csv"
)

LATEX_TABLE_PATH = RESULTS_DIR / "table_8_5_2.tex"
LATEX_TABLE_V2_PATH = RESULTS_DIR / "table_8_5_2_v2.tex"
VALUES_CSV_PATH = RESULTS_DIR / "table_8_5_2_values.csv"


@dataclass(frozen=True)
class ResultColumn:
    model: str
    result_case: int
    validation_case: int
    label: str


def build_columns() -> list[ResultColumn]:
    columns = []
    for fem_case in FEM_CASES:
        columns.append(
            ResultColumn(
                model="fem",
                result_case=fem_case,
                validation_case=fem_case,
                label=f"{fem_case} FEM",
            )
        )
        columns.append(
            ResultColumn(
                model="pss",
                result_case=PSS_CASE_BY_FEM_CASE[fem_case],
                validation_case=fem_case,
                label=f"{fem_case} PSS",
            )
        )
    return columns


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def ensure_validation_data() -> None:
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


def load_timing_minutes(path: Path, load_cases: list[int]) -> dict[int, float]:
    timing = {case: np.nan for case in load_cases}
    if not path.exists():
        return timing

    with path.open("r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            try:
                case = int(float(row[0]))
                seconds = float(row[1])
            except ValueError:
                continue
            if case in timing:
                timing[case] = seconds / 60.0
    return timing


def load_npz_runtime_minutes(path: Path) -> float:
    if not path.exists():
        return np.nan
    data = np.load(path, allow_pickle=True)
    if "runtime" not in data:
        return np.nan
    return float(data["runtime"]) / 60.0


def load_npz_converged(path: Path) -> bool:
    if not path.exists():
        return False
    data = np.load(path, allow_pickle=True)
    if "converged" not in data:
        return False
    return bool(np.asarray(data["converged"]).item())


# ---------------------------------------------------------------------------
# Geometry and characteristic lengths
# ---------------------------------------------------------------------------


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


def strut_sections_from_pss_yaml(cfg: dict) -> list[list[int]]:
    sections = []
    for row in cfg.get("wing_connections", {}).get("data", []):
        if len(row) < 3:
            continue
        name = str(row[0]).lower()
        if "strut" in name:
            # PSS YAML node ids are one-based, while the saved arrays are zero-based.
            sections.append([int(row[1]) - 1, int(row[2]) - 1])
    if len(sections) < 2:
        raise ValueError("Expected at least two strut sections in the PSS YAML.")
    return sections


def extract_lengths_from_coords(coords: np.ndarray, strut_sections: list[list[int]]):
    """Return La..Li, b, LcsTL, LcsTR, matching the original Comparedata.py."""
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
    return np.asarray(phi, dtype=float)


def load_model_lengths(column: ResultColumn, strut_sections: list[list[int]]) -> np.ndarray:
    if column.model == "fem":
        result_path = FEM_RESULTS_DIR / f"load_case_{column.result_case}.npz"
        coord_key = "coords_current"
    elif column.model == "pss":
        result_path = PSS_RESULTS_DIR / f"load_case_{column.result_case}.npz"
        coord_key = "coords_final"
    else:
        raise ValueError(f"Unknown model: {column.model}")

    if not result_path.exists():
        raise FileNotFoundError(f"Missing {column.model.upper()} result: {result_path}")

    data = np.load(result_path, allow_pickle=True)
    if coord_key not in data:
        raise KeyError(f"{coord_key!r} is not available in {result_path}")
    coords = np.asarray(data[coord_key], dtype=float).reshape((-1, 3))
    return extract_lengths_from_coords(coords, strut_sections)


# ---------------------------------------------------------------------------
# Table metrics
# ---------------------------------------------------------------------------


def aggregate_errors(model_lengths: np.ndarray, validation_lengths: np.ndarray) -> dict:
    diff = model_lengths - validation_lengths

    absolute_lengths = aggregate_lengths(model_lengths)

    trailing_edge_error = float(diff[:9].sum())
    span_error = float(diff[9])
    tip_center_error = float(diff[10:12].mean())

    trailing_edge_reference = float(validation_lengths[:9].sum())
    span_reference = float(validation_lengths[9])
    tip_center_reference = float(validation_lengths[10:12].mean())

    trailing_edge_percent = 100.0 * trailing_edge_error / trailing_edge_reference
    span_percent = 100.0 * span_error / span_reference
    tip_center_percent = 100.0 * tip_center_error / tip_center_reference
    average_percent = np.mean(
        np.abs([trailing_edge_percent, span_percent, tip_center_percent])
    )

    return {
        **absolute_lengths,
        "trailing_edge_error": trailing_edge_error,
        "span_error": span_error,
        "tip_center_error": tip_center_error,
        "trailing_edge_percent": trailing_edge_percent,
        "span_percent": span_percent,
        "tip_center_percent": tip_center_percent,
        "average_percent": average_percent,
    }


def aggregate_lengths(lengths: np.ndarray) -> dict:
    return {
        "trailing_edge_length": float(lengths[:9].sum()),
        "span": float(lengths[9]),
        "tip_center_length": float(lengths[10:12].mean()),
    }


def empty_metrics() -> dict:
    return {
        "trailing_edge_length": np.nan,
        "span": np.nan,
        "tip_center_length": np.nan,
        "trailing_edge_error": np.nan,
        "span_error": np.nan,
        "tip_center_error": np.nan,
        "trailing_edge_percent": np.nan,
        "span_percent": np.nan,
        "tip_center_percent": np.nan,
        "average_percent": np.nan,
    }


def fmt(value: float, decimals: int = 1) -> str:
    if np.isnan(value):
        return "N/A"
    return f"{value:.{decimals}f}"


def fmt_signed(value: float, decimals: int = 1) -> str:
    if np.isnan(value):
        return "N/A"
    rounded = round(float(value), decimals)
    if rounded == 0.0:
        return f"{0.0:.{decimals}f}"
    return f"{rounded:+.{decimals}f}"


def fmt_force(load_kg: float) -> str:
    return str(int(round(load_kg * GRAVITY)))


def latex_row(label: str, unit: str, values: list[str]) -> str:
    return f"{label} & {unit} & " + " & ".join(values) + r" \\"


def latex_case_header_row(label: str, values: list[str]) -> str:
    cells = []
    for idx, value in enumerate(values):
        alignment = "c" if idx == len(values) - 1 else "c|"
        cells.append(rf"\multicolumn{{2}}{{{alignment}}}{{{value}}}")
    return f"{label} & & " + " & ".join(cells) + r" \\"


def latex_case_header_row_span(label: str, values: list[str], span: int) -> str:
    cells = []
    for idx, value in enumerate(values):
        alignment = "c" if idx == len(values) - 1 else "c|"
        cells.append(rf"\multicolumn{{{span}}}{{{alignment}}}{{{value}}}")
    return f"{label} & & " + " & ".join(cells) + r" \\"


def make_latex_table(
    columns: list[ResultColumn],
    metrics_by_label: dict[str, dict],
    timing_by_label: dict[str, float],
) -> str:
    table_cols = "ll|" + "|".join("ll" for _ in FEM_CASES)
    load_case_labels = [str(case) for case in FEM_CASES]
    pressure_labels = [
        rf"${PRESSURE_BAR_BY_FEM_CASE[case]:.2f}\,\unit{{bar}}$"
        for case in FEM_CASES
    ]
    tip_load_labels = [
        rf"${fmt_force(TIP_LOAD_KG_BY_FEM_CASE[case])}\,\unit{{N}}$"
        for case in FEM_CASES
    ]
    model_labels = ["FEM" if column.model == "fem" else "PSM" for column in columns]

    rows = [
        r"\begin{table}[h]",
        r"\centering",
        rf"\caption{{{TABLE_CAPTION}}}",
        rf"\label{{{TABLE_LABEL}}}",
        rf"\begin{{tabular}}{{{table_cols}}}",
        r"\hline",
        "",
        latex_case_header_row("Load case", load_case_labels),
        latex_case_header_row("Pressure", pressure_labels),
        latex_case_header_row(r"$F_\mathrm{tip}$", tip_load_labels),
        latex_row("Model", "", model_labels) + r" \hline",
        latex_row(
            "Computational time",
            r"{(}$\unit{min}${)}",
            [fmt(timing_by_label[column.label], decimals=2) for column in columns],
        ),
        latex_row(
            "Trailing-edge error",
            r"{(}$\unit{m}${)}",
            [
                fmt_signed(metrics_by_label[column.label]["trailing_edge_error"])
                for column in columns
            ],
        ),
        latex_row(
            "Span error",
            r"{(}$\unit{m}${)}",
            [
                fmt_signed(metrics_by_label[column.label]["span_error"])
                for column in columns
            ],
        ),
        latex_row(
            "Tip-center error",
            r"{(}$\unit{m}${)}",
            [
                fmt_signed(metrics_by_label[column.label]["tip_center_error"])
                for column in columns
            ],
        ),
        latex_row(
            "Trailing-edge error",
            r"{(}$\unit{\%}${)}",
            [
                fmt_signed(metrics_by_label[column.label]["trailing_edge_percent"])
                for column in columns
            ],
        ),
        latex_row(
            "Span error",
            r"{(}$\unit{\%}${)}",
            [
                fmt_signed(metrics_by_label[column.label]["span_percent"])
                for column in columns
            ],
        ),
        latex_row(
            "Tip-center error",
            r"{(}$\unit{\%}${)}",
            [
                fmt_signed(metrics_by_label[column.label]["tip_center_percent"])
                for column in columns
            ],
        ),
        latex_row(
            "Average error",
            r"{(}$\unit{\%}${)}",
            [fmt(metrics_by_label[column.label]["average_percent"]) for column in columns],
        )
        + r" \hline",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(rows)


def make_latex_table_v2(
    columns: list[ResultColumn],
    metrics_by_label: dict[str, dict],
    timing_by_label: dict[str, float],
    validation_lengths: np.ndarray,
) -> str:
    table_cols = "ll|" + "|".join("lll" for _ in FEM_CASES)
    tip_load_labels = [
        rf"${fmt_force(TIP_LOAD_KG_BY_FEM_CASE[case])}\,\unit{{N}}$"
        for case in FEM_CASES
    ]
    model_labels = ["Photo", "FEM", "PSM"] * len(FEM_CASES)

    column_by_case_model = {
        (column.validation_case, column.model): column for column in columns
    }

    def case_triplets(metric_key: str, formatter=fmt) -> list[str]:
        values = []
        for case in FEM_CASES:
            photo_metrics = aggregate_lengths(validation_lengths[case - 1])
            fem_column = column_by_case_model[(case, "fem")]
            pss_column = column_by_case_model[(case, "pss")]
            values.extend(
                [
                    formatter(photo_metrics[metric_key]),
                    formatter(metrics_by_label[fem_column.label][metric_key]),
                    formatter(metrics_by_label[pss_column.label][metric_key]),
                ]
            )
        return values

    def timing_triplets() -> list[str]:
        values = []
        for case in FEM_CASES:
            fem_column = column_by_case_model[(case, "fem")]
            pss_column = column_by_case_model[(case, "pss")]
            values.extend(
                [
                    "N/A",
                    fmt(timing_by_label[fem_column.label], decimals=2),
                    fmt(timing_by_label[pss_column.label], decimals=2),
                ]
            )
        return values

    def error_triplets(metric_key: str, formatter=fmt_signed) -> list[str]:
        values = []
        for case in FEM_CASES:
            fem_column = column_by_case_model[(case, "fem")]
            pss_column = column_by_case_model[(case, "pss")]
            values.extend(
                [
                    "N/A",
                    formatter(metrics_by_label[fem_column.label][metric_key]),
                    formatter(metrics_by_label[pss_column.label][metric_key]),
                ]
            )
        return values

    rows = [
        r"\begin{table}[ht!]",
        r"\centering",
        rf"\caption{{{TABLE_V2_CAPTION}}}",
        rf"\label{{{TABLE_LABEL}}}",
        rf"\begin{{tabular}}{{{table_cols}}}",
        r"\hline",
        latex_case_header_row_span(r"$F_\mathrm{tip}$", tip_load_labels, span=3),
        latex_row("Model", "", model_labels) + r" \hline",
        latex_row(
            "Computational time",
            r"{(}$\unit{min}${)}",
            timing_triplets(),
        ),
        latex_row(
            "Trailing-edge length",
            r"{(}$\unit{m}${)}",
            case_triplets("trailing_edge_length"),
        ),
        latex_row(
            "Span",
            r"{(}$\unit{m}${)}",
            case_triplets("span"),
        ),
        latex_row(
            "Tip-center length",
            r"{(}$\unit{m}${)}",
            case_triplets("tip_center_length"),
        ),
        latex_row(
            "Trailing-edge error",
            r"{(}$\unit{\%}${)}",
            error_triplets("trailing_edge_percent"),
        ),
        latex_row(
            "Span error",
            r"{(}$\unit{\%}${)}",
            error_triplets("span_percent"),
        ),
        latex_row(
            "Tip-center error",
            r"{(}$\unit{\%}${)}",
            error_triplets("tip_center_percent"),
        ),
        latex_row(
            "Average error",
            r"{(}$\unit{\%}${)}",
            error_triplets("average_percent", formatter=fmt),
        )
        + r" \hline",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(rows)


def write_values_csv(
    columns: list[ResultColumn],
    model_lengths_by_label: dict[str, np.ndarray],
    metrics_by_label: dict[str, dict],
    timing_by_label: dict[str, float],
) -> None:
    header = [
        "column",
        "model",
        "result_case",
        "validation_case",
        "runtime_min",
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
        "trailing_edge_length_m",
        "span_m",
        "tip_center_length_m",
        "trailing_edge_error_m",
        "span_error_m",
        "tip_center_error_m",
        "trailing_edge_error_percent",
        "span_error_percent",
        "tip_center_error_percent",
        "average_error_percent",
    ]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with VALUES_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for column in columns:
            label = column.label
            metrics = metrics_by_label[label]
            writer.writerow(
                [
                    label,
                    column.model,
                    column.result_case,
                    column.validation_case,
                    timing_by_label[label],
                    *model_lengths_by_label[label],
                    metrics["trailing_edge_length"],
                    metrics["span"],
                    metrics["tip_center_length"],
                    metrics["trailing_edge_error"],
                    metrics["span_error"],
                    metrics["tip_center_error"],
                    metrics["trailing_edge_percent"],
                    metrics["span_percent"],
                    metrics["tip_center_percent"],
                    metrics["average_percent"],
                ]
            )


def main() -> None:
    ensure_validation_data()

    fem_sections = strut_sections_from_fem_yaml(load_yaml(FEM_GEOMETRY_PATH))
    pss_sections = strut_sections_from_pss_yaml(load_yaml(PSS_GEOMETRY_PATH))
    validation_lengths = load_validation_lengths(VALIDATION_DATA_PATH)
    fem_timing = load_timing_minutes(FEM_RESULTS_DIR / "timing.csv", FEM_CASES)

    columns = build_columns()
    model_lengths_by_label = {}
    metrics_by_label = {}
    timing_by_label = {}

    for column in columns:
        if column.model == "pss":
            pss_path = PSS_RESULTS_DIR / f"load_case_{column.result_case}.npz"
            if not load_npz_converged(pss_path):
                model_lengths_by_label[column.label] = np.full(12, np.nan)
                metrics_by_label[column.label] = empty_metrics()
                timing_by_label[column.label] = np.nan
                print(
                    "[table_8_5_2] skipping "
                    f"{column.label}: PSS result case {column.result_case} did not converge"
                )
                continue

        sections = fem_sections if column.model == "fem" else pss_sections
        model_lengths = load_model_lengths(column, sections)
        validation_row = validation_lengths[column.validation_case - 1]

        model_lengths_by_label[column.label] = model_lengths
        metrics_by_label[column.label] = aggregate_errors(model_lengths, validation_row)

        if column.model == "fem":
            timing_by_label[column.label] = fem_timing[column.result_case]
        else:
            pss_path = PSS_RESULTS_DIR / f"load_case_{column.result_case}.npz"
            timing_by_label[column.label] = load_npz_runtime_minutes(pss_path)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_TABLE_PATH.write_text(
        make_latex_table(columns, metrics_by_label, timing_by_label),
        encoding="utf-8",
    )
    LATEX_TABLE_V2_PATH.write_text(
        make_latex_table_v2(
            columns, metrics_by_label, timing_by_label, validation_lengths
        ),
        encoding="utf-8",
    )
    write_values_csv(columns, model_lengths_by_label, metrics_by_label, timing_by_label)

    print(f"[table_8_5_2] wrote {LATEX_TABLE_PATH}")
    print(f"[table_8_5_2] wrote {LATEX_TABLE_V2_PATH}")
    print(f"[table_8_5_2] wrote {VALUES_CSV_PATH}")


if __name__ == "__main__":
    main()
