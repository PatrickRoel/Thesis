"""
Average-load convergence against Breukels measured data.

The measured points are loaded from the CSV files in this directory.  For each
CSV row:
  - x is the measured response: deflection (mm) or rotation (deg)
  - y is the load applied in the FEM solve: force (N) or moment (Nm)

Each marker is the mean FEM relative error over all measured rows for a given
mesh.  The shaded band shows the minimum-to-maximum error over those measured
load cases.

Two figures are generated:
  - convergence_loglog_2x2_vs_measured_bending.pdf
  - convergence_loglog_2x2_vs_measured_torsion.pdf
"""

import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter

LOCAL_KITE_FEM_SRC = "/home/jellepoland/ownCloud/phd/code/kite_fem/src"
if os.path.isdir(LOCAL_KITE_FEM_SRC) and LOCAL_KITE_FEM_SRC not in sys.path:
    sys.path.insert(0, LOCAL_KITE_FEM_SRC)

from kite_fem.FEMStructure import FEM_structure

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BEAM_LENGTH = 1.0
N_ELEMENTS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 50]

CASES = [
    {
        "diameter": 0.13,
        "pressure": 0.3,
        "bending_csv": "breukels_bending_d130_p03.csv",
        "torsion_csv": "breukels_torsion_d130_p03.csv",
        "color": "#0072B2",
        "marker": "o",
    },
    {
        "diameter": 0.18,
        "pressure": 0.2,
        "bending_csv": "breukels_bending_d180_p02.csv",
        "torsion_csv": "breukels_torsion_d180_p02.csv",
        "color": "#D55E00",
        "marker": "s",
    },
]


def load_plot_styling():
    """Load the dissertation plot styling module.

    Uses the copy vendored in this repository. A checkout of the shared
    ``dissertation_plot_styling.py`` next to the repository takes precedence
    when present, so local edits to the shared file still apply.
    """
    import importlib.util
    from pathlib import Path

    shared = Path(__file__).resolve().parents[4] / "dissertation_plot_styling.py"
    vendored = Path(__file__).resolve().parents[1] / "plot_styling.py"
    style_path = shared if shared.is_file() else vendored
    spec = importlib.util.spec_from_file_location(
        "dissertation_plot_styling", style_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


style = load_plot_styling()
style.set_plot_style()

AXIS_LABEL_FONTSIZE = 20
TICK_FONTSIZE = 20
LEGEND_FONTSIZE = 16
LEGEND_TITLE_FONTSIZE = 16


def load_measured_csv(filename: str) -> tuple[np.ndarray, np.ndarray]:
    data = np.genfromtxt(
        os.path.join(SCRIPT_DIR, filename), delimiter=",", skip_header=1
    )
    if data.ndim == 1:
        data = data.reshape(1, -1)
    measured_response = data[:, 0]
    applied_load = data[:, 1]
    return measured_response, applied_load


def case_label(case: dict) -> str:
    d_mm = int(round(case["diameter"] * 1000))
    return rf"$d={d_mm}\,\mathrm{{mm}},\ p={case['pressure']}\,\mathrm{{bar}}$"


def build_beam(n_elements: int, diameter: float, pressure: float) -> FEM_structure:
    element_length = BEAM_LENGTH / n_elements
    initial_conditions = [
        [[i * element_length, 0.0, 0.0], [0, 0, 0], 1, (i == 0)]
        for i in range(n_elements + 1)
    ]
    beam_matrix = [
        [i, i + 1, diameter, pressure, element_length] for i in range(n_elements)
    ]
    return FEM_structure(initial_conditions=initial_conditions, beam_matrix=beam_matrix)


def solve_bending(beam: FEM_structure, load: float) -> tuple[float, bool]:
    force_vector = np.zeros(beam.N)
    force_vector[-5] = -load
    converged, _ = beam.solve(
        fe=force_vector,
        max_iterations=1000,
        tolerance=1e-5,
        convergence_criteria="residual",
        step_limit=0.05,
        relax_init=0.25,
        relax_update=0.95,
        k_update=1,
        I_stiffness=25,
        print_info=False,
    )
    deflection_mm = float(-beam.coords_current[-2] * 1000)
    beam.reset()
    return deflection_mm, converged


def solve_torsion(beam: FEM_structure, load: float) -> tuple[float, bool]:
    force_vector = np.zeros(beam.N)
    force_vector[-3] = -load
    converged, _ = beam.solve(
        fe=force_vector,
        max_iterations=1000,
        tolerance=1e-5,
        convergence_criteria="residual",
        step_limit=0.25,
        relax_init=0.5,
        relax_update=0.95,
        k_update=1,
        I_stiffness=25,
        print_info=False,
    )
    rotation_deg = float(-np.rad2deg(beam.coords_rotations_current[-3]))
    beam.reset()
    return rotation_deg, converged


def relative_error(value: float, reference: float) -> float:
    return abs(value - reference) / reference * 100


def measured_data_for(case: dict, quantity: str) -> tuple[np.ndarray, np.ndarray]:
    filename = case["bending_csv"] if quantity == "bending" else case["torsion_csv"]
    return load_measured_csv(filename)


def run_quantity(case: dict, quantity: str) -> dict:
    measured_response, loads = measured_data_for(case, quantity)
    mean_errors = []
    min_errors = []
    max_errors = []
    converged_all = []

    print(
        f"\n=== {case_label(case)} | {quantity} | "
        f"{len(loads)} measured load cases ==="
    )
    for n_elements in N_ELEMENTS:
        beam = build_beam(n_elements, case["diameter"], case["pressure"])
        errors = []
        converged_flags = []

        for reference, load in zip(measured_response, loads):
            if quantity == "bending":
                fem_value, converged = solve_bending(beam, load)
            else:
                fem_value, converged = solve_torsion(beam, load)
            errors.append(relative_error(fem_value, reference))
            converged_flags.append(converged)

        errors = np.array(errors)
        mean_errors.append(float(np.mean(errors)))
        min_errors.append(float(np.min(errors)))
        max_errors.append(float(np.max(errors)))
        converged_all.append(bool(np.all(converged_flags)))

        status = "OK" if converged_all[-1] else "PARTIAL"
        print(
            f"  n={n_elements:2d}, "
            f"mean={mean_errors[-1]:.2f}%, "
            f"range={min_errors[-1]:.2f}-{max_errors[-1]:.2f}% [{status}]"
        )

    return {
        "n_elements": np.array(N_ELEMENTS),
        "mean": np.array(mean_errors),
        "min": np.array(min_errors),
        "max": np.array(max_errors),
        "converged_all": np.array(converged_all),
        "measured_response": measured_response,
        "loads": loads,
    }


def run_study() -> dict:
    return {
        case_label(case): {
            "bending": run_quantity(case, "bending"),
            "torsion": run_quantity(case, "torsion"),
        }
        for case in CASES
    }


def format_axes(ax, quantity: str):
    ax.set_xscale("log")
    ax.set_xlim(1, 50)
    ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=3))
    ax.xaxis.set_minor_formatter(NullFormatter())
    y_format = "%.0f" if quantity == "bending" else "%.4f"
    ax.yaxis.set_major_formatter(FormatStrFormatter(y_format))
    ax.grid(True, which="both", color="grey", alpha=0.35)
    ax.tick_params(labelsize=TICK_FONTSIZE)


def case_legend_title(case: dict) -> str:
    d_mm = int(round(case["diameter"] * 1000))
    p = case["pressure"]
    return rf"$d={d_mm}\,$mm, $p={p}\,$bar"


def plot_quantity_results(results: dict, quantity: str):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharex=True)

    for ax, case in zip(axes, CASES):
        data = results[case_label(case)][quantity]
        x = data["n_elements"]
        y_mean = data["mean"]
        y_min = data["min"]
        y_max = data["max"]
        all_ok = data["converged_all"]

        ax.fill_between(
            x,
            y_min,
            y_max,
            color=case["color"],
            alpha=0.18,
            linewidth=0,
            label="Measured range",
        )
        ax.plot(
            x[all_ok],
            y_mean[all_ok],
            color=case["color"],
            marker=case["marker"],
            linewidth=1.6,
            markersize=5,
            label="Mean error",
        )
        if (~all_ok).any():
            ax.scatter(
                x[~all_ok],
                y_mean[~all_ok],
                facecolors="none",
                edgecolors=case["color"],
                marker=case["marker"],
                s=46,
                linewidths=1.2,
                label="_nolegend_",
            )

        ax.set_ylabel(r"Relative error ($\%$)", fontsize=AXIS_LABEL_FONTSIZE)
        ax.set_xlabel("Number of elements", fontsize=AXIS_LABEL_FONTSIZE)
        format_axes(ax, quantity)
        ax.legend(
            fontsize=LEGEND_FONTSIZE,
            loc="upper right",
            title=case_legend_title(case),
            title_fontsize=LEGEND_TITLE_FONTSIZE,
        )

    quantity_title = "Bending" if quantity == "bending" else "Torsion"
    # fig.suptitle(
    #     f"{quantity_title}: mean FEM error over measured load cases",
    #     fontsize=11,
    # )
    fig.tight_layout()
    output_path = os.path.join(
        SCRIPT_DIR, f"convergence_loglog_2x2_vs_measured_{quantity}.pdf"
    )
    fig.savefig(output_path, bbox_inches="tight")
    print(f"\nSaved -> {output_path}")
    plt.close(fig)


def plot_results(results: dict):
    plot_quantity_results(results, "bending")
    plot_quantity_results(results, "torsion")


def main():
    results = run_study()
    plot_results(results)


if __name__ == "__main__":
    main()
