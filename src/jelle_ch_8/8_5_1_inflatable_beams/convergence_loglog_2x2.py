"""
Average-load convergence against Breukels polynomial references.

Each marker is the mean relative error over 10 nonzero load levels in the
specified pre-collapse range.  The shaded band shows the minimum-to-maximum
error over those 10 load levels.

Two figures are generated:
  - convergence_loglog_2x2_bending.pdf
  - convergence_loglog_2x2_torsion.pdf

Each figure has two columns:
  - first column: first diameter-pressure case
  - second column: second diameter-pressure case

The beam is a 1 m cantilever loaded at the free-end node.  The x-axis is the
number of elements on a logarithmic scale from 1 to 50; the y-axis is linear
relative error in percent.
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

# Breukels constants
C1, C2, C3, C4 = 6582.82, -272.43, 40852.38, 14.31
C5, C6, C7, C8 = 271865251.42, 215.93, 14021.79, -589.05
C13, C14, C15, C16 = 1467, 40.908, -191.8, 47.406
C17, C18, C19 = -17703, 358.05, 0.0918

# CASES = [
#     {
#         "label": r"$d=130\,\mathrm{mm},\ p=0.3\,\mathrm{bar}$",
#         "diameter": 0.13,
#         "pressure": 0.3,
#         "bending_max": 23.0,
#         "torsion_max": 55.0,
#         "color": "#0072B2",
#         "marker": "o",
#     },
#     {
#         "label": r"$d=180\,\mathrm{mm},\ p=0.2\,\mathrm{bar}$",
#         "diameter":0.18,
#         "pressure": 0.2,
#         "bending_max": 45.0,
#         "torsion_max": 80.0,
#         "color": "#D55E00",
#         "marker": "s",
#     },
# ]

CASES = [
    {
        "label": r"$d=130\,\mathrm{mm},\ p=0.3\,\mathrm{bar}$",
        "diameter": 0.112,  # 0.13,
        "pressure": 0.25,  # 0.3,
        "bending_max": 14.0,
        "torsion_max": 70.0,
        "color": "#0072B2",
        "marker": "o",
    },
    {
        "label": r"$d=180\,\mathrm{mm},\ p=0.2\,\mathrm{bar}$",
        "diameter": 0.202,  # 0.18,
        "pressure": 0.25,  # 0.2,
        "bending_max": 35.0,
        "torsion_max": 100.0,
        "color": "#D55E00",
        "marker": "s",
    },
]


def F_beam(p: float, r: float, v: float) -> float:
    """Breukels bending force (N) for normalized 1 m tip deflection v."""
    denom = (C1 * r + C2) * p**2 + (C3 * r**3 + C4)
    numer = (C5 * r**5 + C6) * p + (C7 * r + C8)
    return denom * (1 - np.exp(-(numer / denom) * v))


def torsion_moment(p: float, r: float, phi_deg: float) -> float:
    """Breukels torsion moment (Nm) for 1 m tip rotation phi_deg."""
    c1 = (C13 * r + C14) * p + (C15 * r + C16)
    c2 = (C17 * r**4) * np.log(p) + (C18 * r**3 + C19)
    return c1 * np.arctan(c2 * np.deg2rad(phi_deg))


def solve_monotone_reference(func, target: float, hi: float) -> float:
    """Bisection for monotone Breukels reference curves."""
    lo = 0.0
    while func(hi) < target:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if func(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def breukels_bending_reference_mm(case: dict, load: float) -> float:
    r = case["diameter"] / 2
    p = case["pressure"]
    v = solve_monotone_reference(
        lambda deflection: F_beam(p, r, deflection),
        load,
        hi=0.2,
    )
    return v * 1000


def breukels_torsion_reference_deg(case: dict, load: float) -> float:
    r = case["diameter"] / 2
    p = case["pressure"]
    return solve_monotone_reference(
        lambda rotation_deg: torsion_moment(p, r, rotation_deg),
        load,
        hi=90.0,
    )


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


def load_samples(max_load: float) -> np.ndarray:
    """Ten nonzero samples over the requested 0-to-max load interval."""
    return np.linspace(max_load / 10, max_load, 10)


def case_label(case: dict) -> str:
    d_mm = int(round(case["diameter"] * 1000))
    return rf"$d={d_mm}\,\mathrm{{mm}},\ p={case['pressure']}\,\mathrm{{bar}}$"


def run_quantity(case: dict, quantity: str) -> dict:
    max_load = case["bending_max"] if quantity == "bending" else case["torsion_max"]
    loads = load_samples(max_load)
    mean_errors = []
    min_errors = []
    max_errors = []
    converged_all = []

    print(f"\n=== {case_label(case)} | {quantity} | 10 loads up to {max_load:g} ===")
    for n_elements in N_ELEMENTS:
        beam = build_beam(n_elements, case["diameter"], case["pressure"])
        errors = []
        converged_flags = []

        for load in loads:
            if quantity == "bending":
                fem_value, converged = solve_bending(beam, load)
                reference = breukels_bending_reference_mm(case, load)
            else:
                fem_value, converged = solve_torsion(beam, load)
                reference = breukels_torsion_reference_deg(case, load)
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
    ax.tick_params(labelsize=10)


def case_legend_title(case: dict, quantity: str, subfigure_label: str) -> str:
    d_mm = int(round(case["diameter"] * 1000))
    p = case["pressure"]
    max_load = case["bending_max"] if quantity == "bending" else case["torsion_max"]
    load_label = (
        rf"$F=0\mathrm{{-}}{max_load:g}\,$N"
        if quantity == "bending"
        else rf"$M=0\mathrm{{-}}{max_load:g}\,$Nm"
    )
    return rf"{subfigure_label} $d={d_mm}\,$mm, $p={p}\,$bar, {load_label}"


def plot_quantity_results(results: dict, quantity: str):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharex=True)

    for ax, case, subfigure_label in zip(axes, CASES, ["(a)", "(b)"]):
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
            label="Load-case range",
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
                label="Partial convergence",
            )

        ax.set_ylabel("Relative error (%)")
        ax.set_xlabel("Number of elements")
        format_axes(ax, quantity)
        ax.legend(
            fontsize=8,
            loc="best",
            title=case_legend_title(case, quantity, subfigure_label),
            title_fontsize=8,
        )

    quantity_title = "Bending" if quantity == "bending" else "Torsion"
    fig.suptitle(
        f"{quantity_title}: mean FEM error over 10 load levels vs Breukels polynomial",
        fontsize=11,
    )
    fig.tight_layout()
    output_path = os.path.join(SCRIPT_DIR, f"convergence_loglog_2x2_{quantity}.pdf")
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
