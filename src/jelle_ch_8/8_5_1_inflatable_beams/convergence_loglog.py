"""
Mesh convergence for Breukels beam-test cases.

Two figures are generated:

1. convergence_loglog.pdf
   The physical-test geometry: 1.20 m tubes, loaded at x = 1.00 m from the
   clamp.  Element counts are multiples of six so the load point is a node.

2. convergence_loglog_1m_2x2.pdf
   A smoother numerical-discretisation study: 1.00 m cantilever beams loaded
   at the free-end node.  This permits a denser sweep of element counts.

The plotted quantity is the relative error with respect to the reported
Breukels test values:
  - bending: transverse displacement under 20 N
  - torsion: rotation under 30 Nm

The script records the internal collapse flag printed by kite_fem, but does
not use it as a failure condition.  The Breukels reference data for these
points are treated as valid test points.
"""

import os
import sys
from dataclasses import dataclass

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FormatStrFormatter, LogLocator, NullFormatter, ScalarFormatter

LOCAL_KITE_FEM_SRC = "/home/jellepoland/ownCloud/phd/code/kite_fem/src"
if os.path.isdir(LOCAL_KITE_FEM_SRC) and LOCAL_KITE_FEM_SRC not in sys.path:
    sys.path.insert(0, LOCAL_KITE_FEM_SRC)

from kite_fem.FEMStructure import FEM_structure


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

BENDING_LOAD = 20.0  # N
TORSION_LOAD = 30.0  # Nm
POLYNOMIAL_CASE_A_BENDING_LOAD = 10.0  # N

# Breukels constants
C1, C2, C3, C4 = 6582.82, -272.43, 40852.38, 14.31
C5, C6, C7, C8 = 271865251.42, 215.93, 14021.79, -589.05
C13, C14, C15, C16 = 1467, 40.908, -191.8, 47.406
C17, C18, C19 = -17703, 358.05, 0.0918


CASES = [
    {
        "label": r"$d=13\,\mathrm{cm},\ p=0.3\,\mathrm{bar}$",
        "diameter": 0.13,
        "pressure": 0.3,
        "target_deflection_mm": 59.0,
        "target_rotation_deg": 41.0,
        "color": "#0072B2",
        "marker": "o",
    },
    {
        "label": r"$d=18\,\mathrm{cm},\ p=0.2\,\mathrm{bar}$",
        "diameter": 0.18,
        "pressure": 0.2,
        "target_deflection_mm": 28.0,
        "target_rotation_deg": 12.5,
        "color": "#D55E00",
        "marker": "s",
    },
]


@dataclass(frozen=True)
class Study:
    name: str
    beam_length: float
    load_distance: float
    n_elements: list[int]
    output_name: str


TEST_GEOMETRY_STUDY = Study(
    name="1.20 m beam, load at x = 1.00 m",
    beam_length=1.20,
    load_distance=1.00,
    n_elements=[6, 12, 18, 24, 30, 42, 60, 84],
    output_name="convergence_loglog.pdf",
)

ONE_METER_STUDY = Study(
    name="1.00 m beam, load at free end",
    beam_length=1.00,
    load_distance=1.00,
    n_elements=[1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 50, 64, 80, 100],
    output_name="convergence_loglog_1m_2x2.pdf",
)

ONE_METER_POLYNOMIAL_STUDY = Study(
    name="1.00 m beam, load at free end; Breukels polynomial reference",
    beam_length=ONE_METER_STUDY.beam_length,
    load_distance=ONE_METER_STUDY.load_distance,
    n_elements=ONE_METER_STUDY.n_elements,
    output_name="convergence_loglog_1m_polynomial_2x2.pdf",
)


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


def breukels_polynomial_reference(case: dict, quantity: str, point: dict = None) -> float:
    """Return 1 m Breukels polynomial deflection (mm) or rotation (deg)."""
    r = case["diameter"] / 2
    p = case["pressure"]
    load = point["load"] if point is not None else BENDING_LOAD
    if quantity == "bending":
        v = solve_monotone_reference(
            lambda deflection: F_beam(p, r, deflection),
            load,
            hi=0.2,
        )
        return v * 1000
    load = point["load"] if point is not None else TORSION_LOAD
    return solve_monotone_reference(
        lambda rotation_deg: torsion_moment(p, r, rotation_deg),
        load,
        hi=90.0,
    )


def measured_reference(case: dict, quantity: str, point: dict = None) -> float:
    if quantity == "bending":
        return case["target_deflection_mm"]
    return case["target_rotation_deg"]


def load_node_index(study: Study, n_elements: int) -> int:
    """Return the load node for the requested study."""
    element_length = study.beam_length / n_elements
    node = int(round(study.load_distance / element_length))
    x_node = node * element_length
    if not np.isclose(x_node, study.load_distance, atol=1e-12):
        raise ValueError(
            f"n_elements={n_elements} does not place a node at "
            f"x={study.load_distance} m"
        )
    return node


def build_beam(
    study: Study, n_elements: int, diameter: float, pressure: float
) -> FEM_structure:
    """Build a clamped-free inflatable beam."""
    element_length = study.beam_length / n_elements
    initial_conditions = [
        [[i * element_length, 0.0, 0.0], [0, 0, 0], 1, (i == 0)]
        for i in range(n_elements + 1)
    ]
    beam_matrix = [
        [i, i + 1, diameter, pressure, element_length] for i in range(n_elements)
    ]
    return FEM_structure(initial_conditions=initial_conditions, beam_matrix=beam_matrix)


def solve_bending(
    study: Study, n_elements: int, diameter: float, pressure: float, load: float
) -> dict:
    """Apply a point load and return load-point deflection in mm."""
    beam = build_beam(study, n_elements, diameter, pressure)
    node = load_node_index(study, n_elements)
    force_vector = np.zeros(beam.N)
    force_vector[6 * node + 1] = -load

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
    collapsed_internal = any(element.collapsed for element in beam.beam_elements)
    deflection_mm = float(-beam.coords_current[3 * node + 1] * 1000)
    beam.reset()
    return {
        "ok": converged,
        "converged": converged,
        "collapsed_internal": collapsed_internal,
        "load": load,
        "value": deflection_mm,
    }


def solve_torsion(
    study: Study, n_elements: int, diameter: float, pressure: float, load: float
) -> dict:
    """Apply a point torque and return load-point twist in degrees."""
    beam = build_beam(study, n_elements, diameter, pressure)
    node = load_node_index(study, n_elements)
    force_vector = np.zeros(beam.N)
    force_vector[6 * node + 3] = -load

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
    collapsed_internal = any(element.collapsed for element in beam.beam_elements)
    rotation_deg = float(-np.rad2deg(beam.coords_rotations_current[6 * node + 3]))
    beam.reset()
    return {
        "ok": converged,
        "converged": converged,
        "collapsed_internal": collapsed_internal,
        "load": load,
        "value": rotation_deg,
    }


def relative_error(value: float, reference: float) -> float:
    return abs(value - reference) / reference * 100


def run_case(
    study: Study,
    case: dict,
    bending_load: float = BENDING_LOAD,
    torsion_load: float = TORSION_LOAD,
) -> dict:
    """Run bending and torsion sweeps for one diameter-pressure case."""
    print(f"\n=== {study.name} | {case['label']} ===")
    results = {"bending": [], "torsion": []}

    for n_elements in study.n_elements:
        element_length = study.beam_length / n_elements

        bending = solve_bending(
            study,
            n_elements,
            case["diameter"],
            case["pressure"],
            bending_load,
        )
        bending["n_elements"] = n_elements
        bending["element_length"] = element_length
        bending["error"] = relative_error(
            bending["value"], case["target_deflection_mm"]
        )
        results["bending"].append(bending)

        torsion = solve_torsion(
            study,
            n_elements,
            case["diameter"],
            case["pressure"],
            torsion_load,
        )
        torsion["n_elements"] = n_elements
        torsion["element_length"] = element_length
        torsion["error"] = relative_error(
            torsion["value"], case["target_rotation_deg"]
        )
        results["torsion"].append(torsion)

        bend_status = "OK" if bending["ok"] else "FAIL"
        tors_status = "OK" if torsion["ok"] else "FAIL"
        bend_c = ", int. collapse" if bending["collapsed_internal"] else ""
        tors_c = ", int. collapse" if torsion["collapsed_internal"] else ""
        print(
            f"  n={n_elements:3d}, L_el={element_length:.4f} m | "
            f"bend={bending['value']:.3f} mm, err={bending['error']:.2f}% "
            f"({bending_load:.0f} N) [{bend_status}{bend_c}] | "
            f"torsion={torsion['value']:.3f} deg, err={torsion['error']:.2f}% "
            f"({torsion_load:.0f} Nm) [{tors_status}{tors_c}]"
        )

    return results


def run_study(study: Study, bending_load_func=None, torsion_load_func=None) -> dict:
    if bending_load_func is None:
        bending_load_func = lambda case: BENDING_LOAD
    if torsion_load_func is None:
        torsion_load_func = lambda case: TORSION_LOAD
    return {
        case["label"]: run_case(
            study,
            case,
            bending_load=bending_load_func(case),
            torsion_load=torsion_load_func(case),
        )
        for case in CASES
    }


def add_reference_errors(all_results: dict, reference_func):
    for case in CASES:
        for quantity in ("bending", "torsion"):
            for point in all_results[case["label"]][quantity]:
                reference = reference_func(case, quantity, point)
                point["error"] = relative_error(point["value"], reference)


def format_log_x_axis(ax, ticks: list[int]):
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(ScalarFormatter())
    ax.tick_params(axis="x", which="major", labelsize=8)


def format_power_of_ten_x_axis(ax):
    ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=3))
    ax.xaxis.set_minor_formatter(NullFormatter())


def format_two_decimal_y_axis(ax):
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.tick_params(axis="y", which="major", labelleft=True)


def plot_single_quantity(
    ax,
    all_results: dict,
    study: Study,
    quantity: str,
    case: dict,
    dense_xticks: bool = True,
):
    data = all_results[case["label"]][quantity]
    n_elements = np.array([point["n_elements"] for point in data])
    errors = np.array([point["error"] for point in data])
    converged = np.array([point["converged"] for point in data])
    failed = ~converged

    ax.plot(
        n_elements[converged],
        errors[converged],
        color=case["color"],
        marker=case["marker"],
        linewidth=1.6,
        markersize=5,
        label=case["label"],
    )
    if failed.any():
        ax.scatter(
            n_elements[failed],
            errors[failed],
            facecolors="none",
            edgecolors=case["color"],
            marker="o",
            s=40,
            linewidths=1.0,
            label="No residual convergence",
        )

    ax.set_xscale("log")
    if dense_xticks:
        format_log_x_axis(ax, study.n_elements)
    else:
        format_power_of_ten_x_axis(ax)
    ax.grid(True, which="both", color="grey", alpha=0.35)


def plot_test_geometry_convergence(all_results: dict, study: Study):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    panel_specs = [
        (
            axes[0],
            "bending",
            rf"Relative error in $\delta$ under ${BENDING_LOAD:.0f}\,$N (%)",
            "(a) Bending",
        ),
        (
            axes[1],
            "torsion",
            rf"Relative error in $\varphi$ under ${TORSION_LOAD:.0f}\,$Nm (%)",
            "(b) Torsion",
        ),
    ]

    for ax, quantity, ylabel, title in panel_specs:
        for case in CASES:
            plot_single_quantity(ax, all_results, study, quantity, case)
        ax.set_xlabel("Number of elements")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8, loc="best")

    fig.suptitle(study.name, fontsize=11)
    fig.tight_layout()
    output_path = os.path.join(SCRIPT_DIR, study.output_name)
    fig.savefig(output_path, bbox_inches="tight")
    print(f"\nSaved -> {output_path}")
    plt.close(fig)


def plot_one_meter_2x2(all_results: dict, study: Study, reference_func, output_name=None):
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7), sharex=True)

    panels = [
        (axes[0, 0], "bending", CASES[0], "(a) Bending"),
        (axes[0, 1], "bending", CASES[1], "(b) Bending"),
        (axes[1, 0], "torsion", CASES[0], "(c) Torsion"),
        (axes[1, 1], "torsion", CASES[1], "(d) Torsion"),
    ]

    for ax, quantity, case, title in panels:
        plot_single_quantity(
            ax,
            all_results,
            study,
            quantity,
            case,
            dense_xticks=False,
        )
        format_two_decimal_y_axis(ax)
        load = all_results[case["label"]][quantity][0]["load"]
        load_label = rf"$F={load:.0f}\,$N" if quantity == "bending" else rf"$M={load:.0f}\,$Nm"
        ax.set_title(f"{title}, {load_label}: {case['label']}", fontsize=10)
        ax.set_ylabel(r"Relative error (%)")

    for ax in axes[1, :]:
        ax.set_xlabel("Number of elements")

    reference_label = (
        "reported test values"
        if reference_func is measured_reference
        else "Breukels polynomial values"
    )
    fig.suptitle(
        rf"{study.name}; reference: {reference_label}",
        fontsize=11,
    )
    fig.tight_layout()
    output_path = os.path.join(SCRIPT_DIR, output_name or study.output_name)
    fig.savefig(output_path, bbox_inches="tight")
    print(f"Saved -> {output_path}")
    plt.close(fig)


def main():
    test_geometry_results = run_study(TEST_GEOMETRY_STUDY)
    plot_test_geometry_convergence(test_geometry_results, TEST_GEOMETRY_STUDY)

    one_meter_results = run_study(ONE_METER_STUDY)
    add_reference_errors(one_meter_results, measured_reference)
    plot_one_meter_2x2(one_meter_results, ONE_METER_STUDY, measured_reference)

    polynomial_results = run_study(
        ONE_METER_POLYNOMIAL_STUDY,
        bending_load_func=lambda case: (
            POLYNOMIAL_CASE_A_BENDING_LOAD if case is CASES[0] else BENDING_LOAD
        ),
    )
    add_reference_errors(polynomial_results, breukels_polynomial_reference)
    plot_one_meter_2x2(
        polynomial_results,
        ONE_METER_POLYNOMIAL_STUDY,
        breukels_polynomial_reference,
    )


if __name__ == "__main__":
    main()
