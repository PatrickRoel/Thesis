import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

LOCAL_KITE_FEM_SRC = "/home/jellepoland/ownCloud/phd/code/kite_fem/src"
if os.path.isdir(LOCAL_KITE_FEM_SRC) and LOCAL_KITE_FEM_SRC not in sys.path:
    sys.path.insert(0, LOCAL_KITE_FEM_SRC)

from kite_fem.FEMStructure import FEM_structure


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PRESSURE = 0.25
REFERENCE_LENGTH = 1.0
LENGTHS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
MIN_ELEMENT_LENGTH = 0.05

COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
MARKERS = ["o", "s", "^", "D", "v", "P"]


def make_n_list(length: float, min_element_length: float = MIN_ELEMENT_LENGTH) -> list:
    n_max = int(round(length / min_element_length))
    base = [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 25, 30, 40, 50]
    return sorted(set([n for n in base if n <= n_max] + [n_max]))


def scaled_tip_load(length: float, reference_tip_load: float) -> float:
    return reference_tip_load * REFERENCE_LENGTH / length


def build_beam(length: float, n_elements: int, diameter: float) -> FEM_structure:
    element_length = length / n_elements
    initial_conditions = [
        [[i * element_length, 0.0, 0.0], [0, 0, 0], 1, (i == 0)]
        for i in range(n_elements + 1)
    ]
    beam_matrix = [
        [i, i + 1, diameter, PRESSURE, element_length] for i in range(n_elements)
    ]
    return FEM_structure(initial_conditions=initial_conditions, beam_matrix=beam_matrix)


def solve_tip_deflection(length: float, n_elements: int, diameter: float, tip_load: float):
    beam = build_beam(length, n_elements, diameter)
    force_vector = np.zeros(beam.N)
    force_vector[1::6][-1] = -tip_load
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
    collapsed = any(element.collapsed for element in beam.beam_elements)
    deflection_mm = float(-beam.coords_current[-2] * 1000)
    beam.reset()
    return {
        "ok": converged and not collapsed,
        "converged": converged,
        "collapsed": collapsed,
        "deflection_mm": deflection_mm,
    }


def run_study(diameter: float, reference_tip_load: float) -> dict:
    all_results = {}
    for length in LENGTHS:
        tip_load = scaled_tip_load(length, reference_tip_load)
        length_results = []
        print(f"  Beam length = {length:.2f} m, F_tip = {tip_load:.2f} N")
        for n_elements in make_n_list(length):
            element_length = length / n_elements
            result = solve_tip_deflection(length, n_elements, diameter, tip_load)
            result.update(
                {
                    "element_length": element_length,
                    "n_elements": n_elements,
                    "tip_load": tip_load,
                }
            )
            if result["ok"]:
                status = "OK"
            elif result["collapsed"]:
                status = "COLL"
            else:
                status = "FAIL"
            print(
                f"    n={n_elements:2d}  L_el={element_length:.3f} m  "
                f"delta={result['deflection_mm']:.2f} mm  [{status}]"
            )
            length_results.append(result)
        all_results[length] = length_results
    return all_results


def add_error(results: dict):
    reference_results = [
        result
        for result in results[REFERENCE_LENGTH]
        if result["ok"]
    ]
    if not reference_results:
        reference_normalized_deflection = np.nan
    else:
        finest_reference = min(
            reference_results, key=lambda result: result["element_length"]
        )
        reference_normalized_deflection = (
            finest_reference["deflection_mm"] / REFERENCE_LENGTH**2
        )

    for length, length_results in results.items():
        for result in length_results:
            normalized_deflection = result["deflection_mm"] / length**2
            if np.isnan(reference_normalized_deflection):
                result["relative_error"] = np.nan
            else:
                result["relative_error"] = (
                    abs(normalized_deflection - reference_normalized_deflection)
                    / reference_normalized_deflection
                    * 100
                )


def plot_results(diameter: float, reference_tip_load: float, results: dict, output_name: str):
    diameter_mm = int(round(diameter * 1000))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle(
        r"Tip load scaled for constant root moment: "
        r"$F_\mathrm{tip}(L)=F_\mathrm{ref}L_\mathrm{ref}/L$",
        fontsize=11,
    )

    for length, color, marker in zip(LENGTHS, COLORS, MARKERS):
        length_results = results[length]
        element_lengths = np.array([result["element_length"] for result in length_results])
        deflections = np.array([result["deflection_mm"] for result in length_results])
        errors = np.array([result["relative_error"] for result in length_results])
        ok = np.array([result["ok"] for result in length_results])
        collapsed = np.array([result["collapsed"] for result in length_results])
        failed = ~ok & ~collapsed
        tip_load = length_results[0]["tip_load"]
        label = rf"$L={length:.2f}\,$m, $F={tip_load:.1f}\,$N"

        axes[0].plot(
            element_lengths[ok],
            deflections[ok],
            color=color,
            marker=marker,
            linewidth=1.5,
            markersize=5,
            label=label,
        )
        axes[1].plot(
            element_lengths[ok],
            errors[ok],
            color=color,
            marker=marker,
            linewidth=1.5,
            markersize=5,
            label=label,
        )

        if collapsed.any():
            axes[0].scatter(
                element_lengths[collapsed],
                deflections[collapsed],
                color=color,
                marker="x",
                s=38,
                linewidths=1.2,
            )
            collapse_marker_y = max(1.0, np.nanmax(errors[ok]) * 1.08) if ok.any() else 1.0
            axes[1].scatter(
                element_lengths[collapsed],
                np.full_like(element_lengths[collapsed], collapse_marker_y),
                color=color,
                marker="x",
                s=38,
                linewidths=1.2,
            )

        if failed.any():
            axes[0].scatter(
                element_lengths[failed],
                deflections[failed],
                facecolors="none",
                edgecolors=color,
                marker="o",
                s=34,
                linewidths=1.0,
            )

    axes[0].set_ylabel(r"Tip deflection $\delta_\mathrm{tip}$ (mm)")
    axes[1].set_ylabel(r"Error in $\delta_\mathrm{tip}/L^2$ (%)")
    for ax in axes:
        ax.set_xlabel(r"Element length $L_\mathrm{el}$ (m)")
        ax.set_title(
            rf"$d = {diameter_mm}\,$mm, $p = {PRESSURE}\,$bar, "
            rf"$L_\mathrm{{ref}} = {REFERENCE_LENGTH:.1f}\,$m"
        )
        ax.grid(True, alpha=0.5)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)

    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[i],
            marker=MARKERS[i],
            linewidth=1.5,
            markersize=5,
            label=(
                rf"$L={length:.2f}\,$m, "
                rf"$F={scaled_tip_load(length, reference_tip_load):.1f}\,$N"
            ),
        )
        for i, length in enumerate(LENGTHS)
    ]
    handles.append(Line2D([0], [0], color="black", marker="x", ls="", label="Collapsed"))
    for ax in axes:
        ax.legend(handles=handles, fontsize=8, loc="upper right")

    fig.tight_layout()
    output_path = os.path.join(SCRIPT_DIR, output_name)
    fig.savefig(output_path, bbox_inches="tight")
    print(f"\nFigure saved to {output_path}")
    plt.close(fig)


def create_element_length_study(diameter: float, reference_tip_load: float, output_name: str):
    diameter_mm = int(round(diameter * 1000))
    print(
        f"\n=== Element-length study: d={diameter_mm} mm, "
        f"p={PRESSURE} bar, F_ref={reference_tip_load:.1f} N ==="
    )
    results = run_study(diameter, reference_tip_load)
    add_error(results)
    plot_results(diameter, reference_tip_load, results, output_name)
