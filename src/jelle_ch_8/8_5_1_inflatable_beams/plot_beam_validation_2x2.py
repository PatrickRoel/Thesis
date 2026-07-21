"""
FEM vs Breukels validation for the original beam-test parameter range.

Layout:
  - first row: bending force vs tip deflection
  - second row: torsion moment vs tip rotation
  - first column: d = 130 mm, p = 0.3 bar
  - second column: d = 180 mm, p = 0.2 bar

All FEM solves use a single 1 m cantilever beam, matching the Breukels
polynomial reference length used by the inflatable-beam implementation.
"""

import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np

LOCAL_KITE_FEM_SRC = "/home/jellepoland/ownCloud/phd/code/kite_fem/src"
if os.path.isdir(LOCAL_KITE_FEM_SRC) and LOCAL_KITE_FEM_SRC not in sys.path:
    sys.path.insert(0, LOCAL_KITE_FEM_SRC)

from kite_fem.FEMStructure import FEM_structure

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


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

BREUKELS_COLOR = "#0072B2"
MEASUREMENT_COLOR = "#D55E00"
FEM_COLOR = "black"
FEM_MARKER = "x"
AXIS_LABEL_FONTSIZE = 20
TICK_FONTSIZE = 20
LEGEND_FONTSIZE = 16
LEGEND_TITLE_FONTSIZE = 16
COLLAPSE_LABEL_FONTSIZE = 18

# Breukels constants
C1, C2, C3, C4 = 6582.82, -272.43, 40852.38, 14.31
C5, C6, C7, C8 = 271865251.42, 215.93, 14021.79, -589.05
C9, C10, C11, C12 = 322.55, 0.0239, 5.3833, 0.0461
C13, C14, C15, C16 = 1467, 40.908, -191.8, 47.406
C17, C18, C19 = -17703, 358.05, 0.0918

CASES = [
    {
        "d": 0.13,
        "p": 0.3,
        "sub": "(a)",
        "color": "#0072B2",
        "bending_csv": "breukels_bending_d130_p03.csv",
        "torsion_csv": "breukels_torsion_d130_p03.csv",
    },
    {
        "d": 0.18,
        "p": 0.2,
        "sub": "(b)",
        "color": "#D55E00",
        "bending_csv": "breukels_bending_d180_p02.csv",
        "torsion_csv": "breukels_torsion_d180_p02.csv",
    },
]

# CASES = [
#     {"d": 0.112, "p": 0.25, "sub": "(a)", "color": "#0072B2"},
#     {"d": 0.202, "p": 0.25, "sub": "(b)", "color": "#D55E00"},
# ]


def F_beam(p: float, r: float, v: np.ndarray) -> np.ndarray:
    """Breukels bending force (N) for normalized tip deflection v."""
    denom = (C1 * r + C2) * p**2 + (C3 * r**3 + C4)
    numer = (C5 * r**5 + C6) * p + (C7 * r + C8)
    return denom * (1 - np.exp(-(numer / denom) * v))


def v_collapse(p: float, r: float) -> float:
    """Breukels collapse threshold for normalized tip deflection."""
    return (C9 * r**4 + C10) * p + C11 * r**2 + C12


def torsion(p: float, r: float, phi_deg: np.ndarray) -> np.ndarray:
    """Breukels torsion moment (Nm) for tip rotation phi_deg."""
    c1 = (C13 * r + C14) * p + (C15 * r + C16)
    c2 = (C17 * r**4) * np.log(p) + (C18 * r**3 + C19)
    return c1 * np.arctan(c2 * np.deg2rad(phi_deg))


def load_measured_data(filename: str) -> tuple[np.ndarray, np.ndarray]:
    """Load measured x/y points from a two-column CSV file."""
    path = os.path.join(SCRIPT_DIR, filename)
    data = np.genfromtxt(path, delimiter=",", skip_header=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data[:, 0], data[:, 1]


def make_beam(d: float, p: float) -> FEM_structure:
    """Single-element 1 m cantilever beam."""
    initial_conditions = [
        [[0.0, 0.0, 0.0], [0, 0, 0], 1, True],
        [[1.0, 0.0, 0.0], [0, 0, 0], 1, False],
    ]
    beam_matrix = [[0, 1, d, p, 1.0]]
    return FEM_structure(initial_conditions=initial_conditions, beam_matrix=beam_matrix)


def solve_bending(beam: FEM_structure, tip_force: float) -> tuple[float, bool]:
    """Apply transverse tip force and return (deflection_mm, collapsed)."""
    force_vector = np.zeros(beam.N)
    force_vector[1::6][-1] = -tip_force
    beam.solve(
        fe=force_vector,
        max_iterations=1000,
        tolerance=1e-5,
        step_limit=0.25,
        relax_init=0.5,
        relax_update=0.95,
        k_update=1,
        I_stiffness=25,
        print_info=False,
    )
    deflection_mm = float(-beam.coords_current[-2] * 1000)
    collapsed = any(element.collapsed for element in beam.beam_elements)
    beam.reset()
    return deflection_mm, collapsed


def solve_torsion(beam: FEM_structure, tip_moment: float) -> float:
    """Apply torsional tip moment and return rotation in degrees."""
    force_vector = np.zeros(beam.N)
    force_vector[3::6][-1] = -tip_moment
    beam.solve(
        fe=force_vector,
        max_iterations=1000,
        tolerance=1e-5,
        step_limit=0.5,
        relax_init=1.0,
        relax_update=0.95,
        k_update=1,
        I_stiffness=25,
        print_info=False,
    )
    rotation_deg = float(-np.rad2deg(beam.coords_rotations_current[-3]))
    beam.reset()
    return rotation_deg


def set_dynamic_limits(ax, x_values, y_values, x_origin=True, y_origin=True):
    """Set padded axis limits from finite data values."""
    x_values = np.asarray(x_values, dtype=float)
    y_values = np.asarray(y_values, dtype=float)
    x_values = x_values[np.isfinite(x_values)]
    y_values = y_values[np.isfinite(y_values)]

    x_max = float(np.max(x_values))
    y_max = float(np.max(y_values))
    x_pad = 0.05 * x_max if x_max > 0 else 1.0
    y_pad = 0.05 * y_max if y_max > 0 else 1.0

    ax.set_xlim(0 if x_origin else float(np.min(x_values)) - x_pad, x_max + x_pad)
    ax.set_ylim(0 if y_origin else float(np.min(y_values)) - y_pad, y_max + y_pad)


def add_collapse_zone(ax, collapse_deflection_mm: float):
    """Shade the post-collapse bending regime."""
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    if collapse_deflection_mm >= x_max:
        return

    ax.axvspan(
        collapse_deflection_mm,
        x_max,
        color="0.85",
        alpha=0.75,
        zorder=0,
        linewidth=0,
    )
    ax.text(
        0.51 * (collapse_deflection_mm + x_max),
        y_min + 0.8 * (y_max - y_min),
        "collapsed",
        color="0.25",
        fontsize=COLLAPSE_LABEL_FONTSIZE,
        ha="center",
        va="center",
        rotation=90,
    )


def plot_case(ax_bending, ax_torsion, case: dict):
    d = case["d"]
    p = case["p"]
    r = d / 2
    d_mm = int(round(d * 1000))

    v_col = v_collapse(p, r)
    v_pre_collapse = np.linspace(0, v_col, 400)
    F_pre_collapse = F_beam(p, r, v_pre_collapse)
    v_extension = 0.04 * v_col
    v_line = np.append(v_pre_collapse, v_col + v_extension)
    F_line = np.append(F_pre_collapse, 0.0)

    phi_line = np.linspace(0, 90, 400)
    T_line = torsion(p, r, phi_line)
    measured_bending_x, measured_bending_y = load_measured_data(case["bending_csv"])
    measured_torsion_x, measured_torsion_y = load_measured_data(case["torsion_csv"])

    beam = make_beam(d, p)

    # Use the digitized measured load levels so each FEM marker can be
    # compared directly with the corresponding measured response.
    bend_forces = measured_bending_y
    deflection_points = []
    force_points = []
    collapse_deflections = []
    collapse_forces = []
    for force in bend_forces:
        deflection, collapsed = solve_bending(beam, force)
        if collapsed:
            collapse_deflections.append(deflection)
            collapse_forces.append(force)
        else:
            deflection_points.append(deflection)
            force_points.append(force)

    torsion_moments = measured_torsion_y
    rotation_points = [solve_torsion(beam, moment) for moment in torsion_moments]

    ax_bending.plot(
        v_line * 1000,
        F_line,
        color=BREUKELS_COLOR,
        linewidth=1.6,
        label="Polynomial",
    )
    fem_deflections = np.concatenate(
        [np.asarray(deflection_points), np.asarray(collapse_deflections)]
    )
    fem_forces = np.concatenate([np.asarray(force_points), np.asarray(collapse_forces)])
    ax_bending.scatter(
        fem_deflections,
        fem_forces,
        marker=FEM_MARKER,
        color=FEM_COLOR,
        s=55,
        linewidths=1.4,
        zorder=10,
        label="FEM",
    )
    ax_bending.scatter(
        measured_bending_x,
        measured_bending_y,
        marker="o",
        facecolors="none",
        edgecolors=MEASUREMENT_COLOR,
        s=34,
        linewidths=1.0,
        zorder=12,
        label="Measured",
    )

    ax_torsion.plot(
        phi_line,
        T_line,
        color=BREUKELS_COLOR,
        linewidth=1.6,
        label="Polynomial",
    )
    ax_torsion.scatter(
        rotation_points,
        torsion_moments,
        marker=FEM_MARKER,
        color=FEM_COLOR,
        s=55,
        linewidths=1.4,
        zorder=10,
        label="FEM",
    )
    ax_torsion.scatter(
        measured_torsion_x,
        measured_torsion_y,
        marker="o",
        facecolors="none",
        edgecolors=MEASUREMENT_COLOR,
        s=34,
        linewidths=1.0,
        zorder=12,
        label="Measured",
    )

    column_title = rf"$d={d_mm}\,$mm, $p={p}\,$bar"

    all_deflections = np.concatenate(
        [
            v_line * 1000,
            np.array(deflection_points),
            np.array(collapse_deflections),
            measured_bending_x,
        ]
    )
    all_forces = np.concatenate(
        [F_line, force_points, collapse_forces, measured_bending_y]
    )
    set_dynamic_limits(ax_bending, all_deflections, all_forces)
    add_collapse_zone(ax_bending, v_col * 1000)
    set_dynamic_limits(
        ax_torsion,
        np.concatenate([phi_line, rotation_points, measured_torsion_x]),
        np.concatenate([T_line, torsion_moments, measured_torsion_y]),
    )
    return column_title


fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=False, sharey=False)

column_titles = []
for column, case in enumerate(CASES):
    column_titles.append(plot_case(axes[0, column], axes[1, column], case))
    axes[0, column].set_title(
        column_titles[-1],
        fontsize=AXIS_LABEL_FONTSIZE,
        pad=10,
    )

for ax in axes[0, :]:
    ax.set_xlabel(
        r"$\delta_\mathrm{tip}$ (mm)",
        fontsize=AXIS_LABEL_FONTSIZE,
    )
    ax.set_ylabel(r"$P$ (N)", fontsize=AXIS_LABEL_FONTSIZE)

for ax in axes[1, :]:
    ax.set_xlabel(
        r"$\varphi_\mathrm{tip}$ (deg)",
        fontsize=AXIS_LABEL_FONTSIZE,
    )
    ax.set_ylabel(r"$T$ (Nm)", fontsize=AXIS_LABEL_FONTSIZE)

for i, ax in enumerate(axes.flat):
    ax.grid(True, color="grey", alpha=0.45)
    ax.tick_params(labelsize=TICK_FONTSIZE)

    if i == 2:
        ax.set_xlim(0, 80)
        ax.set_ylim(0, 50)
    elif i == 3:
        ax.set_xlim(0, 50)
        ax.set_ylim(0, 80)

axes[1, 1].legend(
    fontsize=LEGEND_FONTSIZE,
    loc="lower right",
)

fig.tight_layout()
out = os.path.join(SCRIPT_DIR, "beam_validation_2x2.pdf")
fig.savefig(out, bbox_inches="tight")
print(f"Saved -> {out}")
