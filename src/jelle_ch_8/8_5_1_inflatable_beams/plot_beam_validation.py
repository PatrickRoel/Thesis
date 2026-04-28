"""
Figure E: FEM vs Breukels validation at kite operating parameters.

p = 0.25 bar (250 mbar — Roeleveld hanging test campaign pressure)

Two subplots:
  (a) d = 112 mm (strut/tip elements)
  (b) d = 202 mm (LE main body)

Each subplot shows:
  - Breukels bending curve (black line)  vs  FEM bending scatter (+)
  - Breukels torsion curve (red line)    vs  FEM torsion scatter (x)

  x-axis: tip deflection (mm) for bending  /  tip rotation (deg) for torsion
  y-axis: tip force (N)                    /  tip moment (Nm)

All FEM solves use a single 1-element cantilever of length 1 m — the
reference geometry for which the Breukels constants were calibrated.

Bending loads are chosen to stay below the collapse threshold:
  d = 112 mm: collapse ≈  12 N  →  loads up to 10 N
  d = 202 mm: collapse ≈  68 N  →  loads up to 60 N

Torsion loads span from small angles up to ~80 % of the arctangent saturation.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from kite_fem.FEMStructure import FEM_structure

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Breukels constants ────────────────────────────────────────────────────────
C1, C2, C3, C4 = 6582.82, -272.43, 40852.38, 14.31
C5, C6, C7, C8 = 271865251.42, 215.93, 14021.79, -589.05
C9, C10, C11, C12 = 322.55, 0.0239, 5.3833, 0.0461
C13, C14, C15, C16 = 1467, 40.908, -191.8, 47.406
C17, C18, C19 = -17703, 358.05, 0.0918


def F_beam(p, r, v):
    """Breukels bending force (N) for normalised tip deflection v = δ̃."""
    denom = (C1 * r + C2) * p**2 + (C3 * r**3 + C4)
    numer = (C5 * r**5 + C6) * p + (C7 * r + C8)
    return denom * (1 - np.exp(-(numer / denom) * v))


def v_collapse(p, r):
    """Collapse threshold δ̃_collapse."""
    return (C9 * r**4 + C10) * p + C11 * r**2 + C12


def torsion(p, r, phi_deg):
    """Breukels torsion moment (Nm) for tip rotation phi_deg (degrees)."""
    c1 = (C13 * r + C14) * p + (C15 * r + C16)
    c2 = (C17 * r**4) * np.log(p) + (C18 * r**3 + C19)
    return c1 * np.arctan(c2 * np.deg2rad(phi_deg))


# ── FEM helpers ───────────────────────────────────────────────────────────────
def make_beam(d: float, p: float) -> FEM_structure:
    """Single-element 1 m cantilever beam."""
    ics = [
        [[0.0, 0.0, 0.0], [0, 0, 0], 1, True],
        [[1.0, 0.0, 0.0], [0, 0, 0], 1, False],
    ]
    bm = [[0, 1, d, p, 1.0]]
    return FEM_structure(initial_conditions=ics, beam_matrix=bm)


def solve_bending(beam: FEM_structure, F_tip: float):
    """
    Apply transverse tip force F_tip (N), return (defl_mm, collapsed).
    Beam is reset afterwards.
    """
    fe = np.zeros(beam.N)
    fe[1::6][-1] = -F_tip
    beam.solve(
        fe=fe,
        max_iterations=1000,
        tolerance=1e-5,
        step_limit=0.25,
        relax_init=0.5,
        relax_update=0.95,
        k_update=1,
        I_stiffness=25,
    )
    defl_mm = float(-beam.coords_current[-2] * 1000)
    collapsed = any(el.collapsed for el in beam.beam_elements)
    beam.reset()
    return defl_mm, collapsed


def solve_torsion(beam: FEM_structure, M_tip: float):
    """
    Apply torsional tip moment M_tip (Nm), return rotation in degrees.
    Beam is reset afterwards.
    """
    fe = np.zeros(beam.N)
    fe[3::6][-1] = -M_tip
    beam.solve(
        fe=fe,
        max_iterations=1000,
        tolerance=1e-5,
        step_limit=0.5,
        relax_init=1.0,
        relax_update=0.95,
        k_update=1,
        I_stiffness=25,
    )
    rot_deg = float(-np.rad2deg(beam.coords_rotations_current[-3]))
    beam.reset()
    return rot_deg


# ── Case definitions ──────────────────────────────────────────────────────────
P_KITE = 0.25  # bar  (Roeleveld hanging test campaign)

CASES = [
    {
        "d": 0.112,
        "p": P_KITE,
        "bend_loads": np.arange(1, 11, 1),  # N  (collapse ≈ 12 N at 0.25 bar)
        "torsion_loads": np.arange(2, 36, 3),  # Nm (saturation ≈ 111 Nm)
        "x_max": 90,
        "y_max": 40,
        "sub": "(a)",
    },
    {
        "d": 0.202,
        "p": P_KITE,
        "bend_loads": np.arange(5, 65, 5),  # N  (collapse ≈ 68 N at 0.25 bar)
        "torsion_loads": np.arange(5, 100, 8),  # Nm (saturation ≈ 126 Nm)
        "x_max": 120,
        "y_max": 120,
        "sub": "(b)",
    },
]

P_KITE = 0.25  # bar  (Roeleveld hanging test campaign)


##TODO: representing Breukel's tests
CASES = [
    {
        "d": 0.13,
        "p": 0.3,
        "bend_loads": np.arange(1, 11, 1),  # N  (collapse ≈ 12 N at 0.25 bar)
        "torsion_loads": np.arange(2, 36, 3),  # Nm (saturation ≈ 111 Nm)
        "x_max": 90,
        "y_max": 40,
        "sub": "(a)",
    },
    {
        "d": 0.18,
        "p": 0.2,
        "bend_loads": np.arange(5, 65, 5),  # N  (collapse ≈ 68 N at 0.25 bar)
        "torsion_loads": np.arange(5, 100, 8),  # Nm (saturation ≈ 126 Nm)
        "x_max": 120,
        "y_max": 120,
        "sub": "(b)",
    },
]

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(9, 4))

for ax, case in zip(axes, CASES):
    d = case["d"]
    p = case["p"]
    r = d / 2
    d_mm = int(d * 1000)

    # ── Breukels analytical curves ────────────────────────────────────────────
    v_col = v_collapse(p, r)
    v = np.linspace(0, v_col, 300)
    F_line = F_beam(p, r, v)
    # Append zero at collapse so the curve ends sharply
    v = np.append(v, v_col + (v[1] - v[0]))
    F_line = np.append(F_line, 0)
    ax.plot(v * 1000, F_line, color="black", linewidth=1.5, label="Breukels bending")

    phi = np.linspace(0, 90, 300)
    T_line = torsion(p, r, phi)
    ax.plot(phi, T_line, color="red", linewidth=1.5, label="Breukels torsion")

    # ── FEM bending scatter ───────────────────────────────────────────────────
    beam = make_beam(d, p)
    defl_pts, F_pts = [], []
    for F in case["bend_loads"]:
        defl, col = solve_bending(beam, F)
        if not col:
            defl_pts.append(defl)
            F_pts.append(F)
    ax.scatter(
        defl_pts,
        F_pts,
        marker="+",
        color="black",
        s=70,
        zorder=10,
        linewidths=1.5,
        label="FEM bending",
    )

    # ── FEM torsion scatter ───────────────────────────────────────────────────
    rot_pts, M_pts = [], []
    for M in case["torsion_loads"]:
        rot = solve_torsion(beam, M)
        rot_pts.append(rot)
        M_pts.append(M)
    ax.scatter(
        rot_pts,
        M_pts,
        marker="x",
        color="red",
        s=70,
        zorder=10,
        linewidths=1.5,
        label="FEM torsion",
    )

    # ── Axes formatting ───────────────────────────────────────────────────────
    ax.set_title(
        rf"{case['sub']} $d = {d_mm}\,$mm, $p = {p}\,$bar",
        fontsize=10,
    )
    ax.set_xlabel("Tip deflection (mm)  /  Tip rotation (deg)", fontsize=11)
    ax.set_ylabel("Tip force (N)  /  Tip moment (Nm)", fontsize=11)
    ax.set_xlim(0, case["x_max"])
    ax.set_ylim(0, case["y_max"])
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, color="grey", alpha=0.5)
    ax.tick_params(labelsize=11)

fig.tight_layout()
out = os.path.join(SCRIPT_DIR, "beam_validation_kite.pdf")
fig.savefig(out)
print(f"Saved → {out}")
