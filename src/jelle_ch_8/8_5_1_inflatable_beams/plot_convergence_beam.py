"""
Figure C: Element-length convergence study at kite operating parameters.

p = 0.25 bar (250 mbar — Roeleveld hanging test campaign pressure)

Two subplots:
  (a) d_min = 0.112 m (strut/tip elements), F_ref = 10 N at L_ref = 1 m
  (b) d_max = 0.202 m (LE main body),       F_ref = 50 N at L_ref = 1 m

For each diameter, six beam lengths L = 0.25, 0.5, 0.75, 1.0, 1.25, 1.5 m are
discretised with increasing numbers of elements.  Element lengths range from
the full beam length down to 0.05 m.

Collapse thresholds at p = 0.25 bar (1 m beam, approximate):
  d_min (r = 0.056 m): δ̃_collapse ≈ 0.070, F_collapse ≈ 12 N
  d_max (r = 0.101 m): δ̃_collapse ≈ 0.115, F_collapse ≈ 68 N

Tip loads are scaled with beam length as F_tip(L) = F_ref * L_ref / L,
which keeps the approximate root bending moment F_tip * L equal to the 1 m
reference case. Collapsed cases are plotted with cross markers instead of
being silently removed.

The second figure assumes the finest non-collapsed 1 m beam result as the
reference response. Because different beam lengths have different absolute
deflections, the comparison uses the normalized deflection delta/L^2, which is
the linear scaling expected when F_tip is scaled as 1/L.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

LOCAL_KITE_FEM_SRC = "/home/jellepoland/ownCloud/phd/code/kite_fem/src"
if os.path.isdir(LOCAL_KITE_FEM_SRC) and LOCAL_KITE_FEM_SRC not in sys.path:
    sys.path.insert(0, LOCAL_KITE_FEM_SRC)

from kite_fem.FEMStructure import FEM_structure

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Parameters ────────────────────────────────────────────────────────────────
P_KITE = 0.25  # bar  (Roeleveld hanging test campaign)
D_MIN = 0.112  # m  (smallest kite tube diameter)
D_MAX = 0.202  # m  (largest kite tube diameter)
F_MIN = 10.0  # N  (tip load for D_MIN panel)
F_MAX = 50.0  # N  (tip load for D_MAX panel)
REFERENCE_LENGTH = 1.0  # m  (Breukels reference cantilever length)

LENGTHS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]  # m  — beam total lengths to sweep

COLORS = ["C0", "C1", "C2", "C3", "C4", "C5"]
MARKERS = ["o", "s", "^", "D", "v", "P"]


def make_n_list(L: float, min_el: float = 0.05) -> list:
    """Element counts giving L_el from L down to min_el."""
    n_max = int(round(L / min_el))
    base = [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 25, 30, 40, 50]
    return sorted(set([n for n in base if n <= n_max] + [n_max]))


def scaled_tip_load(L: float, F_ref: float) -> float:
    """Scale tip load to keep F_tip * L equal to the reference bending moment."""
    return F_ref * REFERENCE_LENGTH / L


# ── FEM helpers ───────────────────────────────────────────────────────────────
def build_beam(L: float, n: int, d: float, p: float) -> FEM_structure:
    """Cantilever inflatable beam: clamped at x=0, free at x=L."""
    l0 = L / n
    ics = [[[i * l0, 0.0, 0.0], [0, 0, 0], 1, (i == 0)] for i in range(n + 1)]
    bm = [[i, i + 1, d, p, l0] for i in range(n)]
    return FEM_structure(initial_conditions=ics, beam_matrix=bm)


def run_point(L: float, n: int, d: float, p: float, F_tip: float):
    """Solve one (L, n) point. Returns status fields and tip deflection."""
    beam = build_beam(L, n, d, p)
    fe = np.zeros(beam.N)
    fe[1::6][-1] = -F_tip
    converged, _ = beam.solve(
        fe=fe,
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
    collapsed = any(el.collapsed for el in beam.beam_elements)
    defl_mm = float(-beam.coords_current[-2] * 1000)
    beam.reset()
    return {
        "ok": converged and not collapsed,
        "converged": converged,
        "collapsed": collapsed,
        "defl_mm": defl_mm,
    }


# ── Run study ─────────────────────────────────────────────────────────────────
def run_case(d: float, F_ref: float) -> dict:
    """
    Returns nested dict with convergence, collapse, and deflection data.
    Progress is printed to stdout.
    """
    results = {}
    for L in LENGTHS:
        results[L] = {}
        F_tip = scaled_tip_load(L, F_ref)
        ns = make_n_list(L)
        for n in ns:
            result = run_point(L, n, d, P_KITE, F_tip)
            result["F_tip"] = F_tip
            results[L][n] = result
            if result["ok"]:
                status = "[OK]  "
            elif result["collapsed"]:
                status = "[COLL]"
            else:
                status = "[FAIL]"
            print(
                f"  {status}  L={L:.2f}m  n={n:2d}  "
                f"L_el={L / n:.3f}m  F_tip={F_tip:.2f}N  "
                f"δ={result['defl_mm']:.3f}mm"
            )
    return results


# ── Plotting ──────────────────────────────────────────────────────────────────
def reference_normalized_deflection(results: dict) -> float:
    """Use the finest successful L = 1 m solution as the normalized truth."""
    reference_length = 1.0
    successful = [
        (reference_length / n, point["defl_mm"] / reference_length**2)
        for n, point in results[reference_length].items()
        if point["ok"]
    ]
    if not successful:
        return np.nan
    return min(successful, key=lambda item: item[0])[1]


def plot_case_deflection(ax, d: float, F_ref: float, lbl: str, d_label: str, results: dict):
    d_mm = int(d * 1000)
    for L, color, marker in zip(LENGTHS, COLORS, MARKERS):
        ns = make_n_list(L)
        el_lens = np.array([L / n for n in ns])
        deflections = np.array([results[L][n]["defl_mm"] for n in ns])
        F_tip = results[L][ns[0]]["F_tip"]
        ok = np.array([results[L][n]["ok"] for n in ns])
        collapsed = np.array([results[L][n]["collapsed"] for n in ns])
        failed = ~ok & ~collapsed

        ax.plot(
            el_lens[ok],
            deflections[ok],
            color=color,
            marker=marker,
            markersize=5,
            linewidth=1.5,
            label=rf"$L={L:.2f}\,$m, $F={F_tip:.1f}\,$N",
        )
        if collapsed.any():
            ax.scatter(
                el_lens[collapsed],
                deflections[collapsed],
                color=color,
                marker="x",
                s=28,
                linewidths=1.2,
            )
        if failed.any():
            ax.scatter(
                el_lens[failed],
                deflections[failed],
                facecolors="none",
                edgecolors=color,
                marker="o",
                s=28,
                linewidths=1.0,
            )

    ax.scatter([], [], color="black", marker="x", s=28, label="Collapsed")
    ax.scatter(
        [],
        [],
        facecolors="none",
        edgecolors="black",
        marker="o",
        s=28,
        label="No convergence",
    )
    ax.set_xlabel(r"Element length $L_\mathrm{el}$ (m)", fontsize=12)
    ax.set_ylabel(r"Tip deflection $\delta_\mathrm{tip}$ (mm)", fontsize=12)
    ax.set_title(
        rf"{lbl} {d_label} $= {d_mm}\,$mm,"
        rf"  $p = {P_KITE}\,$bar,"
        rf"  $L_\mathrm{{ref}} = {REFERENCE_LENGTH:.1f}\,$m",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, color="grey", alpha=0.5)
    ax.tick_params(labelsize=11)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)


def plot_case_error(ax, d: float, F_ref: float, lbl: str, d_label: str, results: dict):
    d_mm = int(d * 1000)
    reference = reference_normalized_deflection(results)
    collapsed_points = []
    max_error = 0.0

    for L, color, marker in zip(LENGTHS, COLORS, MARKERS):
        ns = make_n_list(L)
        el_lens = np.array([L / n for n in ns])
        F_tip = results[L][ns[0]]["F_tip"]
        ok = np.array([results[L][n]["ok"] for n in ns])
        collapsed = np.array([results[L][n]["collapsed"] for n in ns])
        normalized_deflections = np.array(
            [results[L][n]["defl_mm"] / L**2 for n in ns]
        )
        rel_error = np.abs(normalized_deflections - reference) / reference * 100
        if ok.any():
            max_error = max(max_error, float(np.nanmax(rel_error[ok])))

        ax.plot(
            el_lens[ok],
            rel_error[ok],
            color=color,
            marker=marker,
            markersize=5,
            linewidth=1.5,
            label=rf"$L={L:.2f}\,$m, $F={F_tip:.1f}\,$N",
        )
        if collapsed.any():
            collapsed_points.append((el_lens[collapsed], color))

    collapse_marker_y = max_error * 1.08 if max_error > 0 else 1.0
    for el_lens, color in collapsed_points:
        ax.scatter(
            el_lens,
            np.full_like(el_lens, collapse_marker_y),
            color=color,
            marker="x",
            s=28,
            linewidths=1.2,
        )

    ax.axhline(0, color="black", linewidth=0.8)
    ax.scatter(
        [],
        [],
        color="black",
        marker="x",
        s=28,
        label="Collapsed\n(error undefined)",
    )
    ax.set_xlabel(r"Element length $L_\mathrm{el}$ (m)", fontsize=12)
    ax.set_ylabel(r"Error in $\delta_\mathrm{tip}/L^2$ (%)", fontsize=12)
    ax.set_title(
        rf"{lbl} {d_label} $= {d_mm}\,$mm,"
        rf"  $p = {P_KITE}\,$bar,"
        rf"  $L_\mathrm{{ref}} = {REFERENCE_LENGTH:.1f}\,$m",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, color="grey", alpha=0.5)
    ax.tick_params(labelsize=11)
    ax.set_xlim(left=0)
    ax.set_ylim(0, collapse_marker_y * 1.08)


fig_deflection, axes_deflection = plt.subplots(1, 2, figsize=(10, 4))
fig_error, axes_error = plt.subplots(1, 2, figsize=(10, 4))
fig_deflection.suptitle(
    r"Tip load scaled for constant root moment: "
    r"$F_\mathrm{tip}(L)=F_\mathrm{ref}L_\mathrm{ref}/L$",
    fontsize=11,
)
fig_error.suptitle(
    r"Deflection error with tip load scaled for constant root moment",
    fontsize=11,
)

panel_specs = [
    (axes_deflection[0], axes_error[0], D_MIN, F_MIN, "(a)", r"$d_\mathrm{min}$"),
    (axes_deflection[1], axes_error[1], D_MAX, F_MAX, "(b)", r"$d_\mathrm{max}$"),
]

for ax_deflection, ax_error, d, F_ref, lbl, d_label in panel_specs:
    print(
        f"\n── Running {lbl} d={d:.3f} m, F_ref={F_ref:.0f} N "
        f"at L_ref={REFERENCE_LENGTH:.1f} m ──────────────────"
    )
    results = run_case(d, F_ref)
    plot_case_deflection(ax_deflection, d, F_ref, lbl, d_label, results)
    plot_case_error(ax_error, d, F_ref, lbl, d_label, results)

fig_deflection.tight_layout()
out = os.path.join(SCRIPT_DIR, "convergence_beams.pdf")
fig_deflection.savefig(out)
print(f"\nSaved → {out}")

fig_error.tight_layout()
error_out = os.path.join(SCRIPT_DIR, "convergence_beams_error.pdf")
fig_error.savefig(error_out)
print(f"Saved → {error_out}")
