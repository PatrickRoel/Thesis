"""
Inflatable beam discretisation study.

For each representative beam length (L = 1, 2, 3, 5 m), the beam is modelled
with increasing numbers of elements (i.e. decreasing element lengths).  All
use kite_fem's inflatable-beam model (Breukels-tuned E/G, d=0.25 m, p=0.7 bar)
— identical parameters to existing thesis figure (b).

For each length the reference deflection is taken from the finest mesh whose
element length still lies within the Breukels valid range (0.5–2.5 m).

The resulting figure answers: "given a beam of length L, how many elements
are needed and what error does a coarser mesh introduce?"
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from kite_fem.FEMStructure import FEM_structure

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Beam / load parameters  (same as Roeleveld / thesis figure b)
# ---------------------------------------------------------------------------
D = 0.25  # m   diameter
P = 0.7  # bar pressure
TIP_LOADS = [10.0, 50.0]  # N  — both << collapse load ≈ 357 N on 1 m beam

LENGTHS = [0.5, 1.0, 1.5, 2.0, 2.5]  # m

# Roeleveld valid element-length range (d = 0.25 m, p = 0.7 bar)
VALID_EL_MIN = 0.5  # m
VALID_EL_MAX = 2.5  # m


def make_n_list(L: float, min_el: float = 0.05) -> list:
    """Element counts that give L_el stepping from L down to min_el."""
    n_max = int(round(L / min_el))
    base = [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 25, 30, 40, 50]
    return sorted(set([n for n in base if n <= n_max] + [n_max]))


N_ELEMENTS_PER_LENGTH = {L: make_n_list(L) for L in LENGTHS}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def build_beam(length: float, n_elements: int) -> FEM_structure:
    """Cantilever inflatable beam: clamped at x=0, free at x=length."""
    l0 = length / n_elements
    ics = [[[i * l0, 0.0, 0.0], [0, 0, 0], 1, (i == 0)] for i in range(n_elements + 1)]
    bm = [[i, i + 1, D, P, l0] for i in range(n_elements)]
    return FEM_structure(initial_conditions=ics, beam_matrix=bm)


def solve_tip_deflection(beam: FEM_structure, tip_load: float):
    """Return (converged, tip_deflection_mm).  Resets beam afterwards."""
    fe = np.zeros(beam.N)
    fe[1::6][-1] = -tip_load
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
    # check beam collapse
    collapsed = any(el.collapsed for el in beam.beam_elements)
    deflection_mm = float(-beam.coords_current[-2] * 1000)
    beam.reset()
    return converged and not collapsed, deflection_mm


# ---------------------------------------------------------------------------
# Study: beam lengths × element counts × tip loads
# ---------------------------------------------------------------------------
# all_results[tip_load][L] = {el_lengths, deflections, converged, rel_error}
all_results = {}

for tip_load in TIP_LOADS:
    all_results[tip_load] = {}
    print(f"\n=== Tip load = {tip_load:.0f} N ===")
    for L, ns in N_ELEMENTS_PER_LENGTH.items():
        el_lengths, deflections, converged_flags = [], [], []
        print(f"  Beam length = {L} m")
        for n in ns:
            el = L / n
            beam = build_beam(L, n)
            ok, defl = solve_tip_deflection(beam, tip_load)
            status = "OK" if ok else "FAIL"
            print(f"    n={n:2d}  L_el={el:.3f} m  δ_tip={defl:.2f} mm  [{status}]")
            el_lengths.append(el)
            deflections.append(defl)
            converged_flags.append(ok)
        all_results[tip_load][L] = {
            "el_lengths": np.array(el_lengths),
            "deflections": np.array(deflections),
            "converged": np.array(converged_flags),
        }

# ---------------------------------------------------------------------------
# Compute relative error vs finest valid reference, per load/length
# ---------------------------------------------------------------------------
for tip_load, results in all_results.items():
    for L, data in results.items():
        el = data["el_lengths"]
        defl = data["deflections"]
        conv = data["converged"]
        valid_mask = (el >= VALID_EL_MIN) & (el <= VALID_EL_MAX) & conv
        if valid_mask.any():
            ref_defl = defl[valid_mask][np.argmin(el[valid_mask])]
        elif conv.any():
            ref_defl = defl[conv][np.argmin(el[conv])]
        else:
            ref_defl = np.nan
        data["ref_deflection"] = ref_defl
        if not np.isnan(ref_defl) and ref_defl != 0:
            data["rel_error"] = np.abs(defl - ref_defl) / ref_defl * 100
        else:
            data["rel_error"] = np.full_like(defl, np.nan)

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
markers = ["o", "s", "^", "D", "v"]
load_styles = {10.0: "-", 50.0: "--"}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

for ax_idx, (ax, ylabel, key, add_threshold) in enumerate(
    [
        (axes[0], "Tip deflection (mm)", "deflections", False),
        (axes[1], "Deflection error vs finest valid reference (%)", "rel_error", True),
    ]
):
    for tip_load in TIP_LOADS:
        results = all_results[tip_load]
        for (L, data), color, marker in zip(results.items(), colors, markers):
            el = data["el_lengths"]
            vals = data[key]
            conv = data["converged"]
            ax.plot(
                el[conv],
                vals[conv],
                color=color,
                marker=marker,
                ls=load_styles[tip_load],
                linewidth=1.5,
                markersize=5,
            )
            if (~conv).any():
                ax.scatter(
                    el[~conv], vals[~conv], color=color, marker="x", s=60, zorder=5
                )

    ax.axvspan(VALID_EL_MIN, VALID_EL_MAX, alpha=0.10, color="green")
    ax.axvline(VALID_EL_MIN, color="green", ls="--", lw=1)
    ax.axvline(VALID_EL_MAX, color="green", ls="--", lw=1)
    if add_threshold:
        ax.axhline(10, color="grey", ls=":", lw=1)
        ax.set_ylim(bottom=0)
    ax.set_xlabel("Element length (m)")
    ax.set_ylabel(ylabel)
    ax.set_title(rf"$d = {D*1000:.0f}$ mm, $p = {P}$ bar")
    ax.grid(True, alpha=0.5)
    ax.text(
        0.5,
        -0.18,
        f"({'ab'[ax_idx]})",
        transform=ax.transAxes,
        fontsize=12,
        ha="center",
    )

# Shared legend: colours = beam lengths, line style = tip load
length_handles = [
    Line2D(
        [0],
        [0],
        color=colors[i],
        marker=markers[i],
        ls="-",
        lw=1.5,
        ms=5,
        label=f"$L = {L}$ m",
    )
    for i, L in enumerate(LENGTHS)
]
style_handles = [
    Line2D([0], [0], color="k", ls="-", lw=1.5, label="10 N"),
    Line2D([0], [0], color="k", ls="--", lw=1.5, label="50 N"),
]
for ax in axes:
    ax.legend(
        handles=length_handles + style_handles, fontsize=8, ncol=2, loc="upper right"
    )

fig.tight_layout()
out_path = os.path.join(SCRIPT_DIR, "element_length_study.pdf")
fig.savefig(out_path, bbox_inches="tight")
print(f"\nFigure saved to {out_path}")
plt.show()
