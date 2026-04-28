"""
Figure B: Effective stiffness E(δ̃) for kite-relevant inflatable beam parameters.

Shows how the Breukels-calibrated effective Young's modulus varies with
normalised deflection δ̃ = Δu_⊥ / L_el for:
  - kite leading-edge body:  d = 202 mm, p = 0.25 bar
  - kite strut/tip elements: d = 112 mm, p = 0.25 bar

Vertical dashed lines mark the collapse threshold δ̃_collapse for each case.
The green band marks δ̃ < 0.05 — the practically safe operating region.
Filled circles mark the operating point for representative kite loads
(50 N for d_max, 10 N for d_min) on a 1 m cantilever beam.

G is estimated at the minimum clamped rotation (0.03 rad) from the Breukels
torsion fit, consistent with how kite_fem initialises the shear stiffness.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Breukels constants (from kite_fem BeamElement) ───────────────────────────
C1, C2, C3, C4 = 6582.82, -272.43, 40852.38, 14.31
C5, C6, C7, C8 = 271865251.42, 215.93, 14021.79, -589.05
C9, C10, C11, C12 = 322.55, 0.0239, 5.3833, 0.0461  # collapse
C13, C14, C15, C16 = 1467, 40.908, -191.8, 47.406  # torsion
C17, C18, C19 = -17703, 358.05, 0.0918  # torsion

K_SHEAR = 8 / 9  # Timoshenko shear correction factor


# ── Breukels analytical functions ─────────────────────────────────────────────
def F_beam(p, r, v):
    """Breukels bending force (N) for normalised tip deflection v = δ̃."""
    denom = (C1 * r + C2) * p**2 + (C3 * r**3 + C4)
    numer = (C5 * r**5 + C6) * p + (C7 * r + C8)
    return denom * (1 - np.exp(-(numer / denom) * v))


def vc(p, r):
    """Collapse threshold δ̃_collapse."""
    return (C9 * r**4 + C10) * p + C11 * r**2 + C12


def G_initial(p, r, phi_clamp=0.03):
    """
    Shear modulus G (Pa) derived from the Breukels torsion curve at the minimum
    clamped rotation phi_clamp = 0.03 rad — the value hard-coded in kite_fem.
    """
    c1 = (C13 * r + C14) * p + (C15 * r + C16)
    c2 = (C17 * r**4) * np.log(p) + (C18 * r**3 + C19)
    T = c1 * np.arctan(c2 * phi_clamp)
    J = np.pi * r**4 / 2
    return (T / phi_clamp) / J


def compute_E_curve(p, r, n_pts=500):
    """
    Effective Young's modulus E_eff (MPa) as a function of normalised deflection
    δ̃, using the Breukels EI back-calculation identical to kite_fem:

        EI = P * 1^3 / (3 * (δ̃ - P / (k*A*G)))
        E  = EI / I

    Returns (delta_array, E_MPa_array) for δ̃ ∈ [0.03, δ̃_collapse).
    """
    v_max = vc(p, r)
    delta = np.linspace(0.03, v_max * 0.999, n_pts)
    A = np.pi * r**2
    I = np.pi * r**4 / 4
    G = G_initial(p, r)
    E_vals = np.empty(n_pts)
    for i, dv in enumerate(delta):
        P = F_beam(p, r, dv)
        shear = P / (K_SHEAR * A * G)
        bend = dv - shear
        if bend <= 0:
            E_vals[i] = np.nan
        else:
            EI = P / (3.0 * bend)  # hardcoded 1^3 / 1 = reference L = 1 m
            E_vals[i] = EI / I * 1e-6  # convert Pa → MPa
    return delta, E_vals


def op_delta(p, r, F_tip, tol=1e-10):
    """
    Bisection: find δ̃ such that F_beam(p, r, δ̃) = F_tip.
    Returns NaN if F_tip exceeds the maximum bending force.
    """
    v_max = vc(p, r)
    F_max = F_beam(p, r, v_max * 0.999)
    if F_tip >= F_max:
        return np.nan
    lo, hi = 1e-4, v_max * 0.999
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if F_beam(p, r, mid) < F_tip:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


# ── Case definitions ──────────────────────────────────────────────────────────
P_KITE = 0.25  # bar  (Roeleveld hanging test campaign)

CASES = [
    {
        "d": 0.202,
        "p": P_KITE,
        "F_op": 50.0,
        "label": r"$d=202\,$mm (LE),  $p=0.25\,$bar",
        "color": "C0",
        "ls": "-",
    },
    {
        "d": 0.112,
        "p": P_KITE,
        "F_op": 10.0,
        "label": r"$d=112\,$mm (strut),  $p=0.25\,$bar",
        "color": "C1",
        "ls": "--",
    },
]

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 4))

for case in CASES:
    r = case["d"] / 2
    p = case["p"]
    dv, E = compute_E_curve(p, r)
    v_col = vc(p, r)

    # E(δ̃) curve
    ax.plot(
        dv, E, color=case["color"], ls=case["ls"], linewidth=1.8, label=case["label"]
    )

    # Vertical line at collapse
    ax.axvline(v_col, color=case["color"], ls=case["ls"], linewidth=0.9, alpha=0.55)
    ax.annotate(
        rf"$\tilde{{\delta}}_\mathrm{{col}}={v_col:.3f}$",
        xy=(v_col, 0.5),
        xycoords=("data", "axes fraction"),
        xytext=(4, 0),
        textcoords="offset points",
        fontsize=7.5,
        color=case["color"],
        va="center",
        rotation=90,
    )

    # Operating-point marker
    d_op = op_delta(p, r, case["F_op"])
    if not np.isnan(d_op):
        A = np.pi * r**2
        I = np.pi * r**4 / 4
        G = G_initial(p, r)
        P_op = F_beam(p, r, d_op)
        shear_op = P_op / (K_SHEAR * A * G)
        bend_op = d_op - shear_op
        if bend_op > 0:
            E_op = (P_op / (3.0 * bend_op)) / I * 1e-6
            ax.scatter(
                [d_op],
                [E_op],
                color=case["color"],
                s=55,
                zorder=11,
                label=rf"op. pt.  ($F={case['F_op']:.0f}\,$N)",
            )

# Safe operating region (δ̃ < 0.05 rad)
ax.axvspan(0, 0.05, alpha=0.12, color="green")
ax.text(
    0.025,
    0.96,
    r"safe ($\tilde\delta < 0.05$)",
    transform=ax.get_xaxis_transform(),
    ha="center",
    va="top",
    fontsize=8,
    color="darkgreen",
)

ax.set_xlabel(r"Normalised deflection $\tilde{\delta}$ (–)", fontsize=12)
ax.set_ylabel(r"Effective $E_\mathrm{eff}$ (MPa)", fontsize=12)
ax.legend(fontsize=8.5, loc="lower left")
ax.set_xlim(left=0)
ax.set_ylim(bottom=0)
ax.grid(True, color="grey", alpha=0.5)
ax.tick_params(labelsize=11)

fig.tight_layout()
out = os.path.join(SCRIPT_DIR, "E_curve.pdf")
fig.savefig(out)
print(f"Saved → {out}")
