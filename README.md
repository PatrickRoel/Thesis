# Fast structural modelling of a leading-edge inflatable kite

Code and data behind **Chapter 8, *Structural simulations and static measurements*,** of
Jelle Poland's PhD dissertation (TU Delft, Airborne Wind Energy).

Soft-wing leading-edge inflatable (LEI) kites are structurally non-linear systems whose
flying shape is not known *a priori*: the equilibrium geometry follows from the interaction
among bridle-line loading, membrane tension, internal pressurisation of the tubular frame,
and gravity. Structural modelling is therefore not a post-processing step for aerodynamic
analysis but a prerequisite for predictive simulation of the wing geometry under load.

Two structural modelling approaches are developed and assessed for the TU Delft **V3 kite**:

- a reduced-order **particle-system model (PSM)** — a computationally efficient engineering
  model that preserves the dominant load-transfer mechanisms of the kite;
- a higher-fidelity **finite-element model (FEM)** — introduced to resolve structural
  behaviour the PSM cannot capture adequately, most notably the rotational resistance of the
  inflatable tubular frame.

Both are assessed against a dedicated **static hanging-test campaign**, in which the V3 kite
was suspended with a reduced bridle-line system from a glass-fibre bar. The aim is not only
to determine whether the models reproduce the measured geometry, but to identify which
modelling ingredients are required for useful structural prediction, what robustness and
geometric fidelity are gained by increasing model complexity, and what computational penalty
this entails.

## Repository layout

Directories under `src/jelle_ch_8/` are named after the dissertation section whose figures
they generate.

| Directory | Produces | Content |
| --- | --- | --- |
| `8_1_3_cantilever_psm_vs_fem_beam/` | Fig. 8.1.3 | PSM vs. FEM on a cantilever beam benchmark, against Mattiasson's analytical large-deflection solution. Includes reference CSVs for 2/4/6/9-node Timoshenko elements and runtimes. |
| `8_3_1_CAD_PSM_FEM_side-by-side/` | Fig. 8.3.1 | Side-by-side rendering of the CAD, PSM and FEM discretisations of the same kite. |
| `8_3_3_canopy_section/` | Fig. 8.3.3 | Canopy section geometry, with and without bridle attachment. |
| `8_5_1_inflatable_beams/` | Fig. 8.5.1 | Inflatable-beam validation against Breukels' bending and torsion measurements (d130/p03, d180/p02), plus element-length and convergence studies. |
| `8_5_2_hanging/` | Fig. 8.5.2, Tab. 8.5.2 | The hanging-test campaign: PSM and FEM solves of the V3 kite, compared against photogrammetry measurements. |

Supporting directories outside `src/` are inherited from the shared thesis repository:
`Hanging_test_comparison/measurements/` holds the measured load-case point clouds that
`8_5_2_hanging` reads, and `Figures/` holds the compiled figure assets.

### The hanging test

`8_5_2_hanging/` is the core of the chapter. Ten load cases combine two internal pressures
with gravity-only, mid-span point loads (9.7 kg, 25.2 kg) and tip loads (2 kg, 5 kg):

| Case | Loading | Pressure |
| --- | --- | --- |
| 1–5 | gravity only; 9.7 kg; 25.2 kg; 2 kg tip; 5 kg tip | 0.15 bar |
| 6–10 | gravity only; 9.7 kg; 25.2 kg; 2 kg tip; 5 kg tip | 0.25 bar |

- **Inputs** — `data/`: structural geometry YAMLs for both the full and hanging-test
  configurations, in PSM and FEM flavours. `data/README.md` documents in detail how the
  hanging-test geometry is derived from the full geometry (support conditions, removal of the
  lower bridle/KCU, node renumbering) and gives validation checks to run after editing.
- **Solvers** — `Hanging_test_fem.py` and `Hanging_test_psm.py` run the load cases and write
  `.npz` results.
- **Results** — `processed_data/` is committed, so every figure and table can be regenerated
  **without re-running the solvers**. FEM results cover all ten load cases; PSM results cover
  cases 1–3, and the plotting code skips non-converged PSM cases via `PSS_CASE_BY_FEM_CASE`.
- **Figures and tables** — `plot_8_5_2.py`, `table_8_5_2.py`, `plot_initial_fem_psm.py`,
  `plot_geometry_yaml.py`, `stretching_lines.py`.

## Installation

```bash
git clone https://github.com/jellepoland/phd-dissertation-chapter-8.git
cd phd-dissertation-chapter-8
python3 -m venv venv && source venv/bin/activate
pip install -e .
```

This pulls the two solver libraries from GitHub:

- [`PSS`](https://github.com/awegroup/Particle_System_Simulator) (Particle System Simulator) — the PSM solver, pinned to `v1.0.2`
- [`kite_fem`](https://github.com/awegroup/kite_fem) — the FEM solver, tracking branch `mass_proportional_regularisation`

### ASKITE

The hanging-test solvers additionally import `kitesim` from **ASKITE**, which is not pulled
in automatically. Install the matching branch directly:

```bash
pip install "git+https://github.com/awegroup/ASKITE.git@jelle-phd-dissertation-chapter-9"
```

or clone it **alongside** this repository, which the scripts also pick up:

```bash
git clone -b jelle-phd-dissertation-chapter-9 https://github.com/awegroup/ASKITE.git
```

<https://github.com/awegroup/ASKITE/tree/jelle-phd-dissertation-chapter-9>

Only the solver and geometry-expansion scripts need it (`Hanging_test_fem.py`,
`Hanging_test_psm.py`, `stretching_lines.py`, `plot_initial_fem_psm.py`,
`plot_cad_psm_fem.py`). The figures regenerate from the committed results without it.

### LaTeX (optional)

The dissertation figures are typeset with LaTeX. If no LaTeX installation is found on
`PATH`, plot styling falls back automatically to a non-LaTeX configuration — figures then
differ only in font rendering.

## Running

Scripts are standalone and resolve their own paths relative to the repository root, so run
them directly:

```bash
python3 src/jelle_ch_8/8_5_2_hanging/plot_8_5_2.py       # hanging-test comparison figure
python3 src/jelle_ch_8/8_5_2_hanging/plot_geometry_yaml.py
python3 src/jelle_ch_8/8_1_3_cantilever_psm_vs_fem_beam/plot_8_1_3.py
```

Re-running the solvers is only necessary if you change the geometry or the solver version:

```bash
python3 src/jelle_ch_8/8_5_2_hanging/Hanging_test_psm.py --case 1
python3 src/jelle_ch_8/8_5_2_hanging/Hanging_test_fem.py
```

## Reproducibility notes

All eight figure scripts have been verified to run from a clean copy of this repository with
no access to the author's home directory.

- **Plot styling** is vendored as `src/jelle_ch_8/plot_styling.py`. A checkout of the shared
  `dissertation_plot_styling.py` placed next to the repository takes precedence when present,
  so the author's local workflow is unchanged; everyone else gets the vendored copy.
- **Committed results.** `processed_data/` and the measurement CSVs are in the repository, so
  the figures regenerate without re-running the solvers. PSM results cover load cases 1–3;
  non-converged cases are skipped with a printed warning rather than failing.

Two caveats remain for anyone re-running the *solvers* rather than the figures:

- **ASKITE** must be installed separately (see above) — it is not declared in
  `pyproject.toml`.
- **`kite_fem` is pinned to a moving branch** rather than a tag or commit, so a fresh install
  may not reproduce the committed results exactly. A few scripts also read reference data
  from a local `kite_fem/examples/validation` checkout by absolute path.

## Related publications

- J. A. W. Poland, R. Schmehl, *Modelling aero-structural deformation of flexible membrane
  kites*, [Energies **16**, 5264 (2023)](https://doi.org/10.3390/en16145264).
- J. A. W. Poland, R. Schmehl, *A virtual wind tunnel for deforming airborne wind energy
  kites*, [Journal of Physics: Conference Series **2767**, 072001
  (2024)](https://doi.org/10.1088/1742-6596/2767/7/072001).
- P. I. H. Roeleveld, J. A. W. Poland, R. Schmehl, *Fast finite element modelling of bridled
  leading-edge inflatable kites*, [Journal of Physics: Conference Series **3224**, 092021
  (2026)](https://doi.org/10.1088/1742-6596/3224/9/092021).

## Attribution

This repository is a single-branch copy of
[`PatrickRoel/Thesis`](https://github.com/PatrickRoel/Thesis), retaining its full history.
The FEM implementation and much of the surrounding material originate from Patrick
Roeleveld's MSc thesis, *Fast Structural Modeling of a Leading Edge Inflatable Kite*.
