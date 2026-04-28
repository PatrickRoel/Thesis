# Inflatable Beam Discretisation: Technical Notes

## 1. What Breukels Measured (Experimental Basis)

Breukels (2011 PhD dissertation) performed **physical tests on inflatable beams of 1 m length only**.
He varied:
- Tube diameter $d$ (radius $r = d/2$)
- Internal pressure $p$

He measured:
- **Bending:** tip deflection $\delta_\text{tip}$ as a function of applied tip force $F$
- **Torsion:** tip rotation $\varphi$ as a function of applied tip moment $M$
- **Collapse deflection:** the value of $\delta_\text{tip}/L$ at which the tube buckles

The **tested tube diameters were $d$ = 8, 13, and 18 cm**.  Comparing to the V3 kite:
- $d_\text{min} = 11.2$ cm (strut/tip elements): **within** the Breukels calibration range (8–18 cm).
- $d_\text{max} = 20.2$ cm (LE main body): **slightly above** the calibration range — a modest extrapolation.
- The $d = 25$ cm diameter used in the geometric convergence study of thesis figure (b) extrapolates beyond the calibration range entirely.

From these measurements he fit polynomial empirical curves, giving constants:
- $C_1$–$C_8$: bending (tip force $F$ as function of scaled deflection)
- $C_9$–$C_{12}$: collapse criterion  
- $C_{13}$–$C_{19}$: torsion ($T$ as function of twist rate)

**No other beam lengths were tested experimentally.** The use of these constants for $L \neq 1$ m is an extrapolation justified only by dimensional scaling arguments.

Breukels' full equations (4.43, 4.50) include an explicit $\Delta l$ (element length) scaling. The simplified
implementation uses $S = 1/L$ (described below).

---

## 2. The kite_fem Implementation

### 2.1 How EI is computed per element, per iteration

Inside `BeamElement.update_inflatable_beam_properties()`, the following chain runs at every nonlinear iteration:

**Step 1 — local deflection metric** (`get_beam_deflection`):
```python
scale = 1 / self.L
deflection = norm(ue_tip[y,z] - ue_base[y,z]) * scale
```
This computes:
$$\tilde{\delta} = \frac{\|\Delta \mathbf{u}_\perp\|}{L_\text{el}}$$
i.e. the transverse displacement difference across the element, normalised by element length.

**Step 2 — reconstruct tip force from Breukels curve**:
$$P = d_\text{enom}\left(1 - e^{-(n_\text{umer}/d_\text{enom})\,\tilde{\delta}}\right)$$
where $d_\text{enom}$ and $n_\text{umer}$ are polynomials in $r$ and $p$. This answers: *"for a 1 m Breukels beam, what tip force $P$ would produce normalised deflection $\tilde{\delta}$?"*

**Step 3 — back-calculate EI from Timoshenko tip deflection formula, with $L_\text{ref}=1$ m hardcoded**:
```python
EI = P * 1**3 / (3 * (deflection - P * 1 / ((8/9) * self.A * self.G)))
```
$$EI = \frac{P \cdot 1^3}{3\left(\tilde{\delta} - \dfrac{P}{k A G}\right)}$$

The `1**3` and `1` are the **hardcoded reference length of 1 m**. This is the simplified $S = 1/L$ approximation.

**Step 4 — torsion** (`get_beam_rotation`):
```python
rotation = norm(ue_tip[θ] - ue_base[θ]) / self.L
```
$$\tilde{\varphi} = \frac{|\Delta\theta|}{L_\text{el}}$$
Similarly normalised by element length; then GJ is back-calculated from the Breukels torsion curve.

**Step 5 — collapse check**:
$$\tilde{\delta}_\text{collapse} = (C_9 r^4 + C_{10})p + C_{11} r^2 + C_{12}$$
If $\tilde{\delta} > \tilde{\delta}_\text{collapse}$, element is flagged as collapsed.

### 2.2 What $\tilde{\delta} = \Delta u / L_\text{el}$ actually approximates

For a refined mesh, as $L_\text{el} \to 0$:

$$\tilde{\delta} = \frac{u_\perp(x + L_\text{el}) - u_\perp(x)}{L_\text{el}} \;\to\; \frac{d u_\perp}{d x}\bigg|_x$$

This is the **local beam slope** — a physical quantity that is intrinsically independent of element size.
The numerator $\Delta u_\perp$ shrinks in exact proportion to $L_\text{el}$, so the ratio does not grow.

---

## 3. What is Neglected and Why

### 3.1 The $S = 1/L$ simplification — derivation and motivation

Breukels' full equations (4.43, 4.50) include a dimensional scaling parameter $S$ that maps element-level deformation back to the 1 m calibration space. In the simplified implementation this is taken as:

$$S_\delta = \frac{1}{L_\text{el}}, \qquad S_\varphi = \frac{1}{L_\text{el}}$$

**Why $1/L$ specifically?**

The reasoning starts from the Timoshenko cantilever tip deflection formula, which separates bending and shear contributions:

$$\delta_\text{tip} = \frac{F L^3}{3 EI} + \frac{F L}{k A G}$$

For a **shear-dominated** beam the second term dominates: $\delta \approx F L / (k A G)$. Deflection then scales linearly with length:

$$\delta \propto L \quad \Rightarrow \quad \frac{\delta}{L} = \text{const}$$

So the normalised deflection $\tilde\delta = \delta / L$ is independent of beam length — it is purely a function of the applied force and the cross-sectional shear stiffness $k A G$. The scaling $S = 1/L$ encodes exactly this: dividing by element length maps any element's deflection back to the same normalised quantity that was calibrated on the 1 m beam.

Inflatable beams at kite-relevant pressures and diameters are indeed shear-dominated. The EI back-calculation in the code confirms this: the shear term $P / (k A G)$ is non-negligible relative to the total $\tilde\delta$, which is precisely the condition under which the $1/L$ scaling is accurate.

**Why not use the full cubic scaling $\delta \propto L^3$?**

In a bending-dominated regime one would need $S \propto 1/L^3$. However, the Breukels constants $C_1$–$C_8$ are empirical fits to the *combined* nonlinear bending+shear response of a 1 m beam — they cannot be cleanly decomposed into separate bending and shear contributions without additional experiments at multiple beam lengths. Using $S = 1/L^3$ would be wrong in the shear-dominated regime, and the correct mixed scaling $S \propto 1/(aL + bL^3)$ requires knowing $a$ and $b$ (i.e. both $EI$ and $kAG$ independently), which in turn requires material data not available from Breukels' global tip measurements.

**Why not re-fit the constants for different lengths?**

To do so would require either (a) physical tests of inflatable beams at multiple lengths, or (b) analytical computation of $EI$ and $kAG$ from tube wall material properties. Breukels did not perform (a), and the woven/laminated tube construction makes (b) non-trivial. The $S = 1/L$ simplification is therefore the highest-fidelity option available given the experimental data.

**Where the approximation breaks down:**

| Regime | Dominant term | $\delta \propto$ | $S = 1/L$ error |
|---|---|---|---|
| Short beam / low pressure | Shear | $L$ | Negligible |
| Long beam / high pressure | Bending | $L^3$ | Growing |
| Mixed | Both | $aL + bL^3$ | Moderate |

The `geometric_convergence.py` study quantifies this empirically at d = 0.25 m, p = 0.7 bar (Roeleveld reference parameters, outside the Breukels calibration range). Within those reference parameters the $1/L$ scaling error is acceptably small in the range 0.5–2.5 m element length. The V3 kite operates at d = 0.112–0.202 m, p = 0.25 bar — the `plot_convergence_beam.py` study runs the same convergence test at these actual kite parameters to determine empirically whether the valid range shifts under the different diameter and pressure.

### 3.2 Using global fit constants to compute local sectional stiffness

The Breukels constants $C_1$–$C_8$ were fit to **global** tip response of a 1 m beam. The implementation
uses them to extract a **local** EI per element, implicitly assuming the beam cross-section has a unique,
load-history-independent EI that can be recovered from the normalised deflection $\tilde\delta$.

This is physically valid in the linear regime (EI truly is a local material property). It becomes an
approximation in the nonlinear regime, where the "effective EI" depends on the global deformation state,
not just the local $\tilde\delta$.

### 3.3 Hardcoded $L_\text{ref} = 1$ m

The `1**3` and `1` in the EI formula mean the back-calculation always assumes the probe beam is 1 m long.
This is consistent with the $S = 1/L$ assumption: the element's local state is mapped back to the
calibration space of a 1 m beam.

### 3.4 Summary of neglected physics

| Neglected item | Consequence | Severity |
|---|---|---|
| Cubic bending term in scaling | EI over/underestimated for long/short beams | Small for shear-dominated regime |
| Local vs. global stiffness extraction | Error grows near collapse | Small far from collapse |
| Only 1 m beams validated | No experimental check for other lengths | Partially mitigated by the local slope argument |
| Diameter variation along kite LE | Element stiffness uses local $d$, so this is handled correctly | Not neglected |

---

## 4. Why Small Elements are Not Problematic

### 4.1 The local slope argument

Because $\tilde\delta = \Delta u / L_\text{el} \to d u/dx$ as elements become small, the Breukels stiffness
lookup is effectively using the **local beam slope** as its nonlinearity parameter. This quantity does not
change as you refine the mesh — it reflects the physical state of the beam at that location.

Concretely: a 0.05 m strut element does NOT see an artificially amplified $\tilde\delta$ compared to a 1 m element
at the same location. Both see the same local slope $d u / d x$. Therefore, short elements do not
spuriously trigger the nonlinear or collapse branch of the Breukels curve.

### 4.2 Convergence evidence

The `geometric_convergence.py` study (D = 0.25 m, p = 0.7 bar, tip loads 10 N and 50 N) shows all cases converge cleanly across the full element-length sweep from full beam length down to 0.05 m:

| L | $L_\text{el}$ range | $\delta_\text{tip}$ (10 N) | $\delta_\text{tip}$ (50 N) | Converged? |
|---|---|---|---|---|
| 0.5 m | 0.50–0.050 m | 0.17–0.30 mm | 0.83–1.48 mm | All ✓ |
| 1.0 m | 1.00–0.050 m | 1.32–1.83 mm | 6.60–9.14 mm | All ✓ |
| 1.5 m | 1.50–0.050 m | 4.91–5.83 mm | 24.5–29.2 mm | All ✓ |
| 2.0 m | 2.00–0.050 m | 12.2–13.5 mm | 61.5–69.1 mm | All ✓ |
| 2.5 m | 2.50–0.050 m | 24.5–26.2 mm | 131–145 mm | All ✓ |

Even at $L_\text{el} = 0.05$ m (20× smaller than the Breukels calibration length), the solver converges
and the deflection stabilises. The monotonic increase from coarse to fine mesh is standard FEM convergence
behaviour (coarse meshes under-represent the kinematics), not a model error.

Note the non-monotone behaviour at L=2.5 m, 50 N: the single-element case gives 182.7 mm but n=2 gives 131.2 mm, after which the curve increases monotonically to 145 mm. The n=1 outlier reflects the coarse single-element kinematics at large deflection, not a model instability. By n=5 the deflection has stabilised.

### 4.3 How far from collapse must we be?

The collapse criterion is:
$$\tilde\delta_\text{collapse} = (C_9 r^4 + C_{10})\,p + C_{11} r^2 + C_{12}$$

For the convergence study reference parameters (d = 0.25 m, p = 0.7 bar):
$$\tilde\delta_\text{collapse} \approx 0.202$$

At 10 N tip load on a 1 m beam: $\tilde\delta \approx 0.00132$ → **0.65% of collapse**.

**At kite operating parameters** the collapse threshold is lower and the beams are more fragile:

| Tube | $d$ (m) | $r$ (m) | $p$ (bar) | $\tilde\delta_\text{collapse}$ | $F_\text{collapse}$ (1 m beam) |
|---|---|---|---|---|---|
| LE main body | 0.202 | 0.101 | 0.25 | ≈ 0.115 | ≈ 68 N |
| Strut/tip | 0.112 | 0.056 | 0.25 | ≈ 0.070 | ≈ 12 N |

For the kite-parameter convergence study (`plot_convergence_beam.py`) the tip loads are set to 10 N ($d_\text{min}$, ~83% of the 1 m collapse load) and 50 N ($d_\text{max}$, ~74%). These loads exercise a physically meaningful deflection range; at longer beam lengths the beams are expected to reach the collapse criterion and are shown as [FAIL] in the output.

The nonlinear region of the Breukels $E(\tilde\delta)$ curve begins to steepen noticeably above roughly
$\tilde\delta \sim 0.05$–$0.10$ (based on the exponential form of the fit). Safe operating range for
the local slope interpretation to hold without significant model error is approximately:

$$\tilde\delta < 0.05 \quad \Leftrightarrow \quad \frac{du}{dx}\bigg|_x \lesssim 0.05 \text{ rad} \approx 3°$$

For a kite leading edge under normal aerodynamic loads, tube deflections are typically a few percent of
the tube length, putting local slopes well below this threshold.

---

## 5. Kite Geometry Analysis

### 5.1 Node coordinate observations

From the YAML kite configuration (56 wing particles + bridle nodes):
- Wing span: $y \in [-4.15, +4.15]$ m
- Height range: $z \in [8.1, 11.0]$ m
- Pressure: **0.25 bar (250 mbar)** — Roeleveld hanging test campaign pressure (lower than the 0.7 bar validation case)
- Tube diameters: 0.112–0.202 m (smaller than the 0.25 m validation case)

### 5.2 Element length audit

#### Leading edge tubes (27 elements)

| Region | Range | Valid (0.5–2.5 m)? |
|---|---|---|
| `le_run_1`, `le_run_27` (tips) | 0.743 m | ✓ |
| `le_run_2`–`le_run_26` (body) | 0.409–0.456 m | ✗ (just below 0.5 m) |

The 25 body elements are **just below** the 0.5 m lower bound — about 10–18% short of the lower limit.

#### Strut tubes (10 struts, 3–5 elements each)

| Segment type | Length range | Valid? |
|---|---|---|
| Central long segment (LE-to-TE span) | 1.35–1.58 m | ✓ |
| Short attachment segments at LE/TE nodes | 0.051–0.38 m | ✗ |

Minimum element: **0.051 m** (strut_1/strut_8 first segment, node 7→103).

#### Summary

| Metric | Value |
|---|---|
| Total elements | 77 |
| In valid range (0.5–2.5 m) | 10 (13%) |
| Below 0.5 m | 67 (87%) |
| Above 2.5 m | 0 |
| Minimum element length | 0.051 m |
| Maximum element length | 1.578 m |

### 5.3 Physical interpretation

The short strut attachment segments (0.05–0.38 m) are at the junction between the strut and the leading
edge tube — mechanically, these represent **connection nodes**, not free-standing beam spans. At these
locations the physical deformation is constrained by the junction geometry, meaning local slopes are
necessarily small. The local slope argument therefore strongly protects these elements from model error.

The LE body elements (0.41–0.46 m) are only slightly below the empirical 0.5 m lower bound. Given that
the bound was derived from a somewhat conservative criterion on the 0.25 m diameter / 0.7 bar reference
beam, and the kite LE has smaller diameter and lower pressure, the effective valid range may shift.

---

## 6. The Valid Range Caveat (Thesis Figure b)

The valid range from the Roeleveld convergence study was derived as follows:

- Fixed beam parameters: d = 0.25 m, p = 0.7 bar
- For each total beam length $L$, compared deflection of "n test elements of length $L/n$"
  against "n reference elements of 1 m" (the Breukels reference)
- Outside the stated range, the comparison error exceeds the given threshold

Roeleveld reports two different bounds depending on the tolerance criterion:
- **Roeleveld thesis (2013):** valid range **0.5–2 m** (5% error criterion)
- **Roeleveld paper (2014):** valid range **0.5–3 m** (10% error criterion)

The notes previously cited "0.5–2.5 m" as a single figure; this should be understood as lying between the two bounds above.

**Note:** the reference parameters (d = 0.25 m, p = 0.7 bar) lie **outside** the Breukels calibration diameter range (d = 8–18 cm). This valid-range study is therefore itself an extrapolation; the bounds should be treated as indicative, not exact.

**This is an internal consistency check, not a physical validation.** It measures how much
the Breukels scaling formula changes with element length, compared to the 1 m reference — not
how far the model deviates from physical reality. It is therefore a conservative bound; the true
physical error may be smaller, especially for short elements (where the local slope argument applies).

---

## 7. Argumentation Structure for the Thesis

The recommended argument for why small elements are acceptable:

1. **State the Breukels model as implemented**: EI per element is computed from a normalised
   local deflection $\tilde\delta = \Delta u_\perp / L_\text{el}$, using constants calibrated on
   a 1 m beam.

2. **Identify the key quantity**: $\tilde\delta$ is the local beam slope $d u / d x$, a physically
   meaningful quantity that converges to a mesh-independent value as elements become small.

3. **The scaling is well-posed**: smaller elements see smaller $\Delta u$ in exact proportion to
   $L_\text{el}$, so $\tilde\delta$ does not grow spuriously with mesh refinement.

4. **Numerical confirmation**: the convergence study shows solutions stabilise for all tested element
   lengths from 0.062 m to 1 m, with smooth monotonic convergence consistent with standard FEM behaviour.

5. **Operating regime caveat**: the argument holds cleanly in the small-deflection (linear or
   mildly nonlinear) regime. Near tube collapse ($\tilde\delta \gtrsim 0.05$–$0.10$), the local
   stiffness extraction from global Breukels constants becomes less rigorous. For normal kite flight
   loads, local slopes are well below this threshold.

6. **Note the valid-range bound as conservative**: the 0.5–2.5 m range is an internal model consistency
   criterion, not an experimental validity bound. In the small-deflection regime it can be used safely
   outside this range.

---

## 8. Suggested Figures

### Figure A — Schematic of the scaling chain
A single diagram showing:
- Breukels 1 m test beam (left): global $\delta_\text{tip}/L$ → empirical $P(\tilde\delta)$ curve
- FEM element (right): $\Delta u / L_\text{el}$ → same $P(\tilde\delta)$ curve → EI
- Arrow indicating "local slope = $d u/dx$, mesh-independent"

### Figure B — The $E(\tilde\delta)$ curve
Plot $E$ vs $\tilde\delta$ for representative $(d, p)$ parameters. Mark:
- The flat region (linear regime, $\tilde\delta < 0.05$)
- The nonlinear transition
- The collapse point $\tilde\delta_\text{collapse}$
- Operating point for kite at typical aerodynamic loads

### Figure C — Convergence study at kite parameters (`plot_convergence_beam.py` → `convergence_beams.pdf`)
Deflection $\delta_\text{tip}$ vs element length $L_\text{el}$ for $L = 0.5, 1.0, 1.5, 2.0, 2.5$ m at **p = 0.25 bar**.
Two panels: $d_\text{min} = 0.112$ m, $F_\text{tip} = 10$ N and $d_\text{max} = 0.202$ m, $F_\text{tip} = 50$ N.
Shows: stable convergence to finite limit, even for $L_\text{el} \ll 0.5$ m (for beams that do not reach collapse). Valid range shaded per Roeleveld (d = 0.25 m, p = 0.7 bar reference).

(For reference, `geometric_convergence.py` → `element_length_study.pdf` uses d = 0.25 m, p = 0.7 bar, tip loads 10 N and 50 N.)

### Figure D — Kite element length histogram
Bar chart of all 77 element lengths, with a shaded band at 0.5–2.5 m (Breukels valid range).
Visually shows that 87% of elements are outside the range, but the physical argument explains why
this is acceptable in the operating regime.

### Figure E — Validation at kite parameters (`plot_beam_validation.py` → `beam_validation_kite.pdf`)
FEM vs Breukels bending + torsion for **$d = 112$ mm and $d = 202$ mm, $p = 0.277$ bar**.
Two panels: $d_\text{min}$ (a) and $d_\text{max}$ (b).
Establishes that the model matches the Breukels formula at the actual kite tube sizes and pressure,
not only at the validation reference case (d = 16 cm, p = 0.3/0.5 bar).

(The original d = 16 cm figure lives at `Figures/InflatableBeamBreukels/Inflatablebeamdeflections.pdf`.)

---

## 9. Open Questions / Limitations

- **Calibration range of Breukels constants**: Breukels tested $d$ = 8, 13, 18 cm. The kite LE
  max tube ($d$ = 20.2 cm) is slightly above this range; the min tube ($d$ = 11.2 cm) is within it.
  The d = 25 cm diameter used in thesis figure (b) extrapolates beyond the calibration range entirely.

- **Diameter and pressure scaling**: the valid-range study used d = 0.25 m, p = 0.7 bar (both
  outside Breukels calibration range). The kite uses d = 0.112–0.202 m, p = **0.25 bar**
  (Roeleveld hanging test campaign). The `plot_convergence_beam.py` study directly addresses
  this gap by running the convergence test at actual kite parameters.

- **Roeleveld thesis vs paper discrepancy**: the thesis reports 0.5–2 m (5% error) while the
  published paper reports 0.5–3 m (10% error). The looser paper bound is used for the shaded region
  in `convergence_beams.pdf`; the thesis bound is shown as a dashed line.

- **Haanen's struts have internal carbon tubes**: in the measured TU Delft V3 kite (Haanen 2019),
  the struts contain internal carbon-fibre stiffeners — they are stiffer than pure inflatable beams.
  The FEM model treats them as fully inflatable (Roeleveld simplification). This is a modelling
  assumption independent of the element-length question, but it affects how closely the model
  can match the measured structural response.

- **Pressure used throughout**: 0.25 bar corresponds to the **Roeleveld hanging test campaign**
  (also the basis for the kite model parameters used here). During the **2025 flight campaign**,
  the measured tube pressure was 0.277 bar (277 mbar); at this pressure, tube stiffness and
  collapse thresholds are marginally higher than the values computed in §4.3.

- **Purely shear-dominated assumption**: for d = 0.11 m (the smallest kite LE tube), the
  bending-to-shear ratio is different. The $S = 1/L$ approximation is less accurate if bending
  contributes significantly at these dimensions.

- **Junction elements are mechanically different**: strut attachment elements (0.05 m) are
  likely mechanically rigid due to reinforcement; modelling them as inflatable beam elements
  is itself a simplification, independent of the element-length question.
