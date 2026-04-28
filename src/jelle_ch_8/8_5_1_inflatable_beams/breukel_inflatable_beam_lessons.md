# Lessons from Breukels (2011) on Inflatable Beams

Source: J. Breukels, *An engineering methodology for kite design*, PhD dissertation, 2011.

This note extracts the lessons relevant to inflatable tubular beams from the dissertation. It focuses on the structural model, calibration experiments, validation evidence, and modelling caveats that matter for using inflatable beams in a kite or FEM-style simulation.

## 1. Why Inflatable Beams Are Used in Kites

Inflatable tubes are used because they give kites a useful compromise between stiffness, weight, robustness, and safety.

Key design motivations:

- They provide structural rigidity at low mass.
- They are impact-tolerant compared with sticks, rods, or hard spars.
- When pressure is released, the structure becomes soft fabric, which is important for safety.
- They are easy to transport and store.
- They allow a kite structure to remain flexible enough to deform under aerodynamic and bridle loads.

The central design idea is not to make the kite rigid. Breukels treats flexibility as a design feature: deformation controls canopy shape, depower behaviour, and turning performance.

## 2. Modelling Philosophy

Breukels does not try to build a detailed continuum model of fabric wrinkles. The stated objective is an engineering design model that is fast enough for virtual prototyping.

The model sits between:

- a rigid-body kite model, which misses important flexibility effects;
- a full fluid-structure-interaction or shell-FEM model, which is too expensive and detailed for iterative kite design.

The inflatable-beam model is therefore a reduced-order multi-body model:

- a tube is represented by a chain of rigid beam sections;
- adjacent sections are connected by spherical joints;
- the structural behaviour is introduced through rotational reaction torques at those joints;
- two joint rotations represent bending;
- one joint rotation represents torsion.

This means the tube geometry is not continuously deformable. Instead, the deformation is concentrated in joint rotations between rigid tube sections.

## 3. Mechanical States of an Inflatable Beam

Breukels uses the standard three-state picture for inflated tubular beams in bending:

1. **Unwrinkled state**
   - Inflation prestress is sufficient to keep the membrane in tension everywhere.
   - The response is approximately linear.
   - Classical beam concepts are most applicable.

2. **Wrinkled state**
   - Part of the tube wall can no longer carry compression.
   - The beam remains load-carrying, but its effective stiffness decreases.
   - The transition observed in experiments is gradual, not a sharp analytical threshold.

3. **Collapsed state**
   - Wrinkling has developed far enough that the section loses most of its bending capacity.
   - Breukels models this by sharply reducing bending stiffness after a fitted collapse deflection.

For torsion, Breukels describes only two practical states:

- unwrinkled;
- wrinkled.

In torsion, the response levels off rather than showing the same sharp stiffness loss as bending collapse.

## 4. Why a Pure FEM Wrinkling Model Was Not Used

Breukels discusses detailed FEM approaches, but identifies practical problems for kite design:

- FEM can correlate well in the unwrinkled state.
- Once wrinkles occur, shell/FEM models can overestimate stiffness unless wrinkling is represented carefully.
- Mesh density has a strong effect.
- For simple beams, one can refine the expected wrinkle region.
- For complex kite tube frames, wrinkle locations are not known before solving.
- Refining everywhere becomes computationally expensive.

The engineering conclusion is: for kite design, the exact wrinkle location, amplitude, and orientation are less important than the overall flexible shape and load path.

## 5. Breukels' Inflatable Beam Representation

The tube is approximated as rigid sections joined by spherical joints.

At each joint:

- bending about two local transverse axes is represented by bending torque springs;
- torsion about the tube axis is represented by a torsional torque spring;
- stiffness is nonlinear and depends on pressure, radius, and local deformation.

For a linear elastic beam, the rotational spring stiffness would be constant. For an inflatable beam, Breukels makes the stiffness empirical and state-dependent.

The joint stiffness changes as follows:

- high initial stiffness in the unwrinkled region;
- decreasing stiffness as wrinkles develop;
- very low stiffness after collapse in bending.

## 6. Experimental Basis for Bending

Breukels calibrated bending behaviour using physical tube tests.

Test setup:

- tube diameters: 8 cm, 13 cm, and 18 cm;
- tube length: 1.20 m;
- load applied at 1.00 m from the clamp;
- cantilever boundary condition;
- different internal pressures;
- tip force measured with a load cell;
- tip deflection measured with a laser sensor;
- pressure regulated with a manometer and release valve.

The pressure was observed to remain nearly constant during the tests.

The measured bending curves have the following qualitative shape:

- start at the origin;
- initially follow a near-linear stiffness;
- bend away from the initial slope as wrinkles develop;
- do not show a distinct experimental wrinkling point;
- eventually collapse.

## 7. Empirical Bending Fit

Breukels fits tip force as a function of pressure, radius, and tip deflection.

The basic curve shape is exponential saturation:

```text
F_tip = lambda_1 * (1 - exp(-lambda_2 * v))
```

The fitted coefficients are then made functions of:

- internal pressure `p`;
- beam radius `r`.

The final bending fit has the structure:

```text
F_tip = f(p, r, v)
```

with constants `C1` through `C8`.

Important lessons:

- The fit is empirical, not a first-principles material law.
- It captures the smooth load-deflection curve better than a hard wrinkling threshold.
- The reported bending fit error is about 1.91 percent for the calibration data.
- The fit does not by itself include collapse; collapse is handled separately.

## 8. Collapse Criterion in Bending

Because the bending fit extrapolates smoothly, Breukels adds a separate collapse criterion.

Collapse deflection is fitted as a function of pressure and radius:

```text
v_collapse = (C9 * r^4 + C10) * p + C11 * r^2 + C12
```

After the collapse deflection is exceeded, the bending stiffness is multiplied by a very small factor. In the ADAMS implementation described by Breukels, the post-collapse factor is `0.001`.

Lessons:

- Collapse is not predicted by the smooth load-deflection fit.
- Collapse must be added as an explicit event/branch.
- Treating the post-collapse stiffness as near-zero is a numerical design choice.
- The collapse point is essential if the simulation may enter large deformation or overload cases.

## 9. Relation Between EI and Joint Rotational Stiffness

Breukels links the empirical force-deflection curve to a rotational spring stiffness.

For a beam element of length `Delta l`, the rotational bending stiffness is related to bending stiffness by:

```text
k = EI / Delta l
```

Using cantilever beam theory:

```text
v = F_tip * l^3 / (3 * EI)
```

Breukels back-calculates an effective `EI(p, r, v)` from the measured force-deflection relation, then converts that to a rotational spring stiffness.

Important interpretation:

- `EI` is not a constant material/section property here.
- It is an effective stiffness inferred from the current pressure, radius, and deflection.
- The stiffness decreases as the beam enters the wrinkled regime.
- Small-deflection beam theory is used locally by making the rigid segments short enough that each joint rotation remains small.

## 10. Experimental Basis for Torsion

The same general tube specimens were tested in torsion.

Torsion setup:

- one tube end clamped;
- the other end rotated about the tube axis;
- torque introduced by a rotating arm;
- force measured with a load cell;
- rotation measured with a digital inclinometer;
- pressure regulated with the same type of equipment.

Observed torsion behaviour:

- initial torsional behaviour depends only weakly on pressure;
- after wrinkling, higher pressures sustain higher torque;
- stiffness tends to level off rather than collapse sharply;
- the transition to wrinkling is gradual.

## 11. Empirical Torsion Fit

Breukels fits torsional moment with an arctangent-type saturation curve:

```text
T = lambda_3 * atan(lambda_4 * phi)
```

The coefficients are functions of pressure and radius. The final torsion fit uses constants `C13` through `C19`.

The reported final torsion fit error is about 2.78 percent.

The torsional joint stiffness is obtained from:

```text
k = -T / (phi * Delta l)
```

Lessons:

- Torsion is also empirical and nonlinear.
- Pressure affects torsion less strongly in the initial region than it affects bending.
- Torsional wrinkling is gradual and does not require the same collapse branch as bending.

## 12. Coupled Bending and Torsion

Breukels first derives bending and torsion independently, then discusses their interaction.

The interaction is handled through wrinkling-load scaling factors:

- bending stiffness is scaled down when torsion consumes part of the wrinkling margin;
- torsion stiffness is scaled down when bending consumes part of the wrinkling margin.

The conceptual interaction criterion is elliptical:

```text
M / M_w + (T / T_w)^2 = 1
```

where:

- `M_w` is a bending wrinkling moment;
- `T_w` is a torsional wrinkling torque.

Lessons:

- Pure bending and pure torsion fits are incomplete for combined loading.
- Kite tubes often experience combined bending, torsion, axial loads, and joint loads.
- A robust model should reduce stiffness when combined loads approach wrinkling limits.

## 13. Axial Load Effects in Complex Tube Frames

In simple cantilever tests, bending and torsion dominate. In real kite tube frames, axial loads can matter.

Breukels introduces an effective pressure correction:

```text
p_eff = p + F_axial / (2 * pi * r * t)
```

where compression is negative and tension is positive.

Interpretation:

- axial compression lowers the effective longitudinal prestress;
- axial tension increases it;
- the local beam response should use this modified effective pressure where axial loads are significant.

Lesson for FEM implementation: if a tube member carries strong axial compression, using nominal pressure alone can overestimate stability and stiffness.

## 14. Beam Joints and Stress Concentrations

Breukels warns that angled tube joints are not equivalent to ordinary element-to-element joints along one tube.

For non-collinear tube connections:

- stress concentrations occur;
- local stiffness should be reduced;
- T-joint stress concentration factors from experiments are cited as roughly 2.6 to 3.

Breukels proposes accounting for this by multiplying local stiffness by the reciprocal of the stress concentration factor.

Lesson:

- Connection modelling is important for kite tube networks.
- Short junction elements should not be treated as ordinary uniform tube spans without considering local reinforcement, seams, load introduction, or stress concentration.

## 15. Toolbox Implementation Lessons

Breukels implemented the inflatable beams in an MSC ADAMS toolbox.

Useful implementation concepts:

- geometry is defined by nodes and beam connections;
- each element stores local radius and internal pressure;
- the beam-property file contains fitted constants;
- changing the property file allows a different tube material model;
- each joint continuously measures local angles during the simulation;
- local angles feed the nonlinear stiffness law;
- beam endpoints can be configured as free, flexible, or rigid;
- radii and pressures can be modified without rebuilding the whole model.

Lessons for code structure:

- keep tube geometry separate from material/calibration constants;
- evaluate stiffness locally per element/joint;
- allow radius and pressure to vary along a beam;
- avoid hardcoding one global tube stiffness;
- keep the model cheap enough for parameter studies.

## 16. Tapered Beams

Breukels extends the model from cylindrical beams to conical/tapered beams by varying the radius element by element.

For a tapered cantilever:

- wrinkling/collapse need not occur at the root;
- the critical location depends on both local radius and bending moment;
- bending moment is high near the root, but local radius may also be larger there;
- a smaller radius farther out may become critical.

The tapered-beam comparison checks predicted collapse location against analytical wrinkling theory. Breukels reports good correlation, with discrepancies mainly due to the discrete element nature of the model.

Lesson:

- Local radius is enough to make tapered beams a natural extension of the straight-beam model.
- Collapse location should be treated as a local result, not assumed to be at the root.

## 17. Validation Range and Extrapolation Limits

Breukels is explicit that the model is empirical and calibration-dependent.

The model is most defensible when:

- tube dimensions are comparable to the tested tubes;
- materials are comparable to the Dacron/TPU calibration beams;
- pressure ranges are comparable to the test range;
- deformations remain within the calibration envelope or moderate extrapolation.

If dimensions or materials differ substantially, new bending and torsion tests should be performed to refit constants `C1` through `C19`.

This is one of the most important lessons:

> The Breukels beam model is not a universal inflatable-beam law. It is a fitted engineering model whose validity follows the test data.

## 18. Validation Against Other Materials

Breukels compares the model against beams built from other material concepts.

### Polyester/PVC beam

Properties:

- radius about 5 cm;
- polyester fiber cloth coated in soft PVC;
- approximately 1 mm wall thickness;
- two glued seams placed near the neutral-axis plane;
- elastic adhesive used so the joint can survive inflation/deflation cycles.

Result:

- simulation underestimates experimental data by about 10 percent;
- thicker material makes collapse less sudden;
- the wrinkled area can still carry some compression;
- seams near the neutral axis can delay collapse.

### Glass-fiber braid beam

Properties:

- diameter about 15 cm;
- length about 1 m;
- nylon bladder;
- glass-fiber braid over the gas barrier;
- braid clamped at both ends, not bonded continuously to the bladder.

Result:

- clear correlation between simulation and experiment;
- at low bending moments, agreement is within a few percent;
- near collapse, error grows to roughly 5 to 10 percent;
- simulation predicts collapse at a lower tip force than measured.

Lesson:

- The model is useful for predicting general beam shape and stiffness trends.
- Material thickness, seam design, reinforcement, and braid behaviour affect collapse and post-wrinkle stiffness.
- Low-load predictions are more reliable than near-collapse predictions.

## 19. Relation to Kite Airfoil/Canopy Modelling

In leading-edge inflatable kites, the tube is not just a structural beam. It is also the leading-edge nose of the airfoil.

Consequences:

- tube bending changes canopy geometry;
- tube torsion changes local angle of attack;
- strut and leading-edge flexibility move the trailing edge;
- aerodynamic force distribution interacts with tube deformation;
- local production faults or local stiffness variations can show up as twist and shape mismatch.

Breukels notes that the canopy can act as a shear web between structural members, even if the fabric itself has negligible bending stiffness.

Lesson:

- For inflatable kites, beam deformation and aerodynamic geometry cannot be fully separated.
- Tube stiffness affects both structural load paths and aerodynamic performance.

## 20. Kiteplane Beam Construction Data

Breukels gives useful practical design numbers for a Kiteplane structure.

Inflatable beam specifications include:

- nominal pressure: 0.400 bar;
- leading-edge front beam root diameter: 0.151 m;
- leading-edge front beam tip diameter: 0.100 m;
- leading-edge rear beam root diameter: 0.214 m;
- leading-edge rear beam tip diameter: 0.142 m;
- tail beam main diameter: 0.163 m;
- tail beam end diameter: 0.084 m;
- horizontal tail front beam diameter: 0.126 m;
- horizontal tail rear beam diameter: 0.062 m;
- vertical tail root beam diameter: 0.084 m;
- vertical tail tip beam diameter: 0.042 m.

Material surface densities:

- beam outer layer: Dacron, 170 g/m^2;
- beam inner bladder: 100 micron TPU, 100 g/m^2;
- canopy surfaces: polyester, 50 g/m^2;
- beam-structure estimate includes about 10 percent extra for stitches, valves, Velcro, etc.

Lessons:

- inflated beam mass is not just fabric mass;
- bladder, seams, valves, and joining features are non-negligible;
- air volume can contribute to inertia and should be included for dynamic models;
- realistic kite beams are tapered and pressure-stabilized, not uniform ideal cylinders.

## 21. Coefficients Listed by Breukels

Appendix G gives the coefficients for the fitted inflatable tube model.

### Beam bending

| Coefficient | Value |
|---|---:|
| C1 | 6582.82 |
| C2 | -272.43 |
| C3 | 40852.38 |
| C4 | 14.31 |
| C5 | 271865251.42 |
| C6 | 215.93 |
| C7 | 14021.79 |
| C8 | -589.05 |

### Beam collapse

| Coefficient | Value |
|---|---:|
| C9 | 322.55 |
| C10 | 0.0239 |
| C11 | 5.3833 |
| C12 | 0.0461 |

### Beam torsion

| Coefficient | Value |
|---|---:|
| C13 | 1467 |
| C14 | 40.908 |
| C15 | -191.8 |
| C16 | 47.406 |
| C17 | -17703 |
| C18 | 358.05 |
| C19 | 0.0918 |

These constants should be treated as calibration constants for the tested material/tube family, not generic constants for all inflatable beams.

## 22. Practical Lessons for Our Inflatable-Beam FEM Work

### Use local stiffness, not one global EI

Breukels' model is local: each element/joint should use its own radius, pressure, and deformation state.

### Treat pressure as a structural variable

Internal pressure is not a cosmetic input. It affects:

- prestress;
- bending stiffness;
- collapse deflection;
- wrinkling margin;
- combined-load capacity.

### Radius is a first-order design variable

Radius strongly affects:

- bending response;
- collapse threshold;
- torsional capacity;
- tapered-beam collapse location.

### Collapse is a separate phenomenon

A smooth stiffness curve cannot be trusted past collapse. If operating near collapse, the code needs a collapse branch or failure criterion.

### Mesh refinement should preserve local deformation interpretation

Breukels' multi-body formulation evaluates local joint rotations. A finite-element implementation should likewise use local deformation measures rather than interpreting a global tip-deflection fit naively for every element.

### Do not overclaim validity outside calibration data

The fitted constants are only as good as their calibration envelope. New materials, different wall thicknesses, different seam layouts, or braided reinforcements can change collapse and post-wrinkle response.

### Junctions need special care

Short elements near struts, T-joints, or leading-edge attachments are not ordinary beam sections. They may require:

- stress concentration factors;
- local stiffness knockdowns;
- reinforced joint properties;
- different boundary assumptions.

### Design-level accuracy is the objective

Breukels' target is not detailed wrinkle prediction. The model is considered acceptable if it predicts:

- general deformed shape;
- stiffness trends;
- load paths;
- approximate collapse or wrinkling behaviour;
- design sensitivities to pressure, diameter, and material.

## 23. Main Takeaways

1. Inflatable kite beams are pressure-stabilized, nonlinear, and calibration-dependent.
2. The useful engineering model is local, empirical, and cheap to evaluate.
3. Bending has three states: unwrinkled, wrinkled, collapsed.
4. Torsion is nonlinear but does not show the same sharp collapse branch as bending.
5. Pressure, radius, and local deformation must enter the stiffness law.
6. Collapse requires an explicit criterion.
7. Tapered beams can be handled by varying radius locally.
8. Axial compression reduces effective pressure and should reduce stability margin.
9. Angled tube joints introduce stress concentrations and should not be modelled as ordinary straight beam sections.
10. Breukels' constants are valid mainly for comparable Dacron/TPU inflatable kite tubes.
11. Other materials require refitting from bending and torsion tests.
12. The model is accurate enough for design-level shape prediction, especially away from collapse.
13. The leading-edge tube is both structure and airfoil geometry, so tube deformation directly affects aerodynamic performance.
14. For thesis Chapter 8.5, Breukels supports the use of a reduced-order inflatable beam law, but only with clear statements about calibration range and near-collapse limitations.
