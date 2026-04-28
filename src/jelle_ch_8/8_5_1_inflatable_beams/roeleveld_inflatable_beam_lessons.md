# Lessons from Roeleveld on Inflatable Beams

Sources:

- P. I. H. Roeleveld, *Fast finite element modelling of bridled leading-edge inflatable kites*, MSc thesis, 2026.
- P. I. H. Roeleveld, J. A. W. Poland, and R. Schmehl, *Fast finite element modelling of bridled leading-edge inflatable kites*, paper draft, 2026.

This note extracts the lessons relevant to inflatable beams, especially leading-edge and strut modelling for LEI kites. It focuses on what Roeleveld adds on top of Breukels: translating empirical inflatable-beam laws into a reduced nonlinear finite-element model, comparing FEM against PSM, validating on the TU Delft V3 kite, and identifying practical limits.

## 1. Central Modelling Problem

Roeleveld's work starts from a practical problem in LEI kite simulation:

- the bridle system is geometrically complex and strongly affects kite shape;
- the inflatable leading edge and struts provide bending and torsional stiffness;
- the canopy deforms and billows;
- the full kite experiences large rotations and displacements;
- the model must still be fast enough for design iteration and aero-structural coupling.

Earlier particle-system models were useful for resolving bridles and canopy behaviour, but they neglected or simplified the bending stiffness of the inflatable structure. That forced simplifications in the bridle attachment geometry. Roeleveld's goal is to include the inflatable beam structure without making the model too expensive.

## 2. Main Conclusion

The main conclusion is that a reduced nonlinear FEM using tuned Timoshenko beam elements is a practical way to model LEI kite inflatable structures.

Key claims:

- Inflatable leading edge and struts can be represented with two-node Timoshenko beam elements.
- The beam elements can be tuned to reproduce Breukels' empirical inflatable-beam bending and torsion behaviour.
- A co-rotational FEM framework can handle the large rotations and displacements of a kite structure.
- Bridle lines, pulleys, canopy springs, and inflatable beams can be resolved in one structural model.
- This gives better fidelity than the earlier simplified PSM wing, while avoiding the huge cost of membrane/shell pressure models.

## 3. Why Geometric Nonlinearity Is Necessary

Roeleveld emphasizes that LEI kites require a geometrically nonlinear approach.

Reasons:

- The kite undergoes large displacements and rotations.
- Bridle-line directions change as the kite deforms.
- Canopy and bridle stiffness directions rotate with the structure.
- Aerodynamic forces depend on the deformed shape.
- Inflatable beams have stiffness that depends on pressure and deformation.

The selected framework is co-rotational FEM:

- element rigid-body motion is separated from element deformation;
- large element rotations can be represented;
- element strains can remain relatively small;
- the formulation works well for bridle lines and beam elements.

This is a good match for LEI kites, where global shape changes are large but the local deformation in each beam or line element is intended to remain moderate.

## 4. Why FEM Was Chosen Over PSM for Inflatable Beams

Roeleveld compares two ways to include beam stiffness:

1. **Particle-spring model beam representation**
   - A beam segment must be built from multiple particles and many springs.
   - A truss-like equivalent beam section can reproduce bending.
   - A high-discretisation PSM can match large-deflection cantilever results.
   - But each extra beam segment adds many degrees of freedom and spring connections.

2. **Finite-element beam representation**
   - A two-node beam element adds fewer degrees of freedom for the same structural span.
   - Timoshenko beam elements are available and efficient.
   - Even low-DOF FEM beam models perform well for moderate load parameters.
   - The approach scales better to a full kite.

Roeleveld reports that one added FEM beam element adds one node with six degrees of freedom, while adding an equivalent PSM beam segment adds four particles with three translational degrees of freedom each, plus many spring connections. The FEM approach is therefore preferred for kite-scale inflatable-beam modelling.

## 5. Cantilever Benchmark Lesson

The cantilever beam benchmark is used as the selection problem.

Outputs compared:

- normalized vertical displacement;
- normalized horizontal displacement;
- tip rotation;
- large-deflection behaviour against Mattiasson-type reference data.

Lessons:

- PSM can reproduce beam bending if it is sufficiently discretized.
- A coarse PSM representation is less accurate while still being relatively costly.
- FEM with Timoshenko beam elements is more efficient and accurate enough in the relevant range.
- FEM is the more favourable approach for scaling to a full LEI kite.

This is the reason the later kite model uses FEM for the inflatable leading edge and struts.

## 6. Inflatable Beam Physics Used

Roeleveld follows Breukels' view of inflatable beams:

- structural strength comes from pressure-induced prestress;
- the response is nonlinear because stiffness depends on pressure, radius, deflection, and twist;
- the effective bending stiffness is not a constant `EI`;
- wrinkling and collapse make the response deviate from ordinary beam behaviour.

The important practical statement is:

> A conventional constant-`EI` beam is not sufficient across the whole deformation range of an inflatable beam.

Bosch's earlier simplification of using one constant `EI` is identified as problematic because it can overpredict stiffness at large deflection and underpredict stiffness at small deflection.

## 7. Timoshenko Beam Mapping

The leading edge and struts are modelled as circular Timoshenko beam elements.

For a circular section:

```text
A = pi r^2
I_y = I_z = pi r^4 / 4
k = 8/9
```

The element stiffness matrix is conventionally a function of:

```text
K_e = K_e(E, G, A, I_y, I_z, k, L)
```

For a circular tube-like beam in the implementation, this reduces conceptually to:

```text
K_e = K_e(E, G, r, L)
```

But `E` and `G` are not treated as ordinary fixed material constants. Instead, they are recalculated from Breukels' empirical inflatable-beam relations.

## 8. Effective E from Bending

Roeleveld combines Breukels' fitted tip-force relation with Timoshenko beam theory.

The Timoshenko tip deflection expression includes both bending and shear:

```text
v = P L^3 / (3 E I) + P L / (k G A)
```

Solving for `E` gives an effective Young's modulus that depends on pressure, radius, and deformation:

```text
E = P L^3 / (3 I (v - P L / (k G A)))
```

The force `P` is obtained from Breukels' empirical fit:

```text
P = P(p, r, v)
```

Therefore:

```text
E = E(p, r, v, ...)
```

Lessons:

- The FEM element is not a true material model of the fabric.
- `E` is an equivalent value chosen so the Timoshenko beam reproduces inflatable-beam bending.
- `E` must be updated as deformation changes.
- The bending stiffness matrix is nonlinear because `E` is nonlinear.

## 9. Effective G from Torsion

Roeleveld similarly derives an effective shear modulus from torsion.

The torsion relation is:

```text
phi = T L / (G J)
```

For a circular section:

```text
J = 2 I
```

So:

```text
G = T L / (2 phi I)
```

The torque `T` is obtained from Breukels' empirical torsion fit:

```text
T = T(p, r, phi)
```

Lessons:

- The torsional stiffness is also an equivalent stiffness.
- It must be updated as local twist changes.
- In the one-meter validation, torsion matched Breukels' fitted relation exactly in the reported results.

## 10. Iterative Nonlinear Stiffness Update

The FEM uses Newton-Raphson iterations.

At each iteration:

1. Element geometry is updated.
2. Local element displacements are computed through the co-rotational frame.
3. Local beam deflection and twist are evaluated.
4. Effective `E` and `G` are updated from pressure, radius, deflection, and rotation.
5. The element stiffness matrix is reassembled.
6. Internal forces are updated.
7. The global residual is solved again.

This is the key implementation pattern:

```text
K_e = K_e(p, r, L, u_e)
```

rather than:

```text
K_e = K_e(E_const, G_const, r, L)
```

## 11. Scaling Breukels' One-Meter Fits to Other Element Lengths

Breukels' empirical equations were based on one-meter beam behaviour. Roeleveld therefore introduces scaling factors to map an element of length `L` back to a one-meter equivalent input for Breukels' equations.

The local transverse deflection and twist are scaled approximately as:

```text
S_v approx 1 / L
S_phi = 1 / L
```

Interpretation:

- Twist scaling is directly linear with length.
- Deflection scaling assumes shear deformation is dominant.
- This is most defensible for short, stocky inflatable beams.
- It becomes less reliable for long, slender beams where bending deflection scales with `L^3`.

This is one of the most important assumptions in Roeleveld's implementation.

## 12. Element Length Limit

Roeleveld investigates how far the one-meter Breukels calibration can be stretched to other element lengths.

Thesis result:

- one-meter beam element matches Breukels well;
- torsion is captured exactly;
- bending is slightly stiffer;
- element-length scaling was tested against reference beams made of validated one-meter elements;
- in the thesis, the deflection error remains within about 5 percent between 0.5 m and 2 m;
- the thesis text states the element is considered valid between zero and two meters, but the practical figure/text emphasis is that the reliable band is around 0.5 m to 2 m.

Paper result:

- the paper reports a 10 percent margin between 0.5 m and 3 m;
- the paper therefore presents a somewhat broader usable range.

Synthesis:

- The conservative range is about `0.5 m <= L <= 2 m`.
- The paper supports a looser design range up to about 3 m under the investigated conditions.
- Very short elements and long/slender elements should be treated cautiously.

## 13. Why Element Length Matters

The element-length issue comes from using Breukels' one-meter empirical equations inside a finite element of arbitrary length.

For Timoshenko beams:

- shear deflection scales with `L`;
- bending deflection scales with `L^3`.

Roeleveld assumes shear-dominated scaling:

```text
delta_1m / delta_L approx 1 / L
```

This is reasonable for short inflatable beam elements, but not guaranteed for long slender elements.

Practical implication:

- If a kite is scaled up and the same meshing strategy produces beam elements longer than two or three meters, the model may require unnecessary refinement or a better inflatable-beam-specific element.
- If elements are very short, the local curvature representation differs from the reference one-meter assembly, and errors may increase.

## 14. Collapse Handling

Roeleveld includes Breukels' collapse deflection relation:

```text
v_collapse = (C9 r^4 + C10) p + C11 r^2 + C12
```

Lessons:

- The model recognizes that collapse is pressure- and radius-dependent.
- The thesis focuses on tuning beam elements to the pre-collapse and collapse-loading curves.
- Leading-edge indentation and collapse are identified as difficult to resolve robustly in the full aero-structural framework.
- Collapse is failure-related and can introduce numerical instability.

The model is therefore best understood as a structural shape model, not as a detailed collapse/failure simulator.

## 15. Bridle System Modelling Lessons

Although the request is about inflatable beams, Roeleveld's beam conclusions are tightly coupled to bridle modelling.

Bridle lines are modelled as non-compressive springs:

```text
k = k_line if L - L0 >= 0
k = 0      if L - L0 < 0
```

This allows slack lines.

The bridle stiffness is not chosen directly from high-performance line material properties, because that produces a numerically stiff system. Instead, stiffness is tuned so elongation remains below about 1 percent.

Lessons for inflatable-beam modelling:

- Beam deformation and bridle load path must be solved together.
- Including beam stiffness allows the full bridle system to be represented more physically.
- Neglecting beam stiffness forces bridle simplifications.
- Slight bridle elongation tuning can affect global span prediction.

## 16. Pulley Modelling

Pulley lines are represented by linked non-compressive spring elements with:

- one shared rest length;
- a total length equal to the sum of both line segments;
- equal internal force magnitude through both segments for an ideal frictionless pulley.

This matters because pulley systems redistribute load through the bridle network, and those loads feed directly into the leading edge and struts.

## 17. Canopy Representation and Billowing

The canopy is modelled using quadrilateral sections made from non-compressive spring elements.

Important choices:

- canopy fabric bending stiffness is neglected;
- spring stiffness is set high enough to keep extension below about 1 percent;
- multiple quadrilateral sections can rotate relative to each other;
- this allows billowing to be extracted from the deformed geometry.

Inflatable-beam relevance:

- More detailed beam representation enables more detailed canopy discretization.
- Beam nodes form the boundary of canopy panels.
- The deformed beam and canopy geometry can update airfoil shape.

## 18. Cross-Section Simplification

Roeleveld makes an important simplification: real bridle attachment points lie on the three-dimensional tube/canopy geometry, but the FEM beam is a line element through the tube centreline.

To simplify meshing:

- bridle attachment points are projected onto the chord line;
- bridle rest lengths are adjusted to compensate;
- effective beam length along the chord is slightly changed;
- strut alignment errors appear partly because of this simplification.

Lessons:

- A centreline beam cannot directly represent off-axis bridle attachment geometry.
- This affects local load introduction and strut alignment.
- A more physical model would use rigid links or constraints from the tube centreline to the actual attachment point at a prescribed radius.

This is directly relevant for modelling LEI kites: a beam centreline is computationally useful, but bridle loads are applied to a finite-radius structure.

## 19. Full V3 Kite FEM Scale

The developed V3 kite model includes:

- leading edge and struts as beam elements;
- bridle lines and pulleys as non-compressive spring networks;
- canopy as spring-based quadrilateral sections;
- co-rotational nonlinear FEM for large rotations;
- Newton-Raphson equilibrium solving.

Reported model size:

- 1095 degrees of freedom;
- 97 beam elements;
- 784 spring elements.

Compared with the previous PSM:

- PSM had far fewer DOF but simplified the wing and bridle system heavily;
- FEM has higher DOF but resolves the inflatable structure and full bridle network more physically.

## 20. Mass Distribution

The thesis distributes mass over the kite model.

Important assumptions:

- the unbridled wing mass is known;
- canopy mass is estimated from area density;
- inflatable-structure mass is inferred as the remaining wing mass;
- beam mass is assigned from a linear density based on total beam length;
- this ignores variation in tube diameter and is therefore approximate;
- bridle-line mass is assigned based on line length and diameter;
- an additional 100 g is added for small hardware or miscellaneous mass.

Lesson:

- The structural stiffness model may use local tube diameters, but the mass model is cruder.
- For dynamic work, mass distribution should be revisited, especially if tube diameters vary strongly.

## 21. Validation Setup

Roeleveld validates the V3 kite FEM against static hanging tests.

Setup:

- the kite is hung upside down;
- aerodynamic loading is absent;
- gravity, centre loads, and tip loads are applied;
- pressure is varied;
- stereoscopic photogrammetry provides deformation measurements;
- characteristic lengths are compared between simulation and experiment.

Load cases:

- two pressure levels: 0.15 bar and 0.25 bar;
- centre loads: 0 N, 95 N, or 247 N;
- tip loads: 0 N, 20 N, or 49 N.

Quantitative comparison uses:

- trailing-edge length;
- span;
- tip-centre length;
- average percentage error.

## 22. Validation Findings

The model performs well for:

- gravity-only cases;
- tip-loaded cases;
- cases where the load path is broadly distributed through the bridle/canopy structure.

The model performs poorly for centre-loaded cases.

Reported trends:

- gravity and tip load cases generally show average errors below about 6 to 7 percent;
- centre-loaded cases show much larger errors, especially in span;
- the model tends to overestimate span;
- higher-pressure cases align better with the pressure range of Breukels' original measurements and are more accurate.

Interpretation:

- The beam model captures the dominant structural response under load cases similar to distributed flight loading.
- Local point loads applied directly to the inflatable beam can deform the tube cross-section, reducing stiffness in a way that a two-node centreline beam cannot represent.

## 23. Point Load Limitation

The largest modelling failure occurs when a local perpendicular load is applied at the centre of the leading edge.

Roeleveld's interpretation:

- a point load locally deforms the inflatable tube cross-section;
- this local indentation reduces the effective bending stiffness;
- a simplified two-node beam element cannot represent this cross-section deformation;
- therefore the global shape prediction becomes inaccurate.

Lesson:

> The tuned Timoshenko beam model is appropriate for distributed load paths, but not for local indentation or concentrated transverse loads on the tube wall.

This is important for interpreting hanging tests: a validation load can create local structural physics that are not representative of flight.

## 24. Pressure Effects

Pressure appears in two ways:

1. directly in the Breukels-based stiffness update;
2. indirectly in the validation comparison.

Observed validation trend:

- increasing pressure increases structural stiffness;
- gravity-loaded high-pressure cases show slightly increased span;
- validation at 0.25 bar is generally more accurate than 0.15 bar;
- this may be because Breukels' calibration range was closer to 0.2 to 0.5 bar.

Lesson:

- Pressure ranges outside the original empirical calibration deserve caution.
- Low-pressure kite conditions may increase model error, especially if the tube approaches indentation or collapse-like behaviour.

## 25. Beam Elements Enable Better Bridle Modelling

One of the key practical advantages of the FEM is not just better beam physics. It is better bridle modelling.

Because the inflatable structure has beam stiffness:

- bridle lines can attach at more realistic locations;
- chordwise bridle effects can be represented better;
- the full bridle network can be kept rather than simplified;
- slack and tensioned line states can be inspected.

This matters for design because bridle load path determines kite shape, canopy tension, billowing, and steering/depower behaviour.

## 26. Billowing Extraction

Roeleveld shows that the deformed structural model can be used to extract airfoil cross-sections and billowing.

Process:

- use deformed chord-line or canopy section geometry;
- compare against original chord line;
- obtain updated airfoil outline;
- pass this information toward aero-structural coupling.

Inflatable-beam relevance:

- tube and strut bending change the boundary conditions of the canopy;
- canopy billowing is not only membrane behaviour, but also depends on beam deformation;
- this creates a path toward quasi-steady aero-structural analysis.

## 27. Solver Lessons

The model uses Newton-Raphson with the stiffness matrix as the Jacobian.

Advantages:

- conceptually direct for static equilibrium;
- works with the co-rotational FEM framework;
- handles geometric nonlinearity.

Limitations:

- V3 kite cases can take around 8 to 11 minutes on a single CPU core in the reported paper table;
- the thesis mentions up to about 10 minutes for the V3 kite model;
- convergence and solver time are still concerns.

Recommendation from Roeleveld:

- investigate dynamic relaxation or dynamic-equilibrium methods for FEM, because PSM literature has shown good behaviour with mass/damping-based static convergence methods;
- follower forces may reduce aero-structural iteration count by keeping loads normal to the deformed canopy.

## 28. Model Scope

The developed model is quasi-steady/static.

It can address:

- static deformation;
- quasi-steady aero-structural coupling;
- large-scale shape change;
- bridle load paths;
- canopy billowing;
- broad pressure and loading effects.

It does not fully address:

- unsteady kite vibrations;
- subscale fabric dynamics;
- detailed wrinkling;
- local leading-edge indentation;
- tube cross-section ovalisation;
- collapse/failure in a robust dynamic setting.

## 29. Recommendations for Better Inflatable-Beam Models

Roeleveld identifies several improvements:

### Use more physical inflatable-beam elements

The tuned Timoshenko beam approach works for the V3 kite, but scaling to larger kites is limited by element length constraints. A better approach would be to use beam elements derived specifically for inflatable structures, such as Le Van and Wielgosz-type formulations where pressure enters the stiffness more physically.

### Remove cross-section projection

The model should stop projecting bridle attachment points onto the chord line. Better options include:

- rigid links from tube centreline to physical attachment points;
- constraints preserving finite tube radius;
- local attachment nodes tied to the beam centreline.

### Improve load application

Point loads on the tube should be avoided or modelled with local cross-section deformation if they are important.

### Improve solver strategy

Dynamic-equilibrium or relaxation methods may improve convergence and speed.

### Improve aero-structural coupling

Follower aerodynamic forces and better coupling between deformed canopy geometry and aerodynamic loading should reduce iteration cost and improve physicality.

## 30. Difference Between Thesis and Paper

The paper is a condensed version of the thesis, but there are a few useful differences in emphasis.

The paper states more directly that:

- the framework integrates the wing structure and bridle lines into one model;
- leading edge and strut tubes are Timoshenko beam elements with iteratively tuned properties;
- static validation demonstrates good agreement for most cases;
- centre-loaded cases reveal beam-element limitations;
- the method is suitable for steady and quasi-steady kite simulation.

Element-length statement:

- the thesis text reports a stricter range around 0.5 to 2 m for a 5 percent error margin;
- the paper reports a 10 percent margin between 0.5 and 3 m;
- for conservative modelling, use 0.5 to 2 m unless there is case-specific evidence that the 3 m upper range is acceptable.

## 31. Apparent Constant-Table Caution

The extracted Roeleveld thesis/paper text lists Breukels' constants and appears to show `C19` as `918` in the table extraction. Breukels' appendix lists `C19 = 0.0918`.

This should be checked against the actual PDF table formatting before using the number in code. It is likely an extraction or formatting issue around scientific notation or decimal placement.

Practical lesson:

- do not transcribe fitted constants from OCR/PDF text extraction without checking the original table or implementation;
- use the codebase constants or Breukels appendix as the authoritative source if already verified.

## 32. Practical Lessons for Chapter 8.5

### Use tuned Timoshenko beams as a pragmatic model

Roeleveld provides strong support for modelling LEI leading edge and struts as tuned Timoshenko beam elements when the objective is design-level static or quasi-steady shape prediction.

### Update stiffness every nonlinear iteration

The effective `E` and `G` should be recomputed from local element deformation, pressure, and radius. A constant beam stiffness misses the nonlinear inflatable response.

### Keep element lengths in a validated range

A conservative range is:

```text
0.5 m <= element length <= 2 m
```

The paper supports a looser upper range of about 3 m for the tested conditions, but the thesis is stricter.

### Avoid interpreting local point-load tests too broadly

Point loads can create local tube cross-section deformation that a centreline beam cannot capture. If validation uses concentrated loads, model errors may reflect missing local indentation physics rather than failure of the global beam framework.

### Represent bridle slack

Non-compressive springs are important. Slack bridle states are a real part of the structural load path.

### Watch pressure range

The validation is better at 0.25 bar than 0.15 bar, plausibly because it is closer to Breukels' calibration range. Low pressure may need additional validation.

### Cross-section geometry matters

Projection of bridle attachments onto a beam centreline is a useful simplification, but it causes alignment and load-introduction errors. For more physical results, introduce finite-radius attachment constraints.

### Distinguish global shape from local failure

The model is credible for global kite shape and beam/canopy deformation. It is not a detailed local collapse or wrinkle simulator.

### FEM is preferred over PSM for inflatable beams

PSM can reproduce bending, but it becomes costly when used to represent every inflatable beam in a full kite. FEM provides a cleaner and cheaper structural representation for beam stiffness.

## 33. Main Takeaways

1. Roeleveld translates Breukels' empirical inflatable-beam laws into a nonlinear Timoshenko FEM framework.
2. Effective `E` and `G` are not material constants; they are updated equivalent properties.
3. Pressure, radius, local deflection, and local twist drive the beam stiffness.
4. A co-rotational formulation is suitable because LEI kites experience large rotations with relatively moderate local strains.
5. FEM scales better than PSM for full-kite inflatable-beam modelling.
6. Beam stiffness enables more complete bridle-system modelling.
7. Element-length scaling is the main technical caveat in applying one-meter Breukels fits to arbitrary mesh sizes.
8. Conservative element lengths should remain around 0.5 to 2 m unless additional validation supports longer elements.
9. The V3 kite FEM contains enough fidelity to resolve inflatable structure, full bridle network, and canopy billowing.
10. Static validation is good for gravity and tip-loading cases, but poor for centre point loads on the leading edge.
11. Local point loads expose missing tube cross-section deformation and indentation physics.
12. The method is suitable for static and quasi-steady aero-structural kite analysis, not detailed unsteady wrinkling/collapse simulation.
13. The next physical improvement is to add finite-radius bridle attachment constraints or more specialised inflatable beam elements.
14. The next numerical improvement is likely a dynamic relaxation/equilibrium solver or more efficient follower-force aero-structural coupling.
