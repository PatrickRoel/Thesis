# Lessons from Haanen on Inflatable Beams

Source: P. J. Haanen, *In-flight experimental measurements of large-scale deformations on a leading-edge inflatable kite using stereoscopic photogrammetry and UWB modules*, MSc thesis, 2026.

This note extracts the lessons relevant to inflatable beams and leading-edge inflatable (LEI) kite structures. Haanen's thesis is primarily an experimental measurement thesis, not an inflatable-beam constitutive-model thesis. Its value for inflatable-beam modelling is that it shows how the real inflatable leading edge, struts, canopy, and bridle network deform in flight and in controlled static tests.

## 1. Central Contribution for Inflatable-Beam Work

Haanen provides measured three-dimensional deformation data for a full-scale LEI kite.

The thesis matters for inflatable-beam modelling because it gives evidence for:

- how an actual pressurised leading edge and strut frame deforms in flight;
- how much the flying shape differs from the undeformed CAD geometry;
- how depower and steering change the inflatable frame shape;
- how bridle geometry changes the apparent stiffness and load path;
- how static hanging-kite tests can be used as validation cases for FEM and PSM-style structural models;
- which deformation metrics are practical to compare between experiment and model.

The main lesson is that a LEI kite cannot be treated as a rigid tube frame or as a CAD planform with small corrections. The measured wing shape is substantially changed by billowing, twist, anhedral, tip motion, and bridle-induced load paths.

## 2. Kite Structure Treated as an Inflatable-Beam System

The tested system is the TU Delft V3 LEI kite.

Relevant geometry and mass data:

- wing height: 2.8 m;
- projected span: 8.3 m;
- maximum chord: 2.7 m;
- flattened surface area: 25 m2;
- projected area: 19.75 m2;
- wing mass: 11.0 kg;
- KCU mass: 23.25 kg.

The structural layout is important:

- the leading edge is an inflated spanwise tube;
- eight struts are inflated chordwise tubes;
- internal pressure helps the leading edge and struts retain shape;
- the canopy is a membrane supported between the leading edge and struts;
- the trailing edge is not supported by an inflatable tube;
- leading-edge bridle lines carry most aerodynamic loads;
- trailing-edge lines mainly control steering and depower.

For beam modelling, this means that the leading edge and struts are the primary inflatable beam elements, but their observed deformation is not governed by tube stiffness alone. The canopy and bridle system are part of the same load path.

## 3. Aerodynamic Context Around the Inflated Leading Edge

Haanen summarises why LEI aerodynamics differ from clean airfoil aerodynamics.

The inflated leading edge is a bluff body. This creates:

- pressure-side recirculation aft of the leading edge;
- suction-side laminar separation-bubble effects;
- possible trailing-edge separation, especially during depowered flight or low membrane tension;
- strong three-dimensional flow transport between struts;
- chordwise vorticity that increases toward the tips;
- tip-vortex and induced-drag effects modified by anhedral.

The key structural lesson is that deformation and aerodynamics are coupled. Changes in tube-frame shape alter local angle of attack, pressure gradients, separation, and aerodynamic load distribution. Those loads then further deform the kite.

For inflatable-beam modelling, the tube frame should therefore not be validated only as an isolated beam. It must also be checked in the load path created by:

- membrane tension;
- bridle tension;
- aerodynamic pressure;
- steering-line asymmetry;
- depower-line settings.

## 4. Measurement Method as Model-Validation Infrastructure

The thesis develops a measurement system combining:

- two synchronized wide-lens GoPro cameras on a rigid Gamma-bar in the bridle system;
- UWB tags near the wing tips for span information;
- a Pitot tube and flight-state sensors;
- marker detection on the kite;
- camera calibration, triangulation, temporal tracking, and wireframe reconstruction.

The system reconstructs a sparse 3D geometry of the kite:

- leading-edge marker points;
- strut marker points;
- span and tip positions;
- strut-line orientations;
- trailing-edge-related marker distances.

This is directly relevant to structural models because these are also the kinds of nodes and geometric features used in PSM and FEM kite models.

Reported accuracy:

- adjusted spatial accuracy is about 1.22% of span for global deformation modes;
- in several static cases, average marker-distance errors are below 5 cm and maximum errors below 10 cm;
- angular deformation accuracy is weaker than distance accuracy.

The measurement system is accurate enough for global LEI deformation validation, but not perfect for small local effects or fine wrinkles.

## 5. Gamma-Bar Deformation as a Measurement Lesson

The camera rig itself deforms under bridle loads. This is one of the most important experimental caveats.

Haanen identifies three rotational effects:

- yaw from bar bending changes horizontal disparity and therefore depth/span reconstruction;
- roll from asymmetric bridle loading introduces in-plane shear distortion and spanwise variation in vertical disparity;
- pitch from torsion causes a more uniform vertical offset.

Translations of the cameras are assumed small compared with rotations for small angular deviations below about 2 deg, but this is still an approximation.

The correction strategy uses:

- UWB span as a scale/span constraint;
- vertical epipolar disparity as a stereo-consistency constraint;
- manual correction at selected frames;
- interpolation between correction states;
- grid-search refinement with coarse, medium, and fine angular steps.

For model-validation data, the lesson is that the measured kite shape is not independent of the measurement support structure. Any future experiment should either:

- make the support bar much stiffer;
- allow bridle clamps to slide/rotate to avoid bar loading;
- measure the support-bar deformation directly;
- or include support-rig deformation in the uncertainty model.

## 6. Wireframe Reconstruction of the Inflatable Kite

Haanen reconstructs a sparse wireframe instead of a dense membrane surface.

Important reconstruction choices:

- the wing-fixed frame is defined using centre-strut markers;
- the origin is based on the midpoint between centre-left and centre-right strut centroids;
- the x-axis follows the average centre-strut direction;
- the y-axis is spanwise;
- the z-axis is normal to the wing frame;
- outliers are rejected if they have no nearby neighbours;
- the leading edge is ordered as a shortest-path problem approximated by nearest-neighbour plus 2-opt;
- struts are fitted as 3D straight lines using total least squares/SVD.

The struts are treated as straight line features. This is justified by internal carbon-fibre tubes in the measured struts, not by the inflatable-tube theory alone. Therefore, conclusions about strut bending should be interpreted with care.

For structural modelling, the wireframe gives useful global geometry:

- span;
- anhedral;
- twist distribution;
- tip positions;
- leading-edge curvature;
- trailing-edge contraction/billowing proxy;
- centre-strut-to-tip distances.

It does not fully resolve:

- local fabric wrinkles;
- tube cross-section ovalisation;
- local leading-edge indentation;
- detailed canopy curvature between markers.

## 7. Difference Between CAD Shape and Flying Shape

A central experimental result is that the powered in-flight shape differs strongly from the CAD reference.

Observed changes relative to CAD:

- the powered wing has clear span reduction;
- outer struts rotate relative to the centre;
- billowing pulls trailing edges of struts closer together;
- leading-edge spacing remains more stable than trailing-edge spacing because of the inflated tube;
- trailing-edge contraction causes rearward leading-edge displacement near the tips;
- tips bend downstream under drag;
- pitch distribution and local angle of attack change along the span.

Key quantitative result:

- CAD span: 8.20 m;
- powered in-flight span: 7.32 m;
- span reduction: 10.73 +/- 0.30%;
- projected area reduction: from 19.75 m2 to 17.35 m2, or about 12.15%.

This is a large change for aerodynamic and structural modelling. A model that uses the undeformed CAD shape as the aerodynamic input can substantially misrepresent the real flying geometry.

## 8. Billowing as a Dominant Canopy-Frame Deformation

Billowing is one of the main shape changes measured by Haanen.

It is quantified through distances between consecutive strut trailing-edge markers. These distances become shorter than the CAD distances, showing canopy contraction and trailing-edge arc formation.

Mean strut-to-strut trailing-edge distance changes relative to CAD:

- powered straight flight: -5.23%;
- powered turn: -5.00%;
- depowered straight flight: -3.86%.

Corresponding tether-force levels, expressed as mass equivalent:

- powered straight: about 325 kg;
- powered turn: about 284 kg in one comparison;
- depowered straight: about 47 kg.

Main lessons:

- billowing is larger under higher aerodynamic loading;
- billowing does not scale linearly with tether force;
- billowing depends on membrane tension, canopy design, unloaded geometry, and speed;
- the inflated leading edge resists spanwise contraction more than the trailing edge;
- trailing-edge contraction creates twist and modifies local aerodynamic angle of attack.

For inflatable-beam modelling, this means the tube frame and canopy cannot be separated too cleanly. Tube positions are affected by membrane billow, and membrane billow is constrained by tube stiffness and bridle geometry.

## 9. Twist Distribution and Local Angle of Attack

Haanen defines twist relative to the central wing region, not as an absolute angle of attack.

Positive twist means the trailing edge rotates inward toward the KCU. This increases local geometric pitch and therefore local angle of attack relative to the central wing.

Observed behaviour:

- the CAD geometry has near-zero twist, with slight negative twist near the tips;
- powered and depowered in-flight shapes show positive twist increasing toward the tips;
- positive twist confirms trailing-edge inward motion caused by billowing contraction;
- turning produces asymmetric twist;
- the pulled side gets higher positive twist;
- the released side gets reduced or negative twist.

This supports the steering mechanism described in earlier kite literature: steering changes local angle of attack, causing drag and lift asymmetry.

For structural models, twist is an important validation variable because it couples:

- inflatable leading-edge torsion;
- strut orientation;
- trailing-edge membrane contraction;
- bridle-line control input;
- aerodynamic moment generation.

## 10. Powered Versus Depowered Shape

Haanen compares a powered and depowered state.

Representative values:

| State | Depower input | Span | Apparent wind | Flight AoA proxy | Sideslip | Tether force/g |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Powered | 0.4151 | 7.32 m | 16.75 m/s | 10.9 deg | -9 deg | 325.08 kg |
| Depowered | 0.5012 | 7.12 m | 10.56 m/s | 19.4 deg | -8 deg | 44.32 kg |

Main measured changes from powered to depowered:

- anhedral increases by about 1.5 deg;
- wing pitch changes by -8.69 deg;
- span changes by -2.73%;
- trailing-edge strut-to-strut distance increases by about 1.45%;
- tether force drops strongly.

Interpretation:

- depowering produces a modest increase in planform curvature;
- depowering reduces billowing because aerodynamic load is lower;
- depowering reduces pitch and effective angle of attack;
- the large tether-force drop is dominated by pitch/angle-of-attack reduction, not by a large structural shape change;
- the measured span reduction is smaller than some simplified earlier model estimates.

This is important for reduced-order beam models. Depower cannot be represented only as a span or curvature correction. It is mainly a change in global wing orientation and bridle/canopy load distribution, with moderate structural shape change.

## 11. Anhedral and Span Reduction

Haanen links anhedral, billowing, and span reduction.

The depowered state has:

- anhedral angle about 38.17 deg;
- powered anhedral angle about 36.62 deg;
- increase about 1.55 deg;
- uncertainty about +/-0.67 deg.

The span in the depowered configuration is about 2.73% smaller than in the powered case. This is slightly lower than earlier estimates of roughly 3-5%.

The important modelling lesson is that span reduction is not caused by one mechanism. It results from the combination of:

- twist;
- billowing;
- anhedral;
- bridle tension;
- aerodynamic load;
- global pitch change.

In Haanen's powered/depowered comparison, increased anhedral appears to dominate the small span reduction, while reduced billowing partly counteracts it.

## 12. Steering-Induced Deformation

Steering creates asymmetric canopy and inflatable-frame deformation.

Haanen analyses a right-turn case and compares it with straight flight.

Representative values:

| State | Steering input | Span | Apparent wind | Sideslip | Tether force/g |
| --- | ---: | ---: | ---: | ---: | ---: |
| Straight flight | 0.0019 | 7.30 m | 10.52 m/s | -7 deg | 102.81 kg |
| Right turn | -0.1869 | 7.25 m | 15.18 m/s | -3 deg | 400.08 kg |

Measured changes from straight powered flight to right turn:

- bottom-view shear: about 4.92 deg, uncertainty about +/-0.93 deg;
- front-view shear: about 4.39 deg, uncertainty about +/-0.98 deg;
- span change: about -0.68%, uncertainty about +/-0.60%;
- strut trailing-edge distance change: about -1.60%.

Observed shape changes:

- pulled tip moves differently from released tip;
- pulled side gets increased positive twist;
- released side gets reduced or negative twist;
- local angle of attack increases on the pulled side and decreases on the released side;
- the released side can move downstream because line tension is lower;
- global roll and yaw are coupled with local shape deformation.

For inflatable-beam modelling, steering is a strong test case because it requires asymmetric structural response:

- torsion of the leading edge;
- differential strut rotation;
- asymmetric membrane billow;
- bridle-line load redistribution;
- global rigid-body reorientation.

## 13. Reference Frame Matters

One of Haanen's clearest methodological lessons is that deformation interpretation depends on the chosen reference frame.

Wing-fixed frame:

- removes global roll, pitch, and yaw;
- isolates shape deformation;
- is useful for comparing strut orientation, twist, and local geometry;
- can hide global motion that matters aerodynamically.

Camera/global frame:

- preserves the wing's global roll, yaw, and pitch;
- better shows projected-area changes and aerodynamic orientation;
- mixes rigid-body motion with structural deformation.

For model validation, both frames are useful:

- use the wing-fixed frame to validate structural deformation modes;
- use the camera/global frame to validate the aerodynamic consequences of those deformations.

This matters for PSM/FEM comparison. A model can look correct in a body-fixed structural metric but still predict the wrong aerodynamic orientation, or vice versa.

## 14. Static Hanging-Kite Tests as Beam-Model Validation Cases

Haanen also performs static hanging-kite tests to validate a structural FEM developed by Roeleveld.

Purpose:

- remove aerodynamic loading;
- create controlled, repeatable structural load cases;
- compare reconstructed kite shape against FEM predictions;
- validate the structural part of aero-structural models.

Experimental setup:

- kite suspended upside down from a ceiling;
- gravity is the dominant external load;
- load is transmitted through the bridle system to a single suspension point;
- bridle lines were shortened because of indoor height constraints;
- additional symmetric point loads and tip loads were applied;
- two pressure levels were tested.

This setup is not a perfect representation of flight, because the bridle geometry is modified. However, it is valuable because it isolates structural deformation from aerodynamic uncertainty.

## 15. Load Cases in the Static Tests

Variables:

- inflation pressure;
- symmetric leading-edge point load;
- symmetric outward tip load.

Pressure levels:

- P1: 150 mbar;
- P2: 250 mbar.

Point loads:

- no point load;
- 9.7 kg mass equivalent;
- 25.2 kg mass equivalent.

Tip loads:

- no tip load;
- 2 kg mass equivalent per side;
- 5 kg mass equivalent per side.

Important observations:

- the unloaded modified bridle already pulls the wing tips inward;
- small leading-edge point load causes limited deformation;
- larger leading-edge point load rotates centre struts upward significantly;
- symmetric tip loads stretch the tips outward and make the geometry resemble the CAD reference more closely;
- higher pressure reduces deformation, as expected;
- pressure has a smaller effect than load configuration and bridle geometry.

The strongest conclusion for inflatable beams is that full-kite stiffness is dominated by the bridle-network load path as much as, or more than, by the internal pressure of the leading-edge tube.

## 16. Static-Test Accuracy

The static tests also validate the measurement method.

Typical corrected reconstruction errors in the static cases:

- average point-distance error ranges roughly from 1.3 cm to 3.5 cm;
- maximum point-distance error ranges roughly from 2.4 cm to 7.1 cm;
- errors remain well below 10 cm.

The required Gamma-bar correction angles increase with load, especially in yaw, showing that the support bar deforms under load. However, after correction, reconstruction accuracy remains usable.

For model validation, the static tests provide reasonably accurate geometric reference cases.

## 17. FEM Model Context in Haanen

The structural model discussed in Haanen is Roeleveld's finite-element model of the TU Delft V3 kite.

Model composition:

- leading edge and struts are beam elements;
- beam bending and torsional stiffness approximate the effect of internal pressure;
- stiffness is derived from Breukels-style experimental characterisations of inflatable structures;
- canopy is represented by quadrilateral sections connected by non-compressive springs;
- bridle system is represented by non-compressive springs, including pulleys;
- geometric nonlinearity is required because of large displacement and changing load paths.

The model predicts static equilibrium shapes under applied loads.

Haanen's contribution is not the FEM formulation itself. The contribution is an experimental dataset and a comparison metric that can test whether the FEM predicts the right structural deformation modes.

## 18. Validation Metric for Model Comparison

A direct point-to-point comparison is difficult because experimental marker locations and FEM nodes do not coincide.

Haanen therefore defines a compact deformation vector using physically meaningful distances:

- nine strut-to-strut trailing-edge distances;
- total span;
- centre-strut to left-tip distance;
- centre-strut to right-tip distance.

These distances represent:

- local billowing and canopy contraction;
- global span contraction or expansion;
- x-direction deformation through centre-to-tip distances;
- combined twist, pitch, and longitudinal stretching effects.

The model-experiment error is evaluated as mean absolute deviation over these distances. A shape-correlation coefficient is then derived from the percentage error.

This is a useful practical lesson: for kite structural validation, compare robust geometric features rather than trying to force a one-to-one node correspondence.

## 19. FEM Validation Results

Haanen reports shape-correlation coefficients between experiment and FEM for ten static load cases.

Reported range:

- lowest shape correlation: about 0.80;
- highest shape correlation: about 0.95;
- average shape correlation: about 0.89;
- average absolute geometric mismatch: about 0.22 m.

Performance pattern:

- static and tip-load cases are captured best;
- point-load cases have the largest errors;
- distributed/global deformation modes are predicted better than localised nonlinear deformation modes.

Interpretation:

- the FEM captures dominant stiffness characteristics and load paths reasonably well;
- the model is a good first-order representation of the kite's structural response;
- local deformation accuracy still needs improvement;
- point loads are difficult because they excite local nonlinear deformation that the reduced model does not fully resolve.

For inflatable-beam work, this suggests that Breukels/Roeleveld-style beam modelling is useful at kite scale, but local load introduction and local tube/canopy deformation remain weak spots.

## 20. Pressure Versus Bridle Load Path

One of the strongest static-test lessons is the relative importance of pressure and bridle geometry.

Higher internal pressure does reduce deformation. This confirms that pressurised tube stiffness matters.

However, Haanen finds that the pressure effect is smaller than expected compared with:

- load case;
- bridle geometry;
- shortened suspension bridle;
- point-load location;
- tip-load direction.

The overall stiffness of the hanging kite is therefore governed predominantly by the bridle network rather than by the leading-edge pressure alone.

For modelling, this means:

- pressure-dependent beam stiffness is necessary but not sufficient;
- bridle topology and bridle stiffness must be modelled carefully;
- bridle modifications can change twist and tip position even without aerodynamic load;
- comparing beam models without the correct bridle layout can be misleading.

## 21. What Haanen Adds to Breukels and Roeleveld

Breukels provides empirical inflatable-beam stiffness laws and the design philosophy.

Roeleveld translates these laws into a fast nonlinear FEM for bridled LEI kites.

Haanen adds experimental evidence for the full-kite deformation state:

- real powered flight shape differs strongly from CAD;
- billowing contracts the trailing edge and changes tip geometry;
- depower primarily changes pitch and load level, with moderate structural shape changes;
- steering creates asymmetric twist, shear, and tip displacement;
- bridle load paths dominate the static structural response;
- FEM/PSM models should be validated on geometric deformation metrics, not only loads or global span.

Together, the three works form a modelling chain:

1. Breukels: empirical physics of inflatable tube bending and torsion.
2. Roeleveld: computational structural model using inflatable beams in a bridled kite.
3. Haanen: measured full-kite shapes for validating whether the model predicts realistic deformation.

## 22. Implications for Particle-System Models

For PSM-style models, Haanen's data suggest that validation should include:

- span reduction relative to CAD;
- anhedral angle;
- leading-edge curvature;
- twist distribution over struts;
- trailing-edge strut-to-strut contraction;
- tip upstream/downstream displacement during steering;
- powered versus depowered pitch change;
- static hanging-kite shape under modified bridle layouts.

PSM models that represent only spring networks can reproduce some global deformation modes, but they must be checked against actual measured wireframes. Matching total span alone is not enough.

Important PSM warning:

- a model may fit static tip-load cases but still miss point-load response;
- a model may fit a wing-fixed shape metric but miss global pitch/yaw/roll;
- a model may reproduce a CAD-like unloaded geometry but fail under flight billowing;
- bridle stiffness and connection points can dominate the response.

## 23. Implications for FEM Beam Models

For FEM beam models, Haanen's data support the use of beam elements for the leading edge and struts, but with caveats.

Supported:

- leading edge and struts can be compared through sparse wireframe geometry;
- pressure-dependent bending/torsion stiffness is relevant;
- co-rotational or otherwise geometrically nonlinear FEM is appropriate;
- static load cases can validate structural modes before adding aerodynamics;
- global deformation trends can be captured with reduced models.

Caveats:

- localised point-load deformation is harder to capture;
- canopy billowing must be included, not treated as a minor surface correction;
- bridle geometry can dominate global shape;
- using CAD as the aerodynamic input misses important in-flight deformation;
- local wrinkles, cross-section ovalisation, and tube indentation are not resolved by Haanen's measurement data.

## 24. Aerodynamic-Modelling Consequences

The reconstructed in-flight shape should be used in aerodynamic analysis.

Reasons:

- powered span is more than 10% smaller than CAD in the measured case;
- projected area is about 12% smaller than CAD;
- twist and anhedral alter local effective angle of attack;
- billowing changes camber and separation behaviour;
- steering creates asymmetric local angle-of-attack distribution;
- depower changes pitch and load more than it changes span.

For VSM, CFD, or reduced aerodynamic models, the geometry should ideally be:

- the measured deformed shape;
- or a calibrated deformation model output;
- not simply the undeformed CAD model.

## 25. Recommended Validation Targets from Haanen

Useful scalar or low-dimensional validation metrics:

- span;
- anhedral angle;
- pitch angle;
- strut twist distribution;
- trailing-edge strut-to-strut distances;
- centre-strut-to-tip distances;
- projected area;
- bottom-view shear angle during turning;
- front-view shear angle during turning;
- tether force and apparent wind as contextual load indicators.

Useful test cases:

- powered straight flight;
- depowered straight flight;
- powered turning flight;
- static hanging unloaded case;
- static leading-edge point-load cases;
- static symmetric tip-load cases;
- pressure variation at otherwise similar loading.

For beam-specific studies, the static tests are especially useful because they remove aerodynamic-load ambiguity.

## 26. Experimental Limitations Relevant to Modelling

Important limitations:

- the measurement system reconstructs sparse markers, not the full membrane surface;
- local fabric wrinkle states are not captured;
- angular accuracy is weaker than position accuracy;
- automated time-resolved reconstruction can be noisy;
- bar deformation must be corrected;
- outdoor lighting causes marker detection errors;
- UWB span is useful but not a full 3D wing measurement;
- the static hanging-kite bridle differs from the flight bridle because of indoor height constraints;
- struts are fitted as straight lines, so local strut bending is not resolved well.

These limitations mean Haanen's data are best for validating global and semi-global deformation modes, not detailed inflatable-shell behaviour.

## 27. Recommendations from Haanen Relevant to Future Beam Tests

Haanen recommends improvements that are directly relevant to future structural validation:

- use a stiffer support bar or a support design that does not take large bridle-induced bending loads;
- automate correction-factor identification using UWB span and stereo disparity;
- improve marker design, possibly using high-contrast or infrared markers;
- secure markers with permanent adhesive;
- add more robust marker classification and geometric model fitting;
- reduce KCU mass to make flight dynamics more representative;
- improve synchronization between cameras and other sensors;
- measure aerodynamic angles more directly;
- add lightweight inertial or angular sensors on selected struts or wingtips;
- extend sensing to the canopy for a more complete billowing measurement;
- use CAD or model-based shape constraints to reject physically implausible outliers.

For inflatable-beam experiments, the most important recommendations are:

- measure the support structure as well as the beam/kite;
- include bridle geometry exactly;
- include pressure variation;
- use validation cases that separate global distributed deformation from local point-load deformation.

## 28. Practical Takeaways for Chapter 8 Work

For dissertation work on inflatable beam element length, PSM/FEM comparison, or geometric convergence, Haanen supports the following practical choices:

- use full-kite geometry validation, not only isolated cantilever beams;
- include bridle and canopy effects when interpreting leading-edge beam stiffness;
- treat pressure as one parameter in a larger load-path system;
- compare deformation using robust distances and angles;
- avoid relying only on CAD geometry for aerodynamic or structural conclusions;
- validate both symmetric and asymmetric deformation modes;
- use static tests for structural-model debugging before comparing flight data;
- expect point-load/local deformation cases to show larger errors than distributed or tip-load cases.

## 29. Bottom-Line Lessons

The most important lessons from Haanen for inflatable beams are:

- A real LEI kite in powered flight is much more deformed than its CAD geometry.
- The inflated leading edge helps preserve spanwise spacing, but the trailing edge and canopy contract strongly through billowing.
- Depower mainly changes wing pitch and aerodynamic load; structural shape changes are present but moderate.
- Steering is an asymmetric deformation problem involving twist, shear, tip displacement, and global roll/yaw.
- Bridle geometry and load path can dominate full-kite stiffness more than internal pressure alone.
- Static hanging-kite tests provide useful structural validation cases, especially for checking FEM/PSM load paths.
- Reduced FEM beam models can capture first-order deformation trends but struggle more with localised point-load deformation.
- Sparse photogrammetry plus UWB is accurate enough for global structural validation, but not for detailed wrinkle or tube cross-section modelling.

Haanen's thesis therefore provides the experimental bridge between inflatable-beam theory and full-kite aero-structural simulation.
