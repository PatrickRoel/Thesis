# Hanging-Test Geometry Files

This directory contains two families of structural geometry YAML files:

- `struc_geometry_full_*.yaml`: baseline/full geometry, including the normal lower
  bridle/KCU connection.
- `struc_geometry_hanging_test_*.yaml`: geometry adapted for the hanging-test
  validation scripts in `src/jelle_ch_8/8_5_2_hanging`.

The hanging-test files are not produced by a simple coordinate transform. They
keep the same kite identity but change the support condition, remove the lower
bridle/KCU part of the active model, and use hanging-test-specific coordinates
and line data.

## PSM: `full_psm` to `hanging_test_psm`

Start from `struc_geometry_full_psm.yaml` and make these changes to obtain the
active PSS/PSM hanging-test geometry used by `Hanging_test_psm.py`,
`stretching_lines.py`, and the plotting/table scripts.

### 1. General settings

Keep:

```yaml
bridle_point_node: [0, 0, 0]
pulley_mass: !!float 0.027
dyneema:
  density: 1240
  damping_per_stiffness: 0.00
```

Change:

```yaml
kcu_mass: !!float 0
dyneema:
  youngs_modulus: 400000000
fixed_point_indices: !!seq [25, 26]
```

Reason: the KCU is excluded from the hanging-test analysis. The suspension
points are the two bridle origin nodes `25` and `26`, not the full-model node
`0`.

### 2. Wing particles

Keep the level-1 PSM wing discretisation:

- 20 wing particles, ids `1` through `20`
- `wing_particles.headers: [id, x, y, z]`

Replace the full-flight coordinates with the hanging-test coordinates. Do not
derive these by flipping the sign of `z`; the current hanging-test file uses
measured/adjusted coordinates and a different coordinate convention.

Expected count:

```text
wing_particles: 20
```

### 3. Wing connections

Copy `wing_connections` unchanged from `struc_geometry_full_psm.yaml`.

Expected count:

```text
wing_connections: 46
```

The active connection topology is identical in both PSM files.

### 4. Wing elements

Keep the same 25 element names:

```text
le_1 ... le_5
strut_1 ... strut_5
te_1 ... te_5
dia_1a ... dia_5b
```

Update the numerical properties for the hanging-test model:

- leading-edge and strut elements use `k: 1000000`
- trailing-edge and diagonal elements use `k: 800000`
- trailing-edge and diagonal elements use `linktype: 'noncompressive'`
- use the hanging-test `l0` and `m` values from
  `struc_geometry_hanging_test_psm.yaml`

Expected count:

```text
wing_elements: 25
```

### 5. Bridle particles

Keep only the upper bridle particles:

```text
21, 22, 23, 24, 25, 26, 27, 28, 29, 30
```

Remove or comment out the lower bridle/KCU-side particles from the active data:

```text
31, 32, 33, 34, 35, 36, 37
```

Expected count:

```text
bridle_particles: 10
```

### 6. Bridle connections

Keep the upper front and rear bridle fan connections to the wing, but re-anchor
the lower part of the bridle to the fixed hanging-test nodes `25` and `26`.

Change the front pulley connections from the full geometry:

```yaml
- [a6, 25, 1, 33]
- [a6, 26, 19, 35]
```

to:

```yaml
- ['a6', 25, 1, 25]
- ['a6', 26, 19, 26]
```

Comment out or remove the active `amain` connections:

```yaml
# - ['amain', 25, 0]
# - ['amain', 26, 0]
```

Change the rear pulley connections from the full geometry:

```yaml
- [br6, 33, 2, 36]
- [br6, 35, 20, 37]
```

to:

```yaml
- ['br6', 25, 2, 25]
- ['br6', 26, 20, 26]
```

Change the rear collector connections from the full lower nodes `31` and `32`
to the hanging-test fixed nodes:

```yaml
- ['BRII', 27, 25]
- ['BRI', 28, 25]
- ['BRI', 29, 26]
- ['BRII', 30, 26]
```

Comment out or remove these lower bridle/KCU connections:

```yaml
# - ['BR-main-1', 31, 33]
# - ['BR-main-1', 32, 35]
# - ['M-line', 36, 33, 34]
# - ['M-line', 34, 35, 37]
# - ['Steering Tape', 36, 0]
# - ['Power Tape', 34, 0]
# - ['Steering Tape', 37, 0]
```

Expected count:

```text
bridle_connections: 28
```

### 7. Bridle elements

Use hanging-test line lengths and diameters. The important hanging-test-specific
change is `br6`: it is shortened relative to the normal/full configuration.

Normal/full note:

```text
br6 total = 12168 + 2 * 115 + 1420 = 13818 mm
```

Hanging-test note:

```text
br6 total = 9425 + 2 * 115 + 1420 = 11075 mm
```

The active hanging-test bridle element table should include:

```text
a6, A5, A3, A2, A1, AII, AI,
br1, br2, br3, br5, br6, BRI, BRII
```

`BR-main-1` is currently kept as an unused row in
`struc_geometry_hanging_test_psm.yaml`; no active `bridle_connections` row
references it. The lower lines `amain`, `M-line`, `Steering Tape`, and
`Power Tape` should not be active in the hanging-test PSM model.

Expected active table count in the current file:

```text
bridle_elements: 15
```

## FEM: `full_fem` to `hanging_test_fem`

The FEM pair follows the same intent but uses the level-2/FEM schema:

- `wing_particles`
- `strut_tubes`
- `leading_edge_tubes`
- `bridle_particles`
- `bridle_connections`
- `bridle_lines`

The main differences from `struc_geometry_full_fem.yaml` are:

- pressure changes from `0.3` to `0.25`
- the centreline wing is represented with two extra wing particles, so
  `wing_particles` changes from `56` to `58`
- downstream node ids in `strut_tubes`, `leading_edge_tubes`, and bridle
  sections are adjusted for those extra wing nodes
- `leading_edge_tubes` changes from `27` to `28` rows because the centre run is
  split through the added centreline nodes
- `bridle_connections` changes from `71` to `60`; lower/KCU-side connections
  that are not present in the hanging-test fixture are removed or disabled

Use `struc_geometry_hanging_test_fem.yaml` as the source of truth for the exact
renumbering. Do not copy a PSM node map into the FEM file; the FEM file has a
different discretisation and different node ids.

## Validation Checks

After editing either hanging-test YAML, run these checks from the repository
root.

Check section counts and missing references:

```bash
python3 - <<'PY'
from pathlib import Path
import yaml

def table_ids(table):
    return {int(row[0]) for row in table.get("data", [])}

def table_names(table):
    return {str(row[0]) for row in table.get("data", [])}

def integer_refs(row):
    for value in row[1:]:
        if isinstance(value, int):
            yield value
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, int):
                    yield item

base = Path("src/jelle_ch_8/8_5_2_hanging/data")
for name in [
    "struc_geometry_hanging_test_psm.yaml",
    "struc_geometry_hanging_test_fem.yaml",
]:
    cfg = yaml.safe_load((base / name).read_text())
    print(name)
    for section, value in cfg.items():
        if isinstance(value, dict) and "data" in value:
            print(f"  {section}: {len(value['data'])}")

    node_ids = {0}
    for section in ["wing_particles", "bridle_particles"]:
        if section in cfg:
            node_ids |= table_ids(cfg[section])

    for section in [
        "wing_connections",
        "bridle_connections",
        "strut_tubes",
        "leading_edge_tubes",
    ]:
        if section not in cfg:
            continue
        refs = {
            ref
            for row in cfg[section].get("data", [])
            for ref in integer_refs(row)
        }
        missing = sorted(refs - node_ids)
        print(f"  missing node refs in {section}: {missing}")

    if "wing_connections" in cfg:
        used = {str(row[0]) for row in cfg["wing_connections"].get("data", [])}
        defined = table_names(cfg["wing_elements"])
        print(f"  missing wing elements: {sorted(used - defined)}")

    if "bridle_connections" in cfg:
        used = {str(row[0]) for row in cfg["bridle_connections"].get("data", [])}
        element_section = "bridle_elements" if "bridle_elements" in cfg else "bridle_lines"
        defined = table_names(cfg[element_section])
        print(f"  missing bridle elements: {sorted(used - defined)}")
PY
```

Plot the initial geometry:

```bash
python3 src/jelle_ch_8/8_5_2_hanging/plot_geometry_yaml.py
```

Run a PSM gravity-only solve:

```bash
python3 src/jelle_ch_8/8_5_2_hanging/Hanging_test_psm.py --case 1
```

Run the FEM hanging-test solve:

```bash
python3 src/jelle_ch_8/8_5_2_hanging/Hanging_test_fem.py
```
