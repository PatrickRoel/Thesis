"""
FEM hanging-test validation.

Runs the TUDELFT V3 kite hanging-test load cases using kite_fem (level-2 FEM).
Results are saved to processed_data/fem_results/load_case_X.npz.

Load cases
----------
1  : gravity only,        pressure = 0.15 bar
2  : point load  9.7 kg,  pressure = 0.15 bar
3  : point load 25.2 kg,  pressure = 0.15 bar
4  : tip load    2 kg,    pressure = 0.15 bar
5  : tip load    5 kg,    pressure = 0.15 bar
6  : gravity only,        pressure = 0.25 bar
7  : point load  9.7 kg,  pressure = 0.25 bar
8  : point load 25.2 kg,  pressure = 0.25 bar
9  : tip load    2 kg,    pressure = 0.25 bar
10 : tip load    5 kg,    pressure = 0.25 bar
"""

import sys

# ASKITE provides read_struc_geometry_yaml_level_2, structural_kite_fem_level_2,
# and utils.load_yaml (not yet in the installed kite_fem package).
sys.path.insert(0, "/home/jellepoland/ownCloud/phd/code/ASKITE/src")
# Local kite_fem source provides check_element_strain (not in installed package).
sys.path.insert(0, "/home/jellepoland/ownCloud/phd/code/kite_fem/src")

from pathlib import Path
from multiprocessing import Pool, cpu_count
import csv
import time

import numpy as np

from kitesim import (
    structural_kite_fem_level_2,
    read_struc_geometry_yaml_level_2,
)
from kitesim.utils import load_yaml
from kite_fem.Functions import (
    relaxbridles,
    fix_nodes,
    set_pressure,
    adapt_stiffnesses,
    check_element_strain,
)
from kite_fem.saveload import save_fem_structure

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
RESULTS_DIR = SCRIPT_DIR / "processed_data" / "fem_results"

STRUC_GEOMETRY_PATH = DATA_DIR / "struc_geometry_hanging_test_fem.yaml"

# Fixed support nodes (FEM level-2 indices)
FIXED_NODES = [0, 129, 128, 127, 72, 81, 82, 115, 116, 106]
# Bridle origin nodes for relaxation
ORIGIN_NODES = [82, 116]

# ---------------------------------------------------------------------------
# Geometry loading (module-level so worker processes can import it)
# ---------------------------------------------------------------------------
struc_geometry = load_yaml(STRUC_GEOMETRY_PATH)

(
    struc_nodes,
    m_arr,
    struc_node_le_indices,
    struc_node_te_indices,
    power_tape_index,
    steering_tape_indices,
    pulley_node_indices,
    canopy_sections,
    strut_sections,
    simplified_bridle_points,
    kite_connectivity_arr,
    bridle_connectivity_arr,
    bridle_diameter_arr,
    l0_arr,
    k_arr,
    c_arr,
    linktype_arr,
    pulley_line_indices,
    pulley_line_to_other_node_pair_dict,
) = read_struc_geometry_yaml_level_2.main(struc_geometry)

config = {"is_with_initial_point_velocity": False}


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_kite():
    """Return a fresh, pre-relaxed FEM kite instance."""
    kite = structural_kite_fem_level_2.instantiate(
        config,
        struc_geometry,
        struc_nodes,
        kite_connectivity_arr,
        l0_arr,
        k_arr,
        c_arr,
        m_arr,
        linktype_arr,
        pulley_line_to_other_node_pair_dict,
        canopy_sections,
        strut_sections,
    )[0]

    canopy_nodes = list(
        set([node for section in canopy_sections + strut_sections for node in section])
    )
    kite = fix_nodes(kite, FIXED_NODES)
    kite = relaxbridles(kite, canopy_nodes, ORIGIN_NODES)
    kite = fix_nodes(kite, FIXED_NODES)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_fem_structure(kite, RESULTS_DIR / "initial.npz")
    return kite


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def build_force_vector(N, m_arr, tip_load, point_load):
    """
    Build the external-force vector.

    Gravity acts in +z (downward in the kite frame convention).
    Tip loads are applied at FEM nodes 2 (+y) and 58 (-y).
    Point load is applied at FEM node 29 (+z).
    """
    fe = np.zeros(N)
    # gravity
    fe[2::6] = m_arr * 9.81
    # tip loads
    fe[2 * 6 + 1] += tip_load * 9.81
    fe[58 * 6 + 1] += -tip_load * 9.81
    # centre point load
    fe[29 * 6 + 2] += point_load * 9.81
    return fe


# ---------------------------------------------------------------------------
# Load-case table
# ---------------------------------------------------------------------------


def get_load_cases():
    """Return list of (pressure, tip_load_kg, point_load_kg, case_number)."""
    pressures = [0.15, 0.25]
    tip_loads = [2, 5]  # kg
    point_loads = [9.7, 25.2]  # kg

    cases = []
    case_no = 0
    for pressure in pressures:
        case_no += 1
        cases.append((pressure, 0, 0, case_no))  # base / gravity
        for point_load in point_loads:
            case_no += 1
            cases.append((pressure, 0, point_load, case_no))
        for tip_load in tip_loads:
            case_no += 1
            cases.append((pressure, tip_load, 0, case_no))
    return cases


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


def solve_single_case(args):
    pressure, tip_load, point_load, load_case = args

    kite = create_kite()
    kite = set_pressure(kite, pressure)
    fe = build_force_vector(kite.N, m_arr, tip_load, point_load)

    max_strain = 100
    iteration = 1
    print(f"[FEM] setting up case {load_case}")

    while max_strain > 1 and iteration < 5:
        start_time = time.time()
        print(f"[FEM] case {load_case}, iteration {iteration}")
        kite.solve(
            fe=fe,
            max_iterations=15000,
            tolerance=0.01,
            step_limit=0.005,
            relax_init=0.25,
            relax_min=0.00,
            relax_update=0.9998,
            k_update=1,
            I_stiffness=15,
        )
        end_time = time.time()
        strain_data = check_element_strain(kite, False)
        all_strains = strain_data["spring_strains"] + strain_data["beam_strains"]
        max_strain = max(all_strains)
        adapt_stiffnesses(kite)
        iteration += 1

    elapsed = end_time - start_time

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_fem_structure(kite, RESULTS_DIR / f"load_case_{load_case}.npz")

    csv_path = RESULTS_DIR / "timing.csv"
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([load_case, elapsed])

    print(f"[FEM] case {load_case} done in {elapsed:.1f}s")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    load_cases_to_run = list(range(1, 11))  # adapt to run a subset

    all_cases = get_load_cases()
    cases = [all_cases[i - 1] for i in load_cases_to_run]

    n_cores = cpu_count()
    print(f"[FEM] running {len(cases)} cases on {n_cores} cores …")

    with Pool(processes=n_cores) as pool:
        pool.map(solve_single_case, cases)

    print("[FEM] all cases complete.")
