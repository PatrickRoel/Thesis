"""
PSM hanging-test validation using PSS (Particle System Simulator) directly.

Uses the simplified level-1 geometry (struc_geometry_hanging_test_psm.yaml),
which has 20 wing nodes + bridle nodes instead of the full FEM mesh.

Supported load cases
--------------------
1  : gravity only
2  : tip load  2 kg
3  : tip load  5 kg

Note: pressure has no effect on the PSM (no inflatable-beam elements);
the pressure dimension present in the FEM cases is dropped here.

Results saved to processed_data/psm_results/load_case_X.npz

Usage
-----
    python Hanging_test_psm.py            # all 3 cases in parallel
    python Hanging_test_psm.py --case 1   # single case
    python src/jelle_ch_8/8_5_2_hanging/Hanging_test_psm.py --case 1 --debug-plot 1
"""

from pathlib import Path
from multiprocessing import Pool, cpu_count
import csv
import time

import matplotlib.pyplot as plt
import numpy as np
import yaml

from PSS.particleSystem import ParticleSystem
from PSS.particleSystem.SpringDamper import SpringDamperType
from psm_utils import (
    infer_bridle_node_indices,
    infer_wing_node_indices,
    relax_bridles_psm,
    relax_wing_psm,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
RESULTS_DIR = SCRIPT_DIR / "processed_data" / "psm_results"

STRUC_GEOMETRY_PATH = DATA_DIR / "struc_geometry_hanging_test_psm.yaml"

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# PSS integration / linear solve settings
PSS_DT = 0.0005
PSS_T_STEPS = 10000
PSS_ABS_TOL = 1e-50
PSS_REL_TOL = 1e-5
PSS_MAX_ITER = 500

# Kinetic-damping convergence criterion:
# mean of the last SETTLE_WINDOW kinetic-energy values must be <= CONVERGENCE_TOL.
CONVERGENCE_TOL = 1e-5  # 5e-4 is nicer
SETTLE_WINDOW = 10
SYMMETRY_TOL = 1e-5

# Bridle pre-relaxation settings. Positive z pulls the fixed bridle nodes away
# from the wing in the current hanging-test coordinate system.
BRIDLE_RELAX_PULL_FORCE = 100.0
BRIDLE_RELAX_SETTLE_FORCE = 1.0
RELAX_MAX_STEPS_PER_STAGE = None
WING_RELAX_MAX_STEPS = None

# Supported load cases: (tip_load_kg, point_load_kg, case_number)
LOAD_CASES = [
    (0, 0, 1),  # gravity only
    (2, 0, 2),  # tip load 2 kg
    (5, 0, 3),  # tip load 5 kg
]

# Tip-load node indices in the level-1 geometry (0-based PSS indices = YAML_id - 1)
TIP_NODE_STARBOARD = 1  # YAML node 2  (TE outermost +y tip, y≈+4.41)
TIP_NODE_PORT = 19  # YAML node 20 (TE outermost -y tip, y≈-4.41)

# Gravity magnitude; applied in -z by build_force_vector.
GRAVITY_ACCELERATION = 1 * 9.81  # m/s²


# ---------------------------------------------------------------------------
# Debug visualiser
# ---------------------------------------------------------------------------

_debug_fig = None
_debug_ax = None


def _debug_plot(coords, connectivity, step_i, e_kin, phase="solve"):
    """Live-update a 3-D scatter/line plot during the kinetic-damping loop."""
    global _debug_fig, _debug_ax
    if _debug_fig is None:
        plt.ion()
        _debug_fig = plt.figure(figsize=(9, 7))
        _debug_ax = _debug_fig.add_subplot(111, projection="3d")

    ax = _debug_ax
    ax.cla()

    # draw connections
    for ci, cj, *_ in connectivity:
        p1, p2 = coords[ci], coords[cj]
        ax.plot(
            [p1[0], p2[0]],
            [p1[1], p2[1]],
            [p1[2], p2[2]],
            color="steelblue",
            lw=0.8,
            alpha=0.7,
        )

    # draw nodes
    ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2], s=15, c="red", zorder=5)

    # equal-aspect
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    mid = (lo + hi) / 2
    half = max((hi - lo).max() / 2, 0.1)
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(mid[2] - half, mid[2] + half)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title(f"{phase} step {step_i}  |  e_kin = {e_kin:.3e}")

    _debug_fig.canvas.draw()
    _debug_fig.canvas.flush_events()
    plt.pause(0.001)


def _cleaned_connectivity(connectivity):
    """Return plotting connectivity in the same index space as the PSS system."""
    return connectivity


# ---------------------------------------------------------------------------
# Symmetry enforcement  (ported from ASKITE level-2 solver)
# ---------------------------------------------------------------------------


def build_symmetry_mapping(coords, tol=SYMMETRY_TOL):
    """Build mirror-pair mapping from initial node coordinates.

    Parameters
    ----------
    coords : np.ndarray, shape (n, 3)
        Initial (undeformed) node positions.
    tol : float
        Absolute tolerance for matching mirror coordinates.

    Returns
    -------
    dict with keys:
        ``pairs``          – (m, 2) int array, column 0 = +y node, column 1 = −y node.
        ``center_indices`` – list of node indices on the y=0 plane.
    """
    pos_idx = [i for i, p in enumerate(coords) if p[1] > tol]
    neg_idx = [i for i, p in enumerate(coords) if p[1] < -tol]
    center_idx = [i for i, p in enumerate(coords) if abs(p[1]) <= tol]

    pairs = []
    for pi in pos_idx:
        mirrored = np.array([coords[pi][0], -coords[pi][1], coords[pi][2]])
        for ni in neg_idx:
            if np.allclose(coords[ni], mirrored, atol=tol):
                pairs.append((pi, ni))
                break

    pairs = np.array(pairs, dtype=int) if pairs else np.empty((0, 2), dtype=int)
    print(
        f"[PSM] symmetry mapping: {len(pairs)} mirror pairs, "
        f"{len(center_idx)} centre-plane nodes"
    )
    return {"pairs": pairs, "center_indices": center_idx}


def force_symmetry_psm(psystem, sym_map):
    """Write symmetry-corrected positions back into the PSS particle system.

    For each (src, mir) pair the mirror node is set to
    ``[x_src, -y_src, z_src]``.  Centre-plane nodes get y forced to 0.
    Velocities in the y-direction are also zeroed to prevent oscillation.
    """
    particles = psystem._ParticleSystem__particles

    for src, mir in sym_map["pairs"]:
        x_src = particles[src].x.copy()
        x_mir = np.array([x_src[0], -x_src[1], x_src[2]])
        particles[mir].update_pos(x_mir)
        # mirror the y-velocity component too
        v_src = particles[src].v.copy()
        particles[mir].update_vel(np.array([v_src[0], -v_src[1], v_src[2]]))

    for ci in sym_map["center_indices"]:
        x_c = particles[ci].x.copy()
        x_c[1] = 0.0
        particles[ci].update_pos(x_c)
        v_c = particles[ci].v.copy()
        v_c[1] = 0.0
        particles[ci].update_vel(v_c)


# ---------------------------------------------------------------------------
# YAML parser  (self-contained, no kitesim dependency)
# ---------------------------------------------------------------------------


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_psm_geometry(struc_geometry: dict):
    """
    Parse a level-1 structural geometry YAML into PSS inputs.

    Expected YAML sections
    ----------------------
    bridle_point_node  : ignored for the PSM hanging test
    kcu_mass           : float
    pulley_mass        : float
    dyneema            : {density, youngs_modulus, damping_per_stiffness}
    fixed_point_indices: [int, ...]
    wing_particles     : headers [id, x, y, z]
    wing_connections   : headers [name, ci, cj]
    wing_elements      : headers [name, l0, k, c, m, linktype]
    bridle_particles   : headers [id, x, y, z]
    bridle_connections : headers [name, ci, cj]  or  [name, ci, cj, ck]
    bridle_elements    : headers [name, l0, d, material, linktype]

    Returns
    -------
    nodes        : list of np.ndarray shape (3,), zero-based PSS indexing
    masses       : list of float
    connectivity : list – each entry [ci, cj, k, c, SpringDamperType]
    l0_arr       : list of float  (rest lengths, in PSS order)
    k_arr        : list of float
    c_arr        : list of float
    linktype_arr : list of str
    pulley_dict  : dict  str(conn_idx) → np.ndarray([cj, ck, l0_cj_ck, l0_ci_cj, ci])
    fixed_indices: list of int
    """
    nodes = []
    masses = []

    def pss_idx(yaml_node_id):
        return int(yaml_node_id) - 1

    # Wing particles
    for row in struc_geometry["wing_particles"]["data"]:
        node_id = int(row[0])
        nodes.append(np.array([float(row[1]), float(row[2]), float(row[3])]))
        masses.append(0.0)
        # Sanity: level-1 ids must map directly to zero-based PSS indices.
        assert pss_idx(node_id) == len(nodes) - 1, (
            f"Wing particle id {node_id} does not match PSS index {len(nodes)-1}. "
            "Particle IDs must be sequential starting at 1."
        )

    # Wing element property look-up
    wing_elem_dict = {
        row[0]: dict(zip(struc_geometry["wing_elements"]["headers"][1:], row[1:]))
        for row in struc_geometry["wing_elements"]["data"]
    }

    connectivity = []
    l0_arr = []
    k_arr = []
    c_arr = []
    linktype_arr = []

    for conn_name, ci, cj in struc_geometry["wing_connections"]["data"]:
        ci, cj = pss_idx(ci), pss_idx(cj)
        e = wing_elem_dict[conn_name]
        l0 = float(e["l0"])
        k = float(e["k"])
        c = float(e["c"])
        m_elem = float(e["m"])
        masses[ci] += m_elem / 2.0
        masses[cj] += m_elem / 2.0
        linktype = str(e["linktype"]).lower()
        connectivity.append([ci, cj, k, c, SpringDamperType(linktype)])
        l0_arr.append(l0)
        k_arr.append(k)
        c_arr.append(c)
        linktype_arr.append(linktype)

    # Bridle particles
    for row in struc_geometry["bridle_particles"]["data"]:
        node_id = int(row[0])
        nodes.append(np.array([float(row[1]), float(row[2]), float(row[3])]))
        masses.append(0.0)
        assert (
            pss_idx(node_id) == len(nodes) - 1
        ), f"Bridle particle id {node_id} does not match PSS index {len(nodes)-1}."

    # Bridle element property look-up
    bridle_elem_dict = {
        row[0]: dict(zip(struc_geometry["bridle_elements"]["headers"][1:], row[1:]))
        for row in struc_geometry["bridle_elements"]["data"]
    }

    material_props = struc_geometry  # YAML root contains material sections by name
    pulley_mass = float(struc_geometry.get("pulley_mass", 0.1))
    pulley_dict = {}
    conn_idx = len(connectivity)

    for conn_data in struc_geometry["bridle_connections"]["data"]:
        conn_name = conn_data[0]
        ci = pss_idx(conn_data[1])
        cj = pss_idx(conn_data[2])
        e = bridle_elem_dict[conn_name]
        l0 = float(e["l0"])
        mat_name = str(e["material"])
        mat = material_props[mat_name]
        d = float(e["d"])
        area = np.pi * (d / 2.0) ** 2
        k_line = float(mat["youngs_modulus"]) * area / l0
        c_line = float(mat["damping_per_stiffness"]) * k_line
        m_line = float(mat["density"]) * area * l0
        masses[ci] += m_line / 2.0
        masses[cj] += m_line / 2.0
        linktype = str(e["linktype"]).lower()

        if len(conn_data) == 4:
            # Pulley: ci – cj – ck
            ck = pss_idx(conn_data[3])
            masses[cj] += pulley_mass

            len_ci_cj = np.linalg.norm(nodes[ci] - nodes[cj])
            len_cj_ck = np.linalg.norm(nodes[cj] - nodes[ck])
            total_len = len_ci_cj + len_cj_ck
            l0_ci_cj = (len_ci_cj / total_len) * l0
            l0_cj_ck = (len_cj_ck / total_len) * l0

            # ci – cj segment
            connectivity.append([ci, cj, k_line, c_line, SpringDamperType("pulley")])
            l0_arr.append(l0_ci_cj)
            k_arr.append(k_line)
            c_arr.append(c_line)
            linktype_arr.append("pulley")
            pulley_dict[str(conn_idx)] = np.array(
                [cj, ck, l0_cj_ck, l0_ci_cj, ci], dtype=float
            )
            conn_idx += 1

            # cj – ck segment
            connectivity.append([cj, ck, k_line, c_line, SpringDamperType("pulley")])
            l0_arr.append(l0_cj_ck)
            k_arr.append(k_line)
            c_arr.append(c_line)
            linktype_arr.append("pulley")
            pulley_dict[str(conn_idx)] = np.array(
                [cj, ci, l0_ci_cj, l0_cj_ck, ci], dtype=float
            )
            conn_idx += 1
        else:
            # Regular spring / noncompressive
            connectivity.append([ci, cj, k_line, c_line, SpringDamperType(linktype)])
            l0_arr.append(l0)
            k_arr.append(k_line)
            c_arr.append(c_line)
            linktype_arr.append(linktype)
            conn_idx += 1

    fixed_indices = [
        pss_idx(idx) for idx in struc_geometry.get("fixed_point_indices", [])
    ]

    return (
        nodes,
        masses,
        connectivity,
        l0_arr,
        k_arr,
        c_arr,
        linktype_arr,
        pulley_dict,
        fixed_indices,
    )


def build_psystem(
    nodes,
    masses,
    connectivity,
    l0_arr,
    pulley_dict,
    fixed_indices,
    dt=PSS_DT,
    t_steps=PSS_T_STEPS,
    abs_tol=PSS_ABS_TOL,
    rel_tol=PSS_REL_TOL,
    max_iter=PSS_MAX_ITER,
):
    """Instantiate a ParticleSystem and correct rest lengths."""
    vel_ini = np.zeros((len(nodes), 3))
    initial_conditions = []
    for i, (pos, vel, m) in enumerate(zip(nodes, vel_ini, masses)):
        is_fixed = i in fixed_indices
        initial_conditions.append([pos, vel, float(m), is_fixed])

    pss_params = {
        "dt": dt,
        "t_steps": t_steps,
        "abs_tol": abs_tol,
        "rel_tol": rel_tol,
        "max_iter": max_iter,
        "pulley_other_line_pair": {k: v[:3] for k, v in pulley_dict.items()},
    }

    psystem = ParticleSystem(connectivity, initial_conditions, pss_params)

    # Correct rest lengths (PSS derives them from initial node distances;
    # here we override with the YAML values)
    for idx, current_l0 in enumerate(psystem.extract_rest_length):
        if str(idx) in pulley_dict:
            cj, ck, l0_cj_ck, l0_ci_cj, ci = pulley_dict[str(idx)]
            target_l0 = l0_ci_cj
        else:
            target_l0 = l0_arr[idx]
        delta = target_l0 - current_l0
        psystem.update_rest_length(idx, delta)

    return psystem


# ---------------------------------------------------------------------------
# Load-case table
# ---------------------------------------------------------------------------


def get_load_cases():
    """Return list of (tip_load_kg, point_load_kg, case_number).

    Pressure is omitted – it has no effect on the PSM simulation.
    """
    return LOAD_CASES


# ---------------------------------------------------------------------------
# Force vector
# ---------------------------------------------------------------------------


def build_force_vector(n_nodes, masses, tip_load_kg):
    """
    Build 3*n_nodes external-force vector.

    Gravity  : -z component at every node.
    Tip loads: applied at TIP_NODE_STARBOARD (+y) and TIP_NODE_PORT (-y).
    """
    f_ext = np.zeros(n_nodes * 3)
    masses_arr = np.array(masses)

    # gravity (-z, pulling kite downward away from fixed bridle points)
    f_ext[2::3] = -masses_arr * GRAVITY_ACCELERATION

    # tip loads
    if tip_load_kg != 0:
        f_ext[TIP_NODE_STARBOARD * 3 + 1] += tip_load_kg * GRAVITY_ACCELERATION  # +y
        f_ext[TIP_NODE_PORT * 3 + 1] -= tip_load_kg * GRAVITY_ACCELERATION  # -y

    return f_ext


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


def solve_single_case(args):
    tip_load, point_load, load_case, *_rest = args
    debug_every = _rest[0] if _rest else None  # steps between plot updates
    tol = CONVERGENCE_TOL
    settle_window = SETTLE_WINDOW

    def convergence_level(history, window=settle_window):
        if len(history) == 0:
            return float("nan")
        return float(np.mean(np.asarray(history)[-window:]))

    def print_convergence_report(label, converged, history):
        achieved = convergence_level(history)
        status = "converged" if converged else "NOT converged"
        print(
            f"[PSM] {label} {status}: criterion mean(last {settle_window} "
            f"E_kin) <= {tol:.3e}, achieved {achieved:.3e}"
        )

    struc_geometry = _load_yaml(STRUC_GEOMETRY_PATH)

    (
        nodes,
        masses,
        connectivity,
        l0_arr,
        k_arr,
        c_arr,
        linktype_arr,
        pulley_dict,
        fixed_indices,
    ) = parse_psm_geometry(struc_geometry)
    connectivity_cleaned = _cleaned_connectivity(connectivity)

    def relaxation_debug_callback(stage, coords, step_i, e_kin):
        if debug_every is not None and step_i % debug_every == 0:
            _debug_plot(
                coords,
                connectivity,
                step_i,
                e_kin,
                phase=f"relaxation {stage}",
            )

    print(f"[PSM] relaxing bridles before case {load_case} …")
    relaxation = relax_bridles_psm(
        nodes=nodes,
        masses=masses,
        connectivity=connectivity,
        l0_arr=l0_arr,
        pulley_dict=pulley_dict,
        fixed_indices=fixed_indices,
        wing_node_indices=[idx - 1 for idx in infer_wing_node_indices(struc_geometry)],
        bridle_origin_indices=fixed_indices,
        build_psystem=build_psystem,
        force_symmetry=force_symmetry_psm,
        build_symmetry_mapping=build_symmetry_mapping,
        pull_force=BRIDLE_RELAX_PULL_FORCE,
        settle_force=BRIDLE_RELAX_SETTLE_FORCE,
        tol=tol,
        settle_window=settle_window,
        max_steps_per_stage=RELAX_MAX_STEPS_PER_STAGE,
        debug_callback=relaxation_debug_callback if debug_every is not None else None,
    )
    print_convergence_report(
        "bridle relaxation pull",
        relaxation.stage_converged["pull"],
        relaxation.stage_histories["pull"],
    )
    print_convergence_report(
        "bridle relaxation settle",
        relaxation.stage_converged["settle"],
        relaxation.stage_histories["settle"],
    )

    print(f"[PSM] relaxing wing before case {load_case} …")
    wing_relaxation = relax_wing_psm(
        nodes=[coord.copy() for coord in relaxation.coords_relaxed],
        masses=masses,
        connectivity=connectivity,
        l0_arr=l0_arr,
        pulley_dict=pulley_dict,
        fixed_indices=fixed_indices,
        bridle_node_indices=[
            idx - 1 for idx in infer_bridle_node_indices(struc_geometry)
        ],
        build_psystem=build_psystem,
        force_symmetry=force_symmetry_psm,
        build_symmetry_mapping=build_symmetry_mapping,
        tol=tol,
        settle_window=settle_window,
        max_steps=WING_RELAX_MAX_STEPS,
        debug_callback=relaxation_debug_callback if debug_every is not None else None,
    )
    print_convergence_report(
        "wing relaxation",
        wing_relaxation.stage_converged["wing"],
        wing_relaxation.stage_histories["wing"],
    )

    psystem = wing_relaxation.psystem

    f_ext = build_force_vector(psystem.n, masses, tip_load)
    n_nodes = psystem.n

    # -- kinetic-damping loop --
    e_kin_history = []
    converged = False
    t_steps = psystem.params["t_steps"]
    dt = psystem.params["dt"]
    t_vector = np.linspace(dt, t_steps * dt, t_steps)

    coords_initial = psystem.x_v_current_3D[0].copy()
    sym_map = build_symmetry_mapping(wing_relaxation.coords_initial)
    print(f"[PSM] starting case {load_case} …")

    start_time = time.time()
    for i, step in enumerate(t_vector):
        psystem.kin_damp_sim(f_ext)
        force_symmetry_psm(psystem, sym_map)
        x, v = psystem.x_v_current
        e_kin = np.linalg.norm(v * v)
        e_kin_history.append(e_kin)

        if debug_every is not None and i % debug_every == 0:
            coords_now = psystem.x_v_current_3D[0].copy()
            _debug_plot(
                coords_now,
                connectivity_cleaned,
                i,
                e_kin,
                phase=f"case {load_case}",
            )

        if step > dt * settle_window and np.mean(e_kin_history[-settle_window:]) <= tol:
            converged = True
            break

        if np.isnan(x).any() or np.isnan(e_kin):
            print(f"[PSM] case {load_case} DIVERGED at t={step:.3f}s")
            break

    end_time = time.time()
    elapsed = end_time - start_time

    coords_final = psystem.x_v_current_3D[0].copy()
    f_int_final = psystem.f_int

    print(
        f"[PSM] case {load_case} {'converged' if converged else 'NOT converged'} "
        f"in {elapsed:.1f}s"
    )
    print_convergence_report(f"case {load_case}", converged, e_kin_history)

    # -- save --
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = RESULTS_DIR / f"load_case_{load_case}.npz"
    np.savez(
        save_path,
        # geometry
        coords_unrelaxed=relaxation.coords_initial,
        coords_bridle_relaxed=relaxation.coords_relaxed,
        coords_wing_relaxed=wing_relaxation.coords_relaxed,
        coords_relaxed=wing_relaxation.coords_relaxed,
        coords_initial=coords_initial,
        coords_final=coords_final,
        connectivity=np.array([[c[0], c[1]] for c in connectivity], dtype=int),
        l0_arr=np.array(l0_arr),
        k_arr=np.array(k_arr),
        c_arr=np.array(c_arr),
        linktype_arr=np.array(linktype_arr),
        masses=np.array(masses),
        fixed_nodes=np.array(fixed_indices),
        # forces
        f_ext=f_ext,
        f_int=f_int_final,
        # convergence
        converged=converged,
        e_kin_history=np.array(e_kin_history),
        relaxation_pull_converged=relaxation.stage_converged["pull"],
        relaxation_settle_converged=relaxation.stage_converged["settle"],
        relaxation_wing_converged=wing_relaxation.stage_converged["wing"],
        relaxation_pull_history=relaxation.stage_histories["pull"],
        relaxation_settle_history=relaxation.stage_histories["settle"],
        relaxation_wing_history=wing_relaxation.stage_histories["wing"],
        # metadata
        runtime=elapsed,
        load_case=load_case,
        tip_load_kg=tip_load,
        point_load_kg=0.0,
    )

    csv_path = RESULTS_DIR / "timing.csv"
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([load_case, elapsed, converged])

    return load_case, converged, elapsed


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        type=int,
        default=None,
        help="Run a single case number (1, 2, or 3). Omit to run all.",
    )
    parser.add_argument(
        "--debug-plot",
        type=int,
        default=None,
        metavar="N",
        help="Draw node positions every N steps (only with --case).",
    )
    args = parser.parse_args()

    all_cases = get_load_cases()

    if args.case is not None:
        matching = [c for c in all_cases if c[2] == args.case]
        if not matching:
            raise SystemExit(
                f"Unknown case {args.case}. Valid: {[c[2] for c in all_cases]}"
            )
        case_args = list(matching[0])
        if args.debug_plot is not None:
            case_args.append(args.debug_plot)
        solve_single_case(tuple(case_args))
        if args.debug_plot is not None:
            plt.ioff()
            plt.show()
    else:
        n_cores = min(cpu_count(), len(all_cases))
        print(f"[PSM] running {len(all_cases)} cases on {n_cores} cores …")
        with Pool(processes=n_cores) as pool:
            pool.map(solve_single_case, all_cases)
        print("[PSM] all cases complete.")
