"""
Stretch bridle lines while holding the wing/canopy nodes fixed.

This is a small example script for the chapter-8 hanging-test models. It uses
self-contained PSM bridle-relaxation code and the existing FEM helper:

* FEM: ``kite_fem.Functions.relaxbridles``

The script saves a 2x2 plot with initial and stretched states for both models.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import yaml


SCRIPT_DIR = Path(__file__).resolve().parent
ASKITE_SRC = Path("/home/jellepoland/ownCloud/phd/code/ASKITE/src")
KITE_FEM_SRC = Path("/home/jellepoland/ownCloud/phd/code/kite_fem/src")
PSS_SRC = Path("/home/jellepoland/ownCloud/phd/code/Particle_System_Simulator/src")

for path in (ASKITE_SRC, KITE_FEM_SRC, PSS_SRC):
    if path.exists() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kitesim import read_struc_geometry_yaml_level_2
from kite_fem.FEMStructure import FEM_structure
from kite_fem.Functions import fix_nodes, relaxbridles
from PSS.particleSystem import ParticleSystem
from PSS.particleSystem.SpringDamper import SpringDamperType


DATA_DIR = SCRIPT_DIR / "data"
RESULTS_DIR = SCRIPT_DIR / "results"

PSM_GEOMETRY_PATH = DATA_DIR / "struc_geometry_hanging_test_psm.yaml"
FEM_GEOMETRY_PATH = DATA_DIR / "struc_geometry_hanging_test_fem.yaml"
OUTPUT_PNG = RESULTS_DIR / "stretching_lines.png"
OUTPUT_PDF = RESULTS_DIR / "stretching_lines.pdf"
OUTPUT_SVG = RESULTS_DIR / "stretching_lines.svg"

# Mirrors Hanging_test_fem.py.
FEM_FIXED_NODES = [0, 129, 128, 127, 72, 81, 82, 115, 116, 106]
FEM_ORIGIN_NODES = [82, 116]

# PSM integration / linear-solve settings.
PSS_DT = 0.0005
PSS_T_STEPS = 10000
PSS_ABS_TOL = 1e-50
PSS_REL_TOL = 1e-5
PSS_MAX_ITER = 500

# PSM kinetic-damping convergence settings.
CONVERGENCE_TOL = 1e-6
SETTLE_WINDOW = 10
SYMMETRY_TOL = 1e-5

# Bridle pre-relaxation settings. Positive z pulls the fixed bridle nodes away
# from the wing in the current hanging-test coordinate system.
BRIDLE_RELAX_PULL_FORCE = 100.0
BRIDLE_RELAX_SETTLE_FORCE = 1.0
RELAX_MAX_STEPS_PER_STAGE = None

BuildPSystem = Callable[
    [list[np.ndarray], list[float], list[list[Any]], list[float], dict, list[int]], Any
]


@dataclass
class PSMRelaxationResult:
    psystem: Any
    coords_initial: np.ndarray
    coords_relaxed: np.ndarray
    fixed_indices: list[int]
    stage_histories: dict[str, np.ndarray]
    stage_converged: dict[str, bool]


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def node_ids_from_table(table: dict) -> list[int]:
    return [int(row[0]) for row in table["data"]]


def infer_wing_node_indices(struc_geometry: dict) -> list[int]:
    return node_ids_from_table(struc_geometry["wing_particles"])


def parse_psm_geometry(struc_geometry: dict):
    """Parse a level-1 structural geometry YAML into PSS inputs."""
    nodes = []
    masses = []

    def pss_idx(yaml_node_id):
        return int(yaml_node_id) - 1

    for row in struc_geometry["wing_particles"]["data"]:
        node_id = int(row[0])
        nodes.append(np.array([float(row[1]), float(row[2]), float(row[3])]))
        masses.append(0.0)
        assert pss_idx(node_id) == len(nodes) - 1, (
            f"Wing particle id {node_id} does not match PSS index {len(nodes) - 1}. "
            "Particle IDs must be sequential starting at 1."
        )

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

    for row in struc_geometry["bridle_particles"]["data"]:
        node_id = int(row[0])
        nodes.append(np.array([float(row[1]), float(row[2]), float(row[3])]))
        masses.append(0.0)
        assert pss_idx(node_id) == len(nodes) - 1, (
            f"Bridle particle id {node_id} does not match PSS index "
            f"{len(nodes) - 1}."
        )

    bridle_elem_dict = {
        row[0]: dict(zip(struc_geometry["bridle_elements"]["headers"][1:], row[1:]))
        for row in struc_geometry["bridle_elements"]["data"]
    }

    material_props = struc_geometry
    pulley_mass = float(struc_geometry.get("pulley_mass", 0.1))
    pulley_dict = {}
    conn_idx = len(connectivity)

    for conn_data in struc_geometry["bridle_connections"]["data"]:
        conn_name = conn_data[0]
        ci = pss_idx(conn_data[1])
        cj = pss_idx(conn_data[2])
        e = bridle_elem_dict[conn_name]
        l0 = float(e["l0"])
        mat = material_props[str(e["material"])]
        d = float(e["d"])
        area = np.pi * (d / 2.0) ** 2
        k_line = float(mat["youngs_modulus"]) * area / l0
        c_line = float(mat["damping_per_stiffness"]) * k_line
        m_line = float(mat["density"]) * area * l0
        masses[ci] += m_line / 2.0
        masses[cj] += m_line / 2.0
        linktype = str(e["linktype"]).lower()

        if len(conn_data) == 4:
            ck = pss_idx(conn_data[3])
            masses[cj] += pulley_mass

            len_ci_cj = np.linalg.norm(nodes[ci] - nodes[cj])
            len_cj_ck = np.linalg.norm(nodes[cj] - nodes[ck])
            total_len = len_ci_cj + len_cj_ck
            l0_ci_cj = (len_ci_cj / total_len) * l0
            l0_cj_ck = (len_cj_ck / total_len) * l0

            connectivity.append([ci, cj, k_line, c_line, SpringDamperType("pulley")])
            l0_arr.append(l0_ci_cj)
            k_arr.append(k_line)
            c_arr.append(c_line)
            linktype_arr.append("pulley")
            pulley_dict[str(conn_idx)] = np.array(
                [cj, ck, l0_cj_ck, l0_ci_cj, ci], dtype=float
            )
            conn_idx += 1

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
    """Instantiate a ParticleSystem and override rest lengths with YAML values."""
    vel_ini = np.zeros((len(nodes), 3))
    initial_conditions = []
    for i, (pos, vel, m) in enumerate(zip(nodes, vel_ini, masses)):
        initial_conditions.append([pos, vel, float(m), i in fixed_indices])

    pss_params = {
        "dt": dt,
        "t_steps": t_steps,
        "abs_tol": abs_tol,
        "rel_tol": rel_tol,
        "max_iter": max_iter,
        "pulley_other_line_pair": {k: v[:3] for k, v in pulley_dict.items()},
    }

    psystem = ParticleSystem(connectivity, initial_conditions, pss_params)

    for idx, current_l0 in enumerate(psystem.extract_rest_length):
        if str(idx) in pulley_dict:
            _cj, _ck, _l0_cj_ck, l0_ci_cj, _ci = pulley_dict[str(idx)]
            target_l0 = l0_ci_cj
        else:
            target_l0 = l0_arr[idx]
        psystem.update_rest_length(idx, target_l0 - current_l0)

    return psystem


def build_symmetry_mapping(coords, tol=SYMMETRY_TOL):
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


def force_symmetry_psm(psystem, sym_map) -> None:
    particles = psystem._ParticleSystem__particles

    for src, mir in sym_map["pairs"]:
        x_src = particles[src].x.copy()
        particles[mir].update_pos(np.array([x_src[0], -x_src[1], x_src[2]]))

        v_src = particles[src].v.copy()
        particles[mir].update_vel(np.array([v_src[0], -v_src[1], v_src[2]]))

    for ci in sym_map["center_indices"]:
        x_c = particles[ci].x.copy()
        x_c[1] = 0.0
        particles[ci].update_pos(x_c)

        v_c = particles[ci].v.copy()
        v_c[1] = 0.0
        particles[ci].update_vel(v_c)


def _as_index_list(indices: Iterable[int]) -> list[int]:
    return [int(idx) for idx in indices]


def set_particle_fixed_states(
    psystem: Any,
    fixed_indices: Iterable[int],
    *,
    line_constraint_indices: Iterable[int] = (),
    line_constraint: Iterable[float] = (0.0, 0.0, 1.0),
) -> None:
    fixed = set(_as_index_list(fixed_indices))
    line_fixed = set(_as_index_list(line_constraint_indices))
    line_constraint = [float(value) for value in line_constraint]

    for idx, particle in enumerate(psystem.particles):
        if idx in line_fixed:
            particle.set_fixed(True, line_constraint, "line")
        elif idx in fixed:
            particle.set_fixed(True)
        else:
            particle.set_fixed(False)


def kinetic_damping_solve(
    psystem: Any,
    f_ext: np.ndarray | None = None,
    *,
    tol: float = 1e-6,
    settle_window: int = 10,
    max_steps: int | None = None,
    symmetry_map: dict | None = None,
    force_symmetry: Callable[[Any, dict], None] | None = None,
    debug_callback: Callable[[np.ndarray, int, float], None] | None = None,
) -> tuple[bool, np.ndarray]:
    if f_ext is None:
        f_ext = np.zeros(psystem.n * 3)
    else:
        f_ext = np.asarray(f_ext, dtype=float)

    t_steps = int(psystem.params["t_steps"] if max_steps is None else max_steps)
    e_kin_history: list[float] = []
    converged = False

    for step_i in range(t_steps):
        psystem.kin_damp_sim(f_ext)

        if symmetry_map is not None and force_symmetry is not None:
            force_symmetry(psystem, symmetry_map)

        x, v = psystem.x_v_current
        e_kin = float(np.linalg.norm(v * v))
        e_kin_history.append(e_kin)

        if debug_callback is not None:
            coords_now = psystem.x_v_current_3D[0].copy()
            debug_callback(coords_now, step_i, e_kin)

        if step_i >= settle_window and np.mean(e_kin_history[-settle_window:]) <= tol:
            converged = True
            break

        if np.isnan(x).any() or np.isnan(e_kin):
            break

    return converged, np.asarray(e_kin_history)


def make_nodal_force_vector(
    n_nodes: int,
    node_indices: Iterable[int],
    force: Iterable[float],
) -> np.ndarray:
    f_ext = np.zeros(int(n_nodes) * 3)
    force = np.asarray(force, dtype=float)
    for node_idx in node_indices:
        start = int(node_idx) * 3
        f_ext[start : start + 3] += force
    return f_ext


def _uses_cleaned_yaml_indexing(nodes: list[np.ndarray], psystem: Any) -> bool:
    return psystem.n == len(nodes) - 1


def _to_psystem_indices(
    indices: Iterable[int], nodes: list[np.ndarray], psystem: Any
) -> list[int]:
    indices = _as_index_list(indices)
    if _uses_cleaned_yaml_indexing(nodes, psystem):
        return [idx - 1 for idx in indices]
    return indices


def _restore_yaml_coordinates(
    coords_initial: np.ndarray,
    coords_psystem: np.ndarray,
) -> np.ndarray:
    if len(coords_psystem) == len(coords_initial) - 1:
        coords_full = coords_initial.copy()
        coords_full[1:] = coords_psystem
        return coords_full
    return coords_psystem.copy()


def relax_bridles_psm(
    *,
    nodes: list[np.ndarray],
    masses: list[float],
    connectivity: list[list[Any]],
    l0_arr: list[float],
    pulley_dict: dict,
    fixed_indices: Iterable[int],
    wing_node_indices: Iterable[int],
    bridle_origin_indices: Iterable[int],
    build_psystem: BuildPSystem,
    force_symmetry: Callable[[Any, dict], None] | None = None,
    build_symmetry_mapping: Callable[[np.ndarray], dict] | None = None,
    pull_force: float = 100.0,
    settle_force: float = 1.0,
    tol: float = 1e-6,
    settle_window: int = 10,
    max_steps_per_stage: int | None = None,
    keep_origin_position: bool = False,
    debug_callback: Callable[[str, np.ndarray, int, float], None] | None = None,
) -> PSMRelaxationResult:
    fixed_indices = _as_index_list(fixed_indices)
    wing_node_indices = _as_index_list(wing_node_indices)
    bridle_origin_indices = _as_index_list(bridle_origin_indices)

    coords_initial = np.asarray(nodes, dtype=float)

    relaxation_fixed = sorted(set(fixed_indices).union(wing_node_indices))
    for idx in bridle_origin_indices:
        if idx in relaxation_fixed:
            relaxation_fixed.remove(idx)

    psystem = build_psystem(
        [np.asarray(node, dtype=float).copy() for node in nodes],
        list(masses),
        connectivity,
        l0_arr,
        pulley_dict,
        relaxation_fixed,
    )
    relaxation_fixed_ps = _to_psystem_indices(relaxation_fixed, nodes, psystem)
    bridle_origin_indices_ps = _to_psystem_indices(
        bridle_origin_indices, nodes, psystem
    )
    set_particle_fixed_states(
        psystem,
        relaxation_fixed_ps,
        line_constraint_indices=bridle_origin_indices_ps,
        line_constraint=(0.0, 0.0, 1.0),
    )

    symmetry_map = None
    if build_symmetry_mapping is not None:
        symmetry_map = build_symmetry_mapping(psystem.x_v_current_3D[0].copy())

    stage_histories: dict[str, np.ndarray] = {}
    stage_converged: dict[str, bool] = {}

    for label, force_z in (("pull", pull_force), ("settle", settle_force)):
        f_ext = make_nodal_force_vector(
            psystem.n, bridle_origin_indices_ps, (0.0, 0.0, force_z)
        )
        stage_debug_callback = None
        if debug_callback is not None:
            stage_debug_callback = (
                lambda coords, step_i, e_kin, stage=label: debug_callback(
                    stage,
                    _restore_yaml_coordinates(coords_initial, coords),
                    step_i,
                    e_kin,
                )
            )
        converged, history = kinetic_damping_solve(
            psystem,
            f_ext,
            tol=tol,
            settle_window=settle_window,
            max_steps=max_steps_per_stage,
            symmetry_map=symmetry_map,
            force_symmetry=force_symmetry,
            debug_callback=stage_debug_callback,
        )
        stage_histories[label] = history
        stage_converged[label] = converged

    coords_relaxed = _restore_yaml_coordinates(
        coords_initial, psystem.x_v_current_3D[0].copy()
    )
    if keep_origin_position and bridle_origin_indices:
        initial_origin = coords_initial[bridle_origin_indices].mean(axis=0)
        relaxed_origin = coords_relaxed[bridle_origin_indices].mean(axis=0)
        coords_relaxed += initial_origin - relaxed_origin

    final_psystem = build_psystem(
        [coord.copy() for coord in coords_relaxed],
        list(masses),
        connectivity,
        l0_arr,
        pulley_dict,
        fixed_indices,
    )

    return PSMRelaxationResult(
        psystem=final_psystem,
        coords_initial=coords_initial,
        coords_relaxed=coords_relaxed,
        fixed_indices=fixed_indices,
        stage_histories=stage_histories,
        stage_converged=stage_converged,
    )


def build_raw_fem_kite(struc_geometry: dict):
    """Create a FEM kite without running the automatic ASKITE bridle relaxation."""
    (
        struc_nodes,
        m_arr,
        _struc_node_le_indices,
        _struc_node_te_indices,
        _power_tape_index,
        _steering_tape_indices,
        _pulley_node_indices,
        canopy_sections,
        strut_sections,
        _simplified_bridle_points,
        kite_connectivity_arr,
        _bridle_connectivity_arr,
        _bridle_diameter_arr,
        l0_arr,
        k_arr,
        c_arr,
        linktype_arr,
        _pulley_line_indices,
        pulley_line_to_other_node_pair_dict,
    ) = read_struc_geometry_yaml_level_2.main(struc_geometry)

    initial_conditions = []
    vel_ini = np.zeros((len(struc_nodes), 3))
    fixed_set = {int(i) for i in struc_geometry.get("fixed_point_indices", [])}
    for node_id, pos in enumerate(struc_nodes):
        initial_conditions.append(
            [
                np.asarray(pos, dtype=float),
                vel_ini[node_id],
                float(m_arr[node_id]),
                node_id in fixed_set,
            ]
        )

    spring_matrix = []
    pulley_matrix = []
    beam_matrix = []
    seen_pulley_triplets = set()

    for idx, (cicj, k, c, l0, linktype) in enumerate(
        zip(kite_connectivity_arr, k_arr, c_arr, l0_arr, linktype_arr)
    ):
        ci, cj = int(cicj[0]), int(cicj[1])
        lt = str(linktype).lower()

        if lt == "pulley":
            map_val = pulley_line_to_other_node_pair_dict.get(str(idx))
            if map_val is None:
                spring_matrix.append([ci, cj, float(k), float(c), float(l0), lt])
                continue

            try:
                ci_map, cj_map, ck = int(map_val[3]), int(map_val[4]), int(map_val[5])
            except Exception:
                cj_map, ck = int(map_val[0]), int(map_val[1])
                ci_map = ci

            triplet = (ci_map, cj_map, ck)
            if triplet in seen_pulley_triplets:
                continue
            seen_pulley_triplets.add(triplet)

            if ci_map != cj_map:
                pulley_matrix.append(
                    [ci_map, cj_map, ck, float(k), float(c), float(l0)]
                )
        elif lt == "inflatable_beam":
            beam_matrix.append([ci, cj, float(k), float(c), float(l0)])
        else:
            spring_matrix.append([ci, cj, float(k), float(c), float(l0), lt])

    kite = FEM_structure(
        initial_conditions=initial_conditions,
        spring_matrix=spring_matrix,
        pulley_matrix=pulley_matrix,
        beam_matrix=beam_matrix,
    )
    wing_nodes = sorted(
        {int(node) for section in canopy_sections + strut_sections for node in section}
    )
    return kite, wing_nodes


def run_psm_stretch():
    struc_geometry = load_yaml(PSM_GEOMETRY_PATH)
    (
        nodes,
        masses,
        connectivity,
        l0_arr,
        _k_arr,
        _c_arr,
        _linktype_arr,
        pulley_dict,
        fixed_indices,
    ) = parse_psm_geometry(struc_geometry)

    wing_nodes = [idx - 1 for idx in infer_wing_node_indices(struc_geometry)]
    result = relax_bridles_psm(
        nodes=nodes,
        masses=masses,
        connectivity=connectivity,
        l0_arr=l0_arr,
        pulley_dict=pulley_dict,
        fixed_indices=fixed_indices,
        wing_node_indices=wing_nodes,
        bridle_origin_indices=fixed_indices,
        build_psystem=build_psystem,
        force_symmetry=force_symmetry_psm,
        build_symmetry_mapping=build_symmetry_mapping,
        pull_force=BRIDLE_RELAX_PULL_FORCE,
        settle_force=BRIDLE_RELAX_SETTLE_FORCE,
        tol=CONVERGENCE_TOL,
        settle_window=SETTLE_WINDOW,
        max_steps_per_stage=RELAX_MAX_STEPS_PER_STAGE,
    )

    print(
        "[PSM] bridle stretch: "
        f"pull converged={result.stage_converged['pull']}, "
        f"settle converged={result.stage_converged['settle']}"
    )
    return {
        "coords_initial": result.coords_initial,
        "coords_final": result.coords_relaxed,
        "connectivity": [(int(row[0]), int(row[1])) for row in connectivity],
        "wing_nodes": wing_nodes,
        "origin_nodes": fixed_indices,
    }


def run_fem_stretch():
    struc_geometry = load_yaml(FEM_GEOMETRY_PATH)
    kite, wing_nodes = build_raw_fem_kite(struc_geometry)
    kite = fix_nodes(kite, FEM_FIXED_NODES)
    coords_initial = kite.coords_current.reshape((-1, 3)).copy()

    # Existing kite_fem helper: fixes wing_nodes internally and pulls origin nodes.
    kite_stretched = relaxbridles(kite, wing_nodes, FEM_ORIGIN_NODES)
    kite_stretched = fix_nodes(kite_stretched, FEM_FIXED_NODES)
    coords_final = kite_stretched.coords_current.reshape((-1, 3)).copy()

    return {
        "coords_initial": coords_initial,
        "coords_final": coords_final,
        "structure": kite_stretched,
        "wing_nodes": wing_nodes,
        "origin_nodes": FEM_ORIGIN_NODES,
    }


def fem_segments(structure: FEM_structure) -> list[tuple[int, int, str]]:
    segments = []
    for beam in structure.beam_elements:
        segments.append((int(beam.beam.n1), int(beam.beam.n2), "beam"))
    for spring in structure.spring_elements:
        segments.append(
            (int(spring.spring.n1), int(spring.spring.n2), spring.springtype)
        )
    return segments


def set_equal_3d_limits(ax, coords: np.ndarray) -> None:
    coords = np.asarray(coords, dtype=float)
    finite = np.isfinite(coords).all(axis=1)
    pts = coords[finite]
    if len(pts) == 0:
        return
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    center = 0.5 * (mins + maxs)
    half_range = 0.55 * float(np.max(maxs - mins))
    if half_range == 0:
        half_range = 1.0
    ax.set_xlim(center[0] - half_range, center[0] + half_range)
    ax.set_ylim(center[1] - half_range, center[1] + half_range)
    ax.set_zlim(center[2] - half_range, center[2] + half_range)
    ax.set_box_aspect((1.0, 1.0, 1.0))


def clean_axis(ax) -> None:
    ax.grid(False)
    ax.set_axis_off()
    ax.view_init(elev=18, azim=-155)


def plot_segments(ax, coords, segments, wing_nodes: set[int]) -> None:
    for n1, n2, kind in segments:
        if n1 < 0 or n2 < 0 or n1 >= len(coords) or n2 >= len(coords):
            continue
        p1 = coords[n1]
        p2 = coords[n2]
        if not np.isfinite([*p1, *p2]).all():
            continue

        if kind == "beam":
            color, lw, zorder = "black", 1.4, 4
        elif n1 in wing_nodes and n2 in wing_nodes:
            color, lw, zorder = "#0072B2", 0.8, 3
        elif kind == "pulley":
            color, lw, zorder = "darkgreen", 0.8, 5
        else:
            color, lw, zorder = "0.45", 0.7, 2

        ax.plot(
            [p1[0], p2[0]],
            [p1[1], p2[1]],
            [p1[2], p2[2]],
            color=color,
            lw=lw,
            zorder=zorder,
        )


def plot_model(ax, title, coords, segments, wing_nodes, origin_nodes) -> None:
    wing_nodes = set(int(idx) for idx in wing_nodes)
    origin_nodes = [int(idx) for idx in origin_nodes]

    plot_segments(ax, coords, segments, wing_nodes)

    wing = [idx for idx in wing_nodes if 0 <= idx < len(coords)]
    if wing:
        pts = coords[wing]
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],
            s=4,
            color="black",
            depthshade=False,
            zorder=8,
        )

    origin = [
        idx
        for idx in origin_nodes
        if 0 <= idx < len(coords) and np.isfinite(coords[idx]).all()
    ]
    if origin:
        pts = coords[origin]
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],
            s=24,
            color="#D55E00",
            depthshade=False,
            zorder=12,
        )

    set_equal_3d_limits(ax, coords)
    clean_axis(ax)
    ax.set_title(title, fontsize=10)


def save_plot(psm_result, fem_result, show: bool = False) -> None:
    psm_wing_nodes = set(psm_result["wing_nodes"])
    psm_segments = [
        (
            n1,
            n2,
            "wing" if n1 in psm_wing_nodes and n2 in psm_wing_nodes else "bridle",
        )
        for n1, n2 in psm_result["connectivity"]
    ]
    fem_plot_segments = fem_segments(fem_result["structure"])

    fig = plt.figure(figsize=(9.5, 7.0))
    axes = [
        fig.add_subplot(2, 2, 1, projection="3d"),
        fig.add_subplot(2, 2, 2, projection="3d"),
        fig.add_subplot(2, 2, 3, projection="3d"),
        fig.add_subplot(2, 2, 4, projection="3d"),
    ]

    plot_model(
        axes[0],
        "PSM before stretching",
        psm_result["coords_initial"],
        psm_segments,
        psm_result["wing_nodes"],
        psm_result["origin_nodes"],
    )
    plot_model(
        axes[1],
        "PSM after stretching",
        psm_result["coords_final"],
        psm_segments,
        psm_result["wing_nodes"],
        psm_result["origin_nodes"],
    )
    plot_model(
        axes[2],
        "FEM before stretching",
        fem_result["coords_initial"],
        fem_plot_segments,
        fem_result["wing_nodes"],
        fem_result["origin_nodes"],
    )
    plot_model(
        axes[3],
        "FEM after stretching",
        fem_result["coords_final"],
        fem_plot_segments,
        fem_result["wing_nodes"],
        fem_result["origin_nodes"],
    )

    fig.tight_layout(pad=0.6)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT_PDF, bbox_inches="tight")
    fig.savefig(OUTPUT_SVG, bbox_inches="tight")
    print(f"[stretching_lines] wrote {OUTPUT_PNG}")
    print(f"[stretching_lines] wrote {OUTPUT_PDF}")
    print(f"[stretching_lines] wrote {OUTPUT_SVG}")
    if show:
        plt.show()
    plt.close(fig)


def main(show: bool = False) -> None:
    psm_result = run_psm_stretch()
    fem_result = run_fem_stretch()
    save_plot(psm_result, fem_result, show=show)


if __name__ == "__main__":
    main(show="--show" in {arg.lower() for arg in sys.argv[1:]})
