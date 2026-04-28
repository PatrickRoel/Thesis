"""Utilities for PSM hanging-test solves.

The relaxation flow mirrors ``kite_fem.Functions.relaxbridles``: keep the
wing/canopy nodes fixed, pull the bridle support nodes to settle the bridle
network, then rebuild the particle system from the relaxed coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

import numpy as np


BuildPSystem = Callable[
    [list[np.ndarray], list[float], list[list[Any]], list[float], dict, list[int]], Any
]


@dataclass
class PSMRelaxationResult:
    """Container returned by :func:`relax_bridles_psm`."""

    psystem: Any
    coords_initial: np.ndarray
    coords_relaxed: np.ndarray
    fixed_indices: list[int]
    stage_histories: dict[str, np.ndarray]
    stage_converged: dict[str, bool]


def node_ids_from_table(table: dict) -> list[int]:
    """Return integer node ids from a YAML table with an ``id`` first column."""
    return [int(row[0]) for row in table["data"]]


def infer_wing_node_indices(struc_geometry: dict) -> list[int]:
    """Return wing node ids from a level-1 PSM geometry dictionary."""
    return node_ids_from_table(struc_geometry["wing_particles"])


def infer_bridle_node_indices(struc_geometry: dict) -> list[int]:
    """Return bridle node ids from a level-1 PSM geometry dictionary."""
    return node_ids_from_table(struc_geometry["bridle_particles"])


def _as_index_list(indices: Iterable[int]) -> list[int]:
    return [int(idx) for idx in indices]


def set_particle_fixed_states(
    psystem: Any,
    fixed_indices: Iterable[int],
    *,
    line_constraint_indices: Iterable[int] = (),
    line_constraint: Iterable[float] = (0.0, 0.0, 1.0),
) -> None:
    """Apply fixed/free states directly to the particles in a PSS system.

    ``line_constraint_indices`` are fixed with a line constraint, so they can
    only move along ``line_constraint``. This is useful for bridle-origin
    relaxation, where the support point should slide in z but not sideways.
    """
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


def set_particle_coordinates(
    psystem: Any,
    coords: np.ndarray,
    *,
    reset_velocity: bool = True,
) -> None:
    """Overwrite particle coordinates, including fixed particles."""
    coords = np.asarray(coords, dtype=float)
    for particle, coord in zip(psystem.particles, coords):
        particle.update_pos_unsafe(coord)
        if reset_velocity:
            particle.update_vel_unsafe(np.zeros(3))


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
    """Run the PSS kinetic damping loop and return convergence history."""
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
    """Create a 3*n nodal force vector with ``force`` applied at each node."""
    f_ext = np.zeros(int(n_nodes) * 3)
    force = np.asarray(force, dtype=float)
    for node_idx in node_indices:
        start = int(node_idx) * 3
        f_ext[start : start + 3] += force
    return f_ext


def _uses_cleaned_yaml_indexing(nodes: list[np.ndarray], psystem: Any) -> bool:
    """Return true when PSS removed the unconnected YAML node 0."""
    return psystem.n == len(nodes) - 1


def _to_psystem_indices(indices: Iterable[int], nodes: list[np.ndarray], psystem: Any) -> list[int]:
    """Map YAML node ids to PSS particle indices.

    The hanging-test YAML keeps node 0 as an unconnected KCU/bridle point.
    PSS removes unconnected particles by default, so YAML node ``i`` becomes
    particle index ``i - 1``.
    """
    indices = _as_index_list(indices)
    if _uses_cleaned_yaml_indexing(nodes, psystem):
        return [idx - 1 for idx in indices]
    return indices


def _restore_yaml_coordinates(
    coords_initial: np.ndarray,
    coords_psystem: np.ndarray,
) -> np.ndarray:
    """Insert cleaned PSS coordinates back into the original YAML index space."""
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
    """Relax bridle lines before the loaded PSM solve.

    Parameters
    ----------
    nodes, masses, connectivity, l0_arr, pulley_dict
        Parsed PSM model data, usually returned by ``parse_psm_geometry``.
    fixed_indices
        Fixed nodes for the final hanging-test solve.
    wing_node_indices
        Nodes held fixed while the bridle network is relaxed.
    bridle_origin_indices
        Support/origin nodes that are pulled during relaxation. They are
        constrained to move along the z-axis.
    build_psystem
        Callable with the same signature as ``Hanging_test_psm.build_psystem``.
    pull_force, settle_force
        Two-stage z-load applied at each bridle origin, following the FEM
        method's large pull followed by a small settling load. Positive values
        pull the support nodes away from the wing in the current hanging-test
        coordinate system.
    keep_origin_position
        If true, translate the relaxed coordinates so the mean origin-node
        position is restored to its initial value after the bridle-only solve.
        The hanging-test default is false, so the main solve starts from the
        actual pulled-up relaxed state.
    debug_callback
        Optional callback called as ``debug_callback(stage, coords, step, e_kin)``
        during the pull and settle stages.
    """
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


def relax_wing_psm(
    *,
    nodes: list[np.ndarray],
    masses: list[float],
    connectivity: list[list[Any]],
    l0_arr: list[float],
    pulley_dict: dict,
    fixed_indices: Iterable[int],
    bridle_node_indices: Iterable[int],
    build_psystem: BuildPSystem,
    force_symmetry: Callable[[Any, dict], None] | None = None,
    build_symmetry_mapping: Callable[[np.ndarray], dict] | None = None,
    tol: float = 1e-6,
    settle_window: int = 10,
    max_steps: int | None = None,
    debug_callback: Callable[[str, np.ndarray, int, float], None] | None = None,
) -> PSMRelaxationResult:
    """Relax wing nodes while holding all bridle nodes fixed.

    This is intended to run after ``relax_bridles_psm``. The input ``nodes``
    should therefore already contain the bridle-relaxed coordinates.
    """
    fixed_indices = _as_index_list(fixed_indices)
    bridle_node_indices = _as_index_list(bridle_node_indices)
    coords_initial = np.asarray(nodes, dtype=float)

    psystem = build_psystem(
        [np.asarray(node, dtype=float).copy() for node in nodes],
        list(masses),
        connectivity,
        l0_arr,
        pulley_dict,
        bridle_node_indices,
    )

    symmetry_map = None
    if build_symmetry_mapping is not None:
        symmetry_map = build_symmetry_mapping(psystem.x_v_current_3D[0].copy())

    stage_debug_callback = None
    if debug_callback is not None:
        stage_debug_callback = (
            lambda coords, step_i, e_kin: debug_callback(
                "wing", coords, step_i, e_kin
            )
        )

    converged, history = kinetic_damping_solve(
        psystem,
        np.zeros(psystem.n * 3),
        tol=tol,
        settle_window=settle_window,
        max_steps=max_steps,
        symmetry_map=symmetry_map,
        force_symmetry=force_symmetry,
        debug_callback=stage_debug_callback,
    )

    coords_relaxed = psystem.x_v_current_3D[0].copy()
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
        stage_histories={"wing": history},
        stage_converged={"wing": converged},
    )
