import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
LOCAL_PSS_SRC = Path(
    "/home/jellepoland/ownCloud/phd/code/Particle_System_Simulator/src"
)

PSM_SEGMENT_LENGTH = 1.0  # [m]
FEM_BEAM_LENGTH = 1.0  # [m]
TIP_FORCE = 5.0  # [N]
FEM_E = 210e5  # [Pa]
FEM_I = 1.6e-5  # [m^4]
FEM_A = 0.1  # [m^2]

PSM_SEGMENTS = (1, 3, 5)
FEM_SEGMENTS = (1, 3, 5, 8)
LOAD_PARAMS = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0)
PSM_STIFFNESS_MODELS = (
    ("3d_scaling", "PSM2D.csv"),
    ("2d_stiffness", "PSM2D_stiffness.csv"),
)

PSM_PARAMS = {
    "c": 100,
    "m_segment": 4,
    "dt": 0.05,
    "t_steps": 1000,
    "abs_tol": 1e-50,
    "rel_tol": 1e-5,
    "max_iter": 1e5,
}


def add_local_dependency_paths():
    for path in (LOCAL_PSS_SRC,):
        path_string = str(path)
        if path.is_dir() and path_string not in sys.path:
            sys.path.insert(0, path_string)

    for path in sorted((REPO_ROOT / "venv").glob("lib*/python*/site-packages")):
        path_string = str(path)
        if path.is_dir() and path_string not in sys.path:
            sys.path.append(path_string)


def calculate_psm_stiffnesses(bending_stiffness, l_side, stiffness_model):
    if stiffness_model == "3d_scaling":
        spring_stiffness = bending_stiffness / (2.4 * l_side**3)
        cross_stiffness = spring_stiffness
    elif stiffness_model == "2d_stiffness":
        spring_stiffness = bending_stiffness / l_side**3
        cross_stiffness = bending_stiffness
    else:
        raise ValueError(f"Unknown PSM stiffness model: {stiffness_model}")

    return spring_stiffness, cross_stiffness


def build_psm_cantilever(n_segments, load_param, stiffness_model):
    if load_param <= 0:
        raise ValueError("load_param must be positive for a PSM simulation")

    beam_length = PSM_SEGMENT_LENGTH * n_segments
    l_side = PSM_SEGMENT_LENGTH
    n_row = n_segments + 1
    bending_stiffness = TIP_FORCE * beam_length**2 / load_param
    spring_stiffness, cross_stiffness = calculate_psm_stiffnesses(
        bending_stiffness, l_side, stiffness_model
    )

    params = dict(PSM_PARAMS)
    params.update(
        {
            "k": spring_stiffness,
            "L": beam_length,
            "n_row": n_row,
            "k_cross": cross_stiffness,
            "n": n_row * 4,
            "L_0": PSM_SEGMENT_LENGTH,
        }
    )

    initial_conditions = []
    xyz_coordinates = np.zeros((params["n"], 3))
    for i in range(params["n"]):
        if i < n_row:
            xyz_coordinates[i] = [i * params["L_0"], 0, 0]
        elif i < 2 * n_row:
            xyz_coordinates[i] = [(i - n_row) * params["L_0"], -l_side, 0]
        elif i < 3 * n_row:
            xyz_coordinates[i] = [
                (i - 2 * n_row) * params["L_0"],
                -l_side,
                l_side,
            ]
        else:
            xyz_coordinates[i] = [(i - 3 * n_row) * params["L_0"], 0, l_side]

        fixed = i in (0, n_row, 2 * n_row, 3 * n_row)
        initial_conditions.append(
            [
                xyz_coordinates[i],
                np.zeros(3),
                params["m_segment"],
                fixed,
                [0, 0, 0],
                "point",
            ]
        )

    connections = []
    for i in range(params["n"]):
        if i < n_row - 1:
            connections.append([i, i + 1, params["k"], params["c"]])
            connections.append([i, i + n_row, params["k"], params["c"]])
            connections.append([i, i + 3 * n_row, params["k"], params["c"]])
            connections.append([i, i + n_row + 1, params["k_cross"], params["c"]])
            connections.append([i, i + 3 * n_row + 1, params["k_cross"], params["c"]])
            connections.append([i, i + 2 * n_row, params["k_cross"], params["c"]])
        elif 2 * n_row - 1 > i > n_row - 1 or 3 * n_row - 1 > i > 2 * n_row - 1:
            connections.append([i, i + 1, params["k"], params["c"]])
            connections.append([i, i + n_row, params["k"], params["c"]])
            connections.append([i, i + n_row + 1, params["k_cross"], params["c"]])
            connections.append([i, i - n_row + 1, params["k_cross"], params["c"]])
        elif i == n_row - 1:
            connections.append([i, i + 3 * n_row, params["k"], params["c"]])
            connections.append([i, i + 2 * n_row, params["k_cross"], params["c"]])
        elif 4 * n_row - 1 > i > 3 * n_row - 1:
            connections.append([i, i + 1, params["k"], params["c"]])
            connections.append([i, i - 3 * n_row + 1, params["k_cross"], params["c"]])
            connections.append([i, i - n_row + 1, params["k_cross"], params["c"]])
            connections.append([i, i - 2 * n_row, params["k_cross"], params["c"]])
        elif i == 4 * n_row - 1:
            connections.append([i, i - n_row, params["k"], params["c"]])
            connections.append([i, i - 2 * n_row, params["k_cross"], params["c"]])
        else:
            connections.append([i, i - n_row, params["k"], params["c"]])

    f_ext = np.zeros((params["n"], 3))
    for node_idx in (n_row - 1, 2 * n_row - 1, 3 * n_row - 1, 4 * n_row - 1):
        f_ext[node_idx] = [0, 0, TIP_FORCE / 4]

    return params, initial_conditions, connections, f_ext.flatten()


def centerline_positions(positions, params):
    x = []
    y = []
    z = []
    n_row = params["n_row"]
    for i in range(n_row):
        x.append((positions[i][0][0] + positions[i + 2 * n_row][0][0]) / 2)
        y.append((positions[i][0][1] + positions[i + 2 * n_row][0][1]) / 2)
        z.append((positions[i][0][2] + positions[i + 2 * n_row][0][2]) / 2)

    return np.array(x), np.array(y), np.array(z)


def calculate_psm_deflection(n_segments, load_param, stiffness_model):
    if load_param == 0:
        return {
            "L_ratio": float(n_segments),
            "Load_param": 0.0,
            "Vertical_disp": 0.0,
            "Horizontal_disp": 0.0,
            "Beam_angle": 0.0,
        }

    from PSS.particleSystem.ParticleSystem import ParticleSystem

    params, initial_conditions, connections, f_ext = build_psm_cantilever(
        n_segments, load_param, stiffness_model
    )
    particle_system = ParticleSystem(
        connections, initial_conditions, params, init_surface=False
    )

    t_vector = np.linspace(
        params["dt"], params["t_steps"] * params["dt"], params["t_steps"]
    )
    kinetic_energy = []

    for step in t_vector:
        particle_system.kin_damp_sim(f_ext)
        _, velocity = particle_system.x_v_current
        kinetic_energy.append(np.linalg.norm(velocity * velocity))

        if step > 10 and np.max(kinetic_energy[-10:-1]) <= 1e-29:
            break

    final_positions = [
        [particle.x, particle.v, particle.m, particle.fixed, particle.constraint_type]
        for particle in particle_system.particles
    ]

    x_init, y_init, z_init = centerline_positions(initial_conditions, params)
    x_final, y_final, z_final = centerline_positions(final_positions, params)

    beam_length = params["L"]
    vertical_disp = (
        np.sqrt(y_final[-1] ** 2 + z_final[-1] ** 2)
        - np.sqrt(y_init[-1] ** 2 + z_init[-1] ** 2)
    ) / beam_length
    horizontal_disp = (x_final[-1] - x_init[-1]) / -beam_length
    beam_angle = np.arctan2(
        np.sqrt((y_final[-1] - y_final[-2]) ** 2 + (z_final[-1] - z_final[-2]) ** 2),
        x_final[-1] - x_final[-2],
    )

    return {
        "L_ratio": float(n_segments),
        "Load_param": load_param,
        "Vertical_disp": vertical_disp,
        "Horizontal_disp": horizontal_disp,
        "Beam_angle": beam_angle,
    }


def calculate_psm_results():
    runtime_rows = []

    for stiffness_model, output_file in PSM_STIFFNESS_MODELS:
        rows = []
        for n_segments in PSM_SEGMENTS:
            start = time.perf_counter()
            for load_param in LOAD_PARAMS:
                rows.append(
                    calculate_psm_deflection(n_segments, load_param, stiffness_model)
                )
            runtime = time.perf_counter() - start
            runtime_rows.append(
                {
                    "solver": "PSM",
                    "stiffness_model": stiffness_model,
                    "segments": n_segments,
                    "nodes": 4 * (n_segments + 1),
                    "dof": 12 * n_segments,
                    "output_file": output_file,
                    "n_load_cases": len(LOAD_PARAMS),
                    "runtime_seconds": runtime,
                }
            )

        df = pd.DataFrame(rows)
        df.to_csv(SCRIPT_DIR / output_file, index=False)
    return runtime_rows


def build_fem_beam(n_segments):
    from kite_fem.FEMStructure import FEM_structure

    element_length = FEM_BEAM_LENGTH / n_segments
    initial_conditions = []
    for i in range(n_segments + 1):
        initial_conditions.append(
            [
                [i * element_length, 0.0, 0.0],
                [0, 0, 0],
                1,
                i == 0,
            ]
        )

    beam_matrix = []
    for i in range(n_segments):
        beam_matrix.append([i, i + 1, 0.25, 0.7, element_length])

    beam = FEM_structure(initial_conditions, beam_matrix=beam_matrix)
    for beam_element in beam.beam_elements:
        beam_element.set_beam_properties(FEM_E, FEM_A, FEM_I, element_length)
        beam_element.update_inflatable_beam_properties = lambda: None
    return beam


def calculate_fem_results_for_segments(n_segments):
    steel_beam = build_fem_beam(n_segments)
    rows = []

    for load_param in LOAD_PARAMS:
        if load_param == 0:
            rows.append(
                {
                    "Load_param": 0.0,
                    "Vertical_disp": 0.0,
                    "Horizontal_disp": 0.0,
                    "Beam_angle": 0.0,
                }
            )
            continue

        tip_load = load_param * FEM_E * FEM_I / FEM_BEAM_LENGTH**2
        fe = np.zeros(steel_beam.N)
        fe[1::6][-1] = -tip_load
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            steel_beam.solve(
                fe=fe,
                max_iterations=2000,
                tolerance=0.01,
                convergence_criteria="residual",
                step_limit=2,
                relax_init=1,
                relax_update=0.95,
                k_update=1,
                I_stiffness=25,
                print_info=False,
            )

        rows.append(
            {
                "Load_param": load_param,
                "Vertical_disp": -steel_beam.coords_rotations_current[1::6][-1]
                / FEM_BEAM_LENGTH,
                "Horizontal_disp": 1
                - steel_beam.coords_rotations_current[0::6][-1] / FEM_BEAM_LENGTH,
                "Beam_angle": -steel_beam.coords_rotations_current[-1],
            }
        )
        steel_beam.reset()

    return pd.DataFrame(rows)


def calculate_fem_results():
    runtime_rows = []

    for n_segments in FEM_SEGMENTS:
        start = time.perf_counter()
        df = calculate_fem_results_for_segments(n_segments)
        runtime = time.perf_counter() - start

        n_nodes = n_segments + 1
        output_file = f"FEM_timoshenko{n_nodes}node.csv"
        df.to_csv(SCRIPT_DIR / output_file, index=False)
        runtime_rows.append(
            {
                "solver": "FEM",
                "stiffness_model": "",
                "segments": n_segments,
                "nodes": n_nodes,
                "dof": 6 * n_segments,
                "output_file": output_file,
                "n_load_cases": len(LOAD_PARAMS),
                "runtime_seconds": runtime,
            }
        )

    return runtime_rows


def main():
    add_local_dependency_paths()
    runtime_rows = []
    runtime_rows.extend(calculate_psm_results())
    runtime_rows.extend(calculate_fem_results())

    runtimes = pd.DataFrame(runtime_rows)
    runtimes.to_csv(SCRIPT_DIR / "runtimes.csv", index=False)
    print(runtimes.to_string(index=False))


if __name__ == "__main__":
    main()
