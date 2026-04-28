import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

# Model parameters
C = 100  # [N s/m] damping coefficient
M_SEGMENT = 4  # [kg] mass of each node
DT = 0.05  # [s] simulation timestep
T_STEPS = 1000  # [-] number of simulated time steps
ABS_TOL = 1e-50  # [m/s] absolute error tolerance iterative solver
REL_TOL = 1e-5  # [-] relative error tolerance iterative solver
MAX_ITER = 1e5  # [-] maximum number of iterations

# Cantilever parameters
P = 1  # [N] force applied at the end of the cantilever
EI = 100  # [N*m^2] bending stiffness of the cantilever
L = 5  # [m] length of the cantilever
L_SIDE = 1  # [m] length of the square side


def make_params():
    """Create a fresh parameters dictionary for one cantilever simulation."""
    k_ei = (1 / L_SIDE) ** 3
    n_row = int(L / L_SIDE) + 1

    return {
        "c": C,
        "m_segment": M_SEGMENT,
        "dt": DT,
        "t_steps": T_STEPS,
        "abs_tol": ABS_TOL,
        "rel_tol": REL_TOL,
        "max_iter": MAX_ITER,
        "k": (EI * k_ei) / 2.4,
        "L": L,
        "n_row": n_row,
        "k_cross": (EI * k_ei) / 2.4,
        "n": n_row * 4,
        "L_0": L / (n_row - 1),
    }


def build_cantilever(params):
    """Build the square-section particle-spring cantilever."""
    initial_conditions = []
    connections = []
    xyz_coordinates = np.zeros((params["n"], 3))

    for i in range(params["n"]):
        if i < params["n_row"]:
            xyz_coordinates[i] = [i * params["L_0"], 0, 0]
        elif i < 2 * params["n_row"]:
            xyz_coordinates[i] = [(i - params["n_row"]) * params["L_0"], -L_SIDE, 0]
        elif i < 3 * params["n_row"]:
            xyz_coordinates[i] = [
                (i - 2 * params["n_row"]) * params["L_0"],
                -L_SIDE,
                L_SIDE,
            ]
        else:
            xyz_coordinates[i] = [(i - 3 * params["n_row"]) * params["L_0"], 0, L_SIDE]

        fixed = i in (0, params["n_row"], 2 * params["n_row"], 3 * params["n_row"])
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

    for i in range(params["n"]):
        if i < params["n_row"] - 1:
            connections.append([i, i + 1, params["k"], params["c"]])
            connections.append([i, i + params["n_row"], params["k"], params["c"]])
            connections.append([i, i + 3 * params["n_row"], params["k"], params["c"]])
            connections.append(
                [i, i + params["n_row"] + 1, params["k_cross"], params["c"]]
            )
            connections.append(
                [i, i + 3 * params["n_row"] + 1, params["k_cross"], params["c"]]
            )
            connections.append(
                [i, i + 2 * params["n_row"], params["k_cross"], params["c"]]
            )
        elif (
            2 * params["n_row"] - 1 > i > params["n_row"] - 1
            or 3 * params["n_row"] - 1 > i > 2 * params["n_row"] - 1
        ):
            connections.append([i, i + 1, params["k"], params["c"]])
            connections.append([i, i + params["n_row"], params["k"], params["c"]])
            connections.append(
                [i, i + params["n_row"] + 1, params["k_cross"], params["c"]]
            )
            connections.append(
                [i, i - params["n_row"] + 1, params["k_cross"], params["c"]]
            )
        elif 4 * params["n_row"] - 1 > i > 3 * params["n_row"] - 1:
            connections.append([i, i + 1, params["k"], params["c"]])
            connections.append(
                [i, i - 3 * params["n_row"] + 1, params["k_cross"], params["c"]]
            )
            connections.append(
                [i, i - params["n_row"] + 1, params["k_cross"], params["c"]]
            )
            connections.append(
                [i, i - 2 * params["n_row"], params["k_cross"], params["c"]]
            )
        elif i == params["n_row"] - 1:
            connections.append([i, i + 3 * params["n_row"], params["k"], params["c"]])
            connections.append(
                [i, i + 2 * params["n_row"], params["k_cross"], params["c"]]
            )
        elif i == 4 * params["n_row"] - 1:
            connections.append([i, i - params["n_row"], params["k"], params["c"]])
            connections.append(
                [i, i - 2 * params["n_row"], params["k_cross"], params["c"]]
            )
        else:
            connections.append([i, i - params["n_row"], params["k"], params["c"]])

    return initial_conditions, connections


def make_external_force(params, force_angle):
    """Create the end force vector, distributed over the four free-end corner nodes."""
    p_y = P * np.cos(np.deg2rad(force_angle))
    p_z = P * np.sin(np.deg2rad(force_angle))
    f_ext = np.zeros((params["n"], 3))

    for node_idx in (
        params["n_row"] - 1,
        2 * params["n_row"] - 1,
        3 * params["n_row"] - 1,
        4 * params["n_row"] - 1,
    ):
        f_ext[node_idx] = [0, -p_y / 4, p_z / 4]

    return f_ext.flatten()


def centerline_positions(positions, params):
    x = []
    y = []
    z = []
    for i in range(params["n_row"]):
        x.append((positions[i][0][0] + positions[i + 2 * params["n_row"]][0][0]) / 2)
        y.append((positions[i][0][1] + positions[i + 2 * params["n_row"]][0][1]) / 2)
        z.append((positions[i][0][2] + positions[i + 2 * params["n_row"]][0][2]) / 2)

    return np.array(x), np.array(y), np.array(z)


def run_simulation(force_angle):
    from PSS.particleSystem.ParticleSystem import ParticleSystem

    params = make_params()
    initial_conditions, connections = build_cantilever(params)
    f_ext = make_external_force(params, force_angle)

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
            print(
                f"Kinetic damping PS converged at t={step:.3f} s for force angle {force_angle:g} deg"
            )
            break

    final_positions = [
        [particle.x, particle.v, particle.m, particle.fixed, particle.constraint_type]
        for particle in particle_system.particles
    ]

    x_init, y_init, z_init = centerline_positions(initial_conditions, params)
    x_final, y_final, z_final = centerline_positions(final_positions, params)

    vertical_disp = (
        np.sqrt(y_final[-1] ** 2 + z_final[-1] ** 2)
        - np.sqrt(y_init[-1] ** 2 + z_init[-1] ** 2)
    ) / L
    horizontal_disp = (x_final[-1] - x_init[-1]) / -L
    beam_angle = np.arctan2(
        np.sqrt((y_final[-1] - y_final[-2]) ** 2 + (z_final[-1] - z_final[-2]) ** 2),
        x_final[-1] - x_final[-2],
    )

    return {
        "params": params,
        "initial_conditions": initial_conditions,
        "connections": connections,
        "final_positions": final_positions,
        "f_ext": f_ext,
        "L_ratio": L / L_SIDE,
        "Load_param": P * L**2 / EI,
        "Force_Angle": force_angle,
        "Vertical_disp": vertical_disp,
        "Horizontal_disp": horizontal_disp,
        "Beam_angle": beam_angle,
    }


def format_3d_axes(ax, params):
    ax.set_xlim(-0.1, params["L"] + params["L_0"] + 0.1)
    ax.set_ylim(-params["L_0"] - params["L"] - 0.1, 0.1)
    ax.set_zlim(-0.1, params["L"] + params["L_0"] + 0.1)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.view_init(elev=20, azim=-55)


def plot_cantilever(result, output_path):
    params = result["params"]
    initial_conditions = result["initial_conditions"]
    connections = result["connections"]
    f_ext = result["f_ext"]

    fig = plt.figure(figsize=(6, 3.5))
    ax = fig.add_subplot(projection="3d")

    for i, node in enumerate(initial_conditions):
        color = "red" if node[3] else "blue"
        ax.scatter(node[0][0], node[0][1], node[0][2], color=color, marker="o", s=18)
        ax.quiver(
            *node[0].tolist(),
            f_ext[3 * i],
            f_ext[3 * i + 1],
            f_ext[3 * i + 2],
            length=1,
            color="red",
            zorder=50,
        )

    for connection in connections:
        line = np.column_stack(
            [initial_conditions[connection[0]][0], initial_conditions[connection[1]][0]]
        )
        ax.plot(line[0], line[1], line[2], color="black", linewidth=0.8)

    format_3d_axes(ax, params)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main():
    force_angles = np.arange(0, 91, 5)
    results = [run_simulation(force_angle) for force_angle in force_angles]

    figure_result = next(result for result in results if result["Force_Angle"] == 90)
    figure_path = os.path.join(script_dir, "cantilever_psm.pdf")
    plot_cantilever(figure_result, figure_path)

    csv_path = os.path.join(script_dir, "PSM3D.csv")
    df = pd.DataFrame(
        {
            "L_ratio": [result["L_ratio"] for result in results],
            "Load_param": [result["Load_param"] for result in results],
            "Force_Angle": [result["Force_Angle"] for result in results],
            "Vertical_disp": [result["Vertical_disp"] for result in results],
            "Horizontal_disp": [result["Horizontal_disp"] for result in results],
            "Beam_angle": [result["Beam_angle"] for result in results],
        }
    )
    df.to_csv(csv_path, index=False)

    print(f"Saved figure to {figure_path}")
    print(f"Saved CSV to {csv_path}")


if __name__ == "__main__":
    main()
