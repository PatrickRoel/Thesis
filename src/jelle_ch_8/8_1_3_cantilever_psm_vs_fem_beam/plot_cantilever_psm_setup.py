import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp")

import matplotlib.pyplot as plt
import numpy as np

try:
    from .PSM_Cantilever3D import run_simulation
except ImportError:
    from PSM_Cantilever3D import run_simulation


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_PSS_SRC = "/home/jellepoland/ownCloud/phd/code/Particle_System_Simulator/src"


def add_local_pss_path():
    if os.path.isdir(LOCAL_PSS_SRC) and LOCAL_PSS_SRC not in sys.path:
        sys.path.insert(0, LOCAL_PSS_SRC)


def node_position(node):
    return np.asarray(node[0])


def plot_lattice_state(ax, positions, connections, f_ext):
    for connection in connections:
        line = np.column_stack(
            [
                node_position(positions[connection[0]]),
                node_position(positions[connection[1]]),
            ]
        )
        ax.plot(line[0], line[1], line[2], color="black", linewidth=0.7)

    for i, node in enumerate(positions):
        color = "red" if node[3] else "blue"
        position = node_position(node)
        ax.scatter(*position, color=color, marker="o", s=16, depthshade=False)
        force = np.asarray(f_ext[3 * i : 3 * i + 3])
        if np.linalg.norm(force) > 0:
            ax.quiver(
                *position,
                *force,
                length=1,
                normalize=True,
                color="red",
                linewidth=0.9,
                arrow_length_ratio=0.35,
            )


def format_clean_3d_axes(ax, all_positions):
    xyz = np.array([node_position(node) for node in all_positions])
    xyz_min = xyz.min(axis=0)
    xyz_max = xyz.max(axis=0)
    span = xyz_max - xyz_min
    span[span == 0] = 1
    margin = 0.12 * span.max()
    center = 0.5 * (xyz_min + xyz_max)
    half_range = 0.5 * span.max() + margin

    ax.set_xlim(center[0] - half_range, center[0] + half_range)
    ax.set_ylim(center[1] - half_range, center[1] + half_range)
    ax.set_zlim(center[2] - half_range, center[2] + half_range)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=25, azim=-60)
    ax.set_axis_off()
    ax.set_facecolor("none")

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_alpha(0)
        axis.line.set_alpha(0)


def plot_initial_and_deformed_cantilever(result, output_paths):
    initial_conditions = result["initial_conditions"]
    final_positions = result["final_positions"]
    connections = result["connections"]
    f_ext = result["f_ext"]
    all_positions = initial_conditions + final_positions

    fig = plt.figure(figsize=(7.0, 2.6))
    axes = [
        fig.add_subplot(1, 2, 1, projection="3d"),
        fig.add_subplot(1, 2, 2, projection="3d"),
    ]

    plot_lattice_state(axes[0], initial_conditions, connections, f_ext)
    plot_lattice_state(axes[1], final_positions, connections, f_ext)

    for ax in axes:
        format_clean_3d_axes(ax, all_positions)

    fig.patch.set_alpha(0)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.02)
    for output_path in output_paths:
        fig.savefig(output_path, bbox_inches="tight", transparent=True)
        fig.savefig(output_path, bbox_inches="tight", transparent=True)

    plt.close(fig)


def create_psm_cantilever_beam_setup():
    add_local_pss_path()
    result = run_simulation(force_angle=90)
    output_paths = [
        os.path.join(SCRIPT_DIR, "cantilever_psm.pdf"),
        os.path.join(SCRIPT_DIR, "cantilever_psm.svg"),
    ]
    plot_initial_and_deformed_cantilever(result, output_paths)


def main():
    create_psm_cantilever_beam_setup()


if __name__ == "__main__":
    main()
