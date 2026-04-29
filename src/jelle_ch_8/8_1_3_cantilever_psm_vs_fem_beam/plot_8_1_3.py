import importlib.util
import os
import subprocess
import sys
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

try:
    from .PSM_Cantilever3D import run_simulation
except ImportError:
    from PSM_Cantilever3D import run_simulation


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STYLE_PATH = "/home/jellepoland/ownCloud/phd/code/dissertation_plot_styling.py"
LOCAL_PSS_SRC = "/home/jellepoland/ownCloud/phd/code/Particle_System_Simulator/src"


def add_local_pss_path():
    if os.path.isdir(LOCAL_PSS_SRC) and LOCAL_PSS_SRC not in sys.path:
        sys.path.insert(0, LOCAL_PSS_SRC)


def load_plot_styling():
    spec = importlib.util.spec_from_file_location(
        "dissertation_plot_styling", STYLE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


style = load_plot_styling()
style.set_plot_style()


def import_data(file_name):
    path = os.path.join(SCRIPT_DIR, file_name)
    return pd.read_csv(path)


def render_cropped_pdf(pdf_name, dpi=300):
    pdf_path = os.path.join(SCRIPT_DIR, pdf_name)
    with tempfile.TemporaryDirectory() as tmp_dir:
        output_prefix = os.path.join(tmp_dir, "rendered_pdf")
        subprocess.run(
            [
                "pdftoppm",
                "-png",
                "-singlefile",
                "-r",
                str(dpi),
                pdf_path,
                output_prefix,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        image = Image.open(f"{output_prefix}.png").convert("RGBA")

    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    image_data = np.asarray(image, dtype=np.int16)
    background_data = np.asarray(background, dtype=np.int16)
    difference = Image.fromarray(
        np.abs(image_data - background_data).max(axis=2).astype(np.uint8)
    )
    bbox = difference.getbbox()
    if bbox is None:
        return np.asarray(image)

    pad = 12
    left = max(bbox[0] - pad, 0)
    upper = max(bbox[1] - pad, 0)
    right = min(bbox[2] + pad, image.size[0])
    lower = min(bbox[3] + pad, image.size[1])
    return np.asarray(image.crop((left, upper, right, lower)))


def create_psm_cantilever_beam_setup():
    add_local_pss_path()
    result = run_simulation(force_angle=90)
    output_paths = [
        os.path.join(SCRIPT_DIR, "psm_cantilever_beam_setup.pdf"),
        os.path.join(SCRIPT_DIR, "cantilever_psm.pdf"),
    ]
    plot_initial_and_deformed_cantilever(result, output_paths)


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
    ax.view_init(elev=17, azim=-58)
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
    plt.close(fig)


def plot_mattiasson_panel(ax):
    ax.imshow(render_cropped_pdf("Mattiasson.pdf"))
    ax.axis("off")


def plot_cantilever_response(ax, x_key, x_label, colors, x_scale=1.0):
    psm2d = import_data("PSM2D.csv")
    literature = import_data("Literature.csv")
    fem_timoshenko2 = import_data("FEM_timoshenko2node.csv")
    fem_timoshenko4 = import_data("FEM_timoshenko4node.csv")

    l_ratio = psm2d["L_ratio"].to_numpy()
    load_param = psm2d["Load_param"].to_numpy()
    x_data = psm2d[x_key].to_numpy() * x_scale
    l_ratios = np.unique(l_ratio)

    ax.plot(
        literature[x_key].to_numpy() * x_scale,
        literature["Load_param"],
        linestyle="-",
        color=colors["Black"],
        label="Mattiasson",
    )

    for color_index, l_ratio_index in enumerate([0, 2]):
        is_l_ratio = l_ratio == l_ratios[l_ratio_index]
        dof = int((l_ratios[l_ratio_index] * 4 + 4) * 3 - 12)
        ax.plot(
            x_data[is_l_ratio],
            load_param[is_l_ratio],
            label=f"PSM, DOF={dof}",
            color=[colors["Orange"], colors["Sky Blue"]][color_index],
        )

    ax.plot(
        fem_timoshenko2[x_key].to_numpy() * x_scale,
        fem_timoshenko2["Load_param"],
        linestyle="--",
        color=colors["Bluish Green"],
        label="FEM, DOF=6",
    )
    ax.plot(
        fem_timoshenko4[x_key].to_numpy() * x_scale,
        fem_timoshenko4["Load_param"],
        linestyle="--",
        color=colors["Vermillion"],
        label="FEM, DOF=18",
    )

    ax.set_xlabel(x_label)
    ax.set_ylabel(r"$P L^2 (EI)^{-1}$ (-)")
    ax.grid(True)


def create_psm_vs_fem_cantilever_beam_result(style):
    colors = style.PALETTE

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10, 7),
        constrained_layout=True,
    )
    ax_mattiasson, ax_vertical = axes[0]
    ax_horizontal, ax_angle = axes[1]

    ax_vertical.set_ylim(0, 2.5)
    ax_vertical.set_xlim(0, 0.5)
    ax_horizontal.set_ylim(0, 2.5)
    ax_horizontal.set_xlim(0, 0.2)
    ax_angle.set_ylim(0, 2.5)
    ax_angle.set_xlim(0, 45)

    plot_mattiasson_panel(ax_mattiasson)
    plot_cantilever_response(
        ax_horizontal,
        "Horizontal_disp",
        r"$u L^{-1}$ (-)",
        colors,
    )
    plot_cantilever_response(
        ax_vertical,
        "Vertical_disp",
        r"$w L^{-1}$ (-)",
        colors,
    )
    plot_cantilever_response(
        ax_angle,
        "Beam_angle",
        r"$\theta_0$ (deg)",
        colors,
        x_scale=180 / np.pi,
    )

    ax_vertical.legend()
    output_path = os.path.join(SCRIPT_DIR, "psm_vs_fem_cantilever_beam_result.pdf")
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main():
    style = load_plot_styling()
    style.set_plot_style()
    create_psm_cantilever_beam_setup()
    create_psm_vs_fem_cantilever_beam_result(style)


if __name__ == "__main__":
    main()
