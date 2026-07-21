import importlib.util
import os
import subprocess
import tempfile

os.environ.setdefault("MPLCONFIGDIR", "/tmp")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PSM_SEGMENTS = (3, 5)
PSM_RESULT_FILES = (
    ("3D scaling", "PSM2D.csv", "-"),
    ("2D stiffness", "PSM2D_stiffness.csv", ":"),
)
FEM_RESULT_FILES = (
    (3, "FEM_timoshenko4node.csv"),
    (5, "FEM_timoshenko6node.csv"),
    (8, "FEM_timoshenko9node.csv"),
)


def load_plot_styling():
    """Load the dissertation plot styling module.

    Uses the copy vendored in this repository. A checkout of the shared
    ``dissertation_plot_styling.py`` next to the repository takes precedence
    when present, so local edits to the shared file still apply.
    """
    import importlib.util
    from pathlib import Path

    shared = Path(__file__).resolve().parents[4] / "dissertation_plot_styling.py"
    vendored = Path(__file__).resolve().parents[1] / "plot_styling.py"
    style_path = shared if shared.is_file() else vendored
    spec = importlib.util.spec_from_file_location(
        "dissertation_plot_styling", style_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


style = load_plot_styling()
style.set_plot_style()


def import_data(file_name):
    path = os.path.join(SCRIPT_DIR, file_name)
    return pd.read_csv(path)


def print_runtimes():
    path = os.path.join(SCRIPT_DIR, "runtimes.csv")
    if not os.path.isfile(path):
        print("No runtimes.csv found. Run calculate_results_psm_fem.py first.")
        return

    runtimes = pd.read_csv(path)
    fem_segments = {n_segments for n_segments, _ in FEM_RESULT_FILES}
    psm_output_files = {file_name for _, file_name, _ in PSM_RESULT_FILES}
    is_plotted = (
        (
            (runtimes["solver"] == "PSM")
            & runtimes["segments"].isin(PSM_SEGMENTS)
            & runtimes["output_file"].isin(psm_output_files)
        )
        | ((runtimes["solver"] == "FEM") & runtimes["segments"].isin(fem_segments))
    )
    runtimes = runtimes[is_plotted]

    print("Computation runtimes from runtimes.csv:")
    print(
        runtimes.to_string(
            index=False,
            formatters={"runtime_seconds": lambda value: f"{value:.3f}"},
        )
    )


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


def plot_mattiasson_panel(ax):
    ax.imshow(render_cropped_pdf("Mattiasson.pdf"))
    ax.axis("off")


def plot_cantilever_response(ax, x_key, x_label, colors, x_scale=1.0):
    literature = import_data("Literature.csv")

    ax.plot(
        literature[x_key].to_numpy() * x_scale,
        literature["Load_param"],
        linestyle="-",
        color=colors["Black"],
        label="Mattiasson",
    )

    psm_colors = {3: colors["Orange"], 5: colors["Sky Blue"]}
    for stiffness_label, file_name, linestyle in PSM_RESULT_FILES:
        path = os.path.join(SCRIPT_DIR, file_name)
        if not os.path.isfile(path):
            print(f"No {file_name} found. Run calculate_results_psm_fem.py first.")
            continue

        psm_result = import_data(file_name)
        l_ratio = psm_result["L_ratio"].to_numpy()
        load_param = psm_result["Load_param"].to_numpy()
        x_data = psm_result[x_key].to_numpy() * x_scale

        for n_segments in PSM_SEGMENTS:
            is_l_ratio = l_ratio == n_segments
            dof = 12 * n_segments
            ax.plot(
                x_data[is_l_ratio],
                load_param[is_l_ratio],
                label=f"PSM {stiffness_label}, {n_segments} seg., DOF={dof}",
                color=psm_colors[n_segments],
                linestyle=linestyle,
            )

    fem_colors = (
        colors["Bluish Green"],
        colors["Vermillion"],
        colors["Blue"],
    )
    for color, (n_segments, file_name) in zip(fem_colors, FEM_RESULT_FILES):
        fem_result = import_data(file_name)
        dof = 6 * n_segments
        ax.plot(
            fem_result[x_key].to_numpy() * x_scale,
            fem_result["Load_param"],
            linestyle="--",
            color=color,
            label=f"FEM, {n_segments} seg., DOF={dof}",
        )

    ax.set_xlabel(x_label)
    ax.set_ylabel(r"$P L^2 (EI)^{-1}$ (-)")
    ax.grid(True)


def create_psm_vs_fem_cantilever_beam_result(style):
    colors = style.PALETTE

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11, 6),
        constrained_layout=True,
    )
    ax_mattiasson, ax_vertical = axes[0]
    ax_horizontal, ax_angle = axes[1]

    ax_vertical.set_ylim(0, 2.5)
    ax_vertical.set_xlim(0, 1.8)
    ax_horizontal.set_ylim(0, 2.5)
    ax_horizontal.set_xlim(0, 1.0)
    ax_angle.set_ylim(0, 2.5)
    ax_angle.set_xlim(0, 90)

    # ax_vertical.set_ylim(0, 10)
    # ax_vertical.set_xlim(0, 1.5)
    # ax_horizontal.set_ylim(0, 10)
    # ax_horizontal.set_xlim(0, 1.5)
    # ax_angle.set_ylim(0, 10)
    # ax_angle.set_xlim(0, 150)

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

    ax_vertical.legend(fontsize=8)
    output_path = os.path.join(SCRIPT_DIR, "psm_vs_fem_cantilever_beam_result.pdf")
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main():
    style = load_plot_styling()
    style.set_plot_style()
    print_runtimes()
    create_psm_vs_fem_cantilever_beam_result(style)


if __name__ == "__main__":
    main()
