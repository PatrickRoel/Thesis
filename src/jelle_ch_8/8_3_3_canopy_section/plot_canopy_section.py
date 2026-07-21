from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

LOCAL_KITE_FEM_SRC = Path("/home/jellepoland/ownCloud/phd/code/kite_fem/src")
if LOCAL_KITE_FEM_SRC.exists() and str(LOCAL_KITE_FEM_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_KITE_FEM_SRC))

from kite_fem.FEMStructure import FEM_structure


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


SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_PDF = SCRIPT_DIR / "canopy_section.pdf"
OUTPUT_SVG = SCRIPT_DIR / "canopy_section.svg"
OUTPUT_WITH_BRIDLES_PDF = SCRIPT_DIR / "canopy_section_with_bridles.pdf"
OUTPUT_WITH_BRIDLES_SVG = SCRIPT_DIR / "canopy_section_with_bridles.svg"

FIGSIZE = (9.0, 4.4)
VIEW_ELEVATION = 38
VIEW_AZIMUTH = -135
LINEWIDTH_CANOPY = 0.9
LINEWIDTH_BEAM = 2.8
LINEWIDTH_BRIDLE = 0.8
LINEWIDTH_FORCE = 0.9
NODE_SIZE = 7
FORCE_VECTOR_LENGTH = 0.45
TITLE_SIZE = 10
LEGEND_FONT_SIZE = 8

COLORS = {
    "canopy": "#0072B2",
    "beam": "black",
    "bridle": "0.45",
    "nodes": "red",
    "force": "#E377C2",
}

SHOW = False


chord = 2.63  # m
span_total = 11.302
span = span_total / 8  # m
nodes_per_beam = 6
n_wing_nodes = nodes_per_beam**2
nodes = n_wing_nodes + 3
elements_per_beam = nodes_per_beam - 1

initial_conditions = []

# canopy discretisation
for i in range(nodes_per_beam):
    for j in range(nodes_per_beam):
        initial_conditions.append(
            [
                [j * chord / (nodes_per_beam - 1), i * span / (nodes_per_beam - 1), 0],
                [0, 0, 0],
                1,
                False,
            ]
        )

# fixed coord
initial_conditions.append([[chord / 2, span / 2, -5], [0, 0, 0], 1, True])

# leading edge bridle points
x_bridle = chord / 2 / 5 * 1
y_bridle = span / 2 / 5 * 1

initial_conditions.append([[x_bridle, y_bridle, -1], [0, 0, 0], 1, False])
initial_conditions.append([[x_bridle, span - y_bridle, -1], [0, 0, 0], 1, False])


# springs canopy
n1s_canopy_x = []
n2s_canopy_x = []
n1s_beam_x = []
n2s_beam_x = []
n1s_canopy_y = []
n2s_canopy_y = []
n1s_beam_y = []
n2s_beam_y = []
n1s_tether = []
n2s_tether = []

# Create connectivity for each node to its right and upper neighbor.
for i in range(nodes_per_beam):
    for j in range(nodes_per_beam):
        idx = j * nodes_per_beam + i
        # Connect to right neighbor
        if i < nodes_per_beam - 1:
            right_idx = j * nodes_per_beam + (i + 1)
            if j == 0 or j == nodes_per_beam - 1:
                n1s_beam_x.append(idx)
                n2s_beam_x.append(right_idx)
            else:
                n1s_canopy_x.append(idx)
                n2s_canopy_x.append(right_idx)
        # Connect to upper neighbor
        if j < nodes_per_beam - 1:
            up_idx = (j + 1) * nodes_per_beam + i
            if i == 0:
                n1s_beam_y.append(idx)
                n2s_beam_y.append(up_idx)
            else:
                n1s_canopy_y.append(idx)
                n2s_canopy_y.append(up_idx)
        # connect to bridle nodes
        if j == 0 and (i == 0 or i == 1):
            n1s_tether.append(nodes - 2)
            n2s_tether.append(idx)
        if j == nodes_per_beam - 1 and (i == 0 or i == 1):
            n1s_tether.append(nodes - 1)
            n2s_tether.append(idx)
        # connect to fixed node
        if (j == 0 or j == nodes_per_beam - 1) and i == nodes_per_beam - 1:
            n1s_tether.append(nodes - 3)
            n2s_tether.append(idx)

# bridle nodes to fixed node
n1s_tether.append(nodes - 2)
n2s_tether.append(nodes - 3)
n1s_tether.append(nodes - 1)
n2s_tether.append(nodes - 3)

spring_matrix = []
beam_matrix = []

# springs canopy
l0_x = chord / elements_per_beam * 1.0
l0_y = span / elements_per_beam * 1.0
k = 50000
c = 0
for n1, n2 in zip(n1s_canopy_x, n2s_canopy_x):
    spring_matrix.append([n1, n2, k, c, l0_x, "noncompressive"])
for n1, n2 in zip(n1s_canopy_y, n2s_canopy_y):
    spring_matrix.append([n1, n2, k, c, l0_y, "noncompressive"])

# springs to fixed node
l0 = 0
k = 50000
for n1, n2 in zip(n1s_tether, n2s_tether):
    spring_matrix.append([n1, n2, k, c, 0, "noncompressive"])

# beam
d = 0.18
p = 0.3
for n1, n2 in zip(n1s_beam_x, n2s_beam_x):
    beam_matrix.append([n1, n2, p, d, chord / nodes_per_beam])
for n1, n2 in zip(n1s_beam_y, n2s_beam_y):
    beam_matrix.append([n1, n2, p, d, span / nodes_per_beam])

canopy = FEM_structure(
    initial_conditions=initial_conditions,
    spring_matrix=spring_matrix,
    beam_matrix=beam_matrix,
)

# Set lengths of noncompressive bridle/tether springs.
coords_init = canopy.coords_init
for i in range(len(n1s_tether)):
    l0 = canopy.spring_elements[-(i + 1)].unit_vector(coords_init)[1]
    canopy.spring_elements[-(i + 1)].l0 = l0


def create_uniform_load(nodes_per_beam, chord, span, total_force):
    nodes = nodes_per_beam**2 + 3
    fe = np.zeros(nodes * 6)
    sigma = 0.3 * chord

    for j in range(nodes_per_beam):
        for i in range(nodes_per_beam):
            idx = j * nodes_per_beam + i
            x = i * chord / (nodes_per_beam - 1)
            y = j * span / (nodes_per_beam - 1)
            weight_x = np.exp(-0.5 * ((x - 0.35 * chord) / sigma) ** 2) + 0.3

            y_centered = (y - span / 2) / (span / 2)
            angle = y_centered * (np.pi / 4)

            fe_z = weight_x * np.cos(angle)
            fe_y = weight_x * np.sin(angle)

            fe[idx * 6 + 2] = fe_z
            fe[idx * 6 + 1] = fe_y

    total_weight = np.sum(fe[2::6])
    if total_weight > 0:
        scale = -total_force / total_weight
        fe[2::6] *= scale
        fe[1::6] *= scale
    return -fe


def coords_as_matrix(coords: np.ndarray) -> np.ndarray:
    return np.asarray(coords, dtype=float).reshape((-1, 3))


def wing_coords(coords: np.ndarray) -> np.ndarray:
    return coords_as_matrix(coords)[:n_wing_nodes]


def valid_points(coords: np.ndarray) -> np.ndarray:
    finite = np.isfinite(coords).all(axis=1)
    return coords[finite]


def plot_segments(
    ax,
    coords: np.ndarray,
    segments: list[tuple[int, int]],
    *,
    color: str,
    linewidth: float,
    zorder: int,
    wing_nodes_only: bool = True,
) -> None:
    for id1, id2 in segments:
        if id1 < 0 or id2 < 0 or id1 >= len(coords) or id2 >= len(coords):
            continue
        if wing_nodes_only and (id1 >= n_wing_nodes or id2 >= n_wing_nodes):
            continue
        p1 = coords[id1]
        p2 = coords[id2]
        if not np.isfinite([*p1, *p2]).all():
            continue
        ax.plot(
            [p1[0], p2[0]],
            [p1[1], p2[1]],
            [p1[2], p2[2]],
            color=color,
            lw=linewidth,
            zorder=zorder,
        )


def coords_for_limits(coords: np.ndarray, include_bridles: bool) -> np.ndarray:
    coords = coords_as_matrix(coords)
    if include_bridles:
        return coords
    return wing_coords(coords)


def set_equal_3d_limits(
    ax,
    coords_collection: list[np.ndarray],
    *,
    include_bridles: bool = False,
) -> None:
    pts = np.vstack(
        [
            valid_points(coords_for_limits(coords, include_bridles))
            for coords in coords_collection
        ]
    )
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    center = 0.5 * (mins + maxs)
    half_range = 0.5 * float(np.max(maxs - mins)) * 1.08
    if half_range == 0:
        half_range = 1.0

    ax.set_xlim(center[0] - half_range, center[0] + half_range)
    ax.set_ylim(center[1] - half_range, center[1] + half_range)
    ax.set_zlim(center[2] - half_range, center[2] + half_range)
    ax.set_box_aspect((1.0, 1.0, 1.0))


def clean_3d_axis(ax) -> None:
    ax.computed_zorder = False
    ax.grid(False)
    ax.set_axis_off()
    ax.view_init(elev=VIEW_ELEVATION, azim=VIEW_AZIMUTH)


def plot_force_vectors(ax, coords: np.ndarray, fe: np.ndarray) -> None:
    coords = coords_as_matrix(coords)
    forces = np.asarray(fe, dtype=float).reshape((-1, 6))[:n_wing_nodes, :3]
    magnitudes = np.linalg.norm(forces, axis=1)
    max_magnitude = float(np.max(magnitudes)) if len(magnitudes) else 0.0
    if max_magnitude <= 0.0:
        return

    scale = FORCE_VECTOR_LENGTH / max_magnitude
    for point, force, magnitude in zip(coords[:n_wing_nodes], forces, magnitudes):
        if magnitude <= 0.0:
            continue
        vector = force * scale
        ax.quiver(
            point[0],
            point[1],
            point[2],
            vector[0],
            vector[1],
            vector[2],
            color=COLORS["force"],
            linewidth=LINEWIDTH_FORCE,
            arrow_length_ratio=0.28,
            normalize=False,
            zorder=5,
        )


def draw_canopy_section(
    ax,
    title: str,
    coords: np.ndarray,
    shared_limit_coords: list[np.ndarray],
    fe: np.ndarray | None = None,
    include_bridles: bool = False,
) -> None:
    coords = coords_as_matrix(coords)
    canopy_segments = list(zip(n1s_canopy_x, n2s_canopy_x)) + list(
        zip(n1s_canopy_y, n2s_canopy_y)
    )
    beam_segments = list(zip(n1s_beam_x, n2s_beam_x)) + list(
        zip(n1s_beam_y, n2s_beam_y)
    )
    bridle_segments = list(zip(n1s_tether, n2s_tether))

    plot_segments(
        ax,
        coords,
        canopy_segments,
        color=COLORS["canopy"],
        linewidth=LINEWIDTH_CANOPY,
        zorder=2,
    )
    if include_bridles:
        plot_segments(
            ax,
            coords,
            bridle_segments,
            color=COLORS["bridle"],
            linewidth=LINEWIDTH_BRIDLE,
            zorder=1,
            wing_nodes_only=False,
        )
    plot_segments(
        ax,
        coords,
        beam_segments,
        color=COLORS["beam"],
        linewidth=LINEWIDTH_BEAM,
        zorder=3,
    )

    pts = coords if include_bridles else wing_coords(coords)
    ax.scatter(
        pts[:, 0],
        pts[:, 1],
        pts[:, 2],
        s=NODE_SIZE,
        color=COLORS["nodes"],
        depthshade=False,
        zorder=4,
    )
    if fe is not None:
        plot_force_vectors(ax, coords, fe)

    set_equal_3d_limits(ax, shared_limit_coords, include_bridles=include_bridles)
    clean_3d_axis(ax)
    ax.set_title(title, fontsize=TITLE_SIZE)


def legend_handles(*, include_bridles: bool = False) -> list[Line2D]:
    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS["beam"],
            lw=LINEWIDTH_BEAM,
            label="Inflatable beams",
        ),
        Line2D(
            [0],
            [0],
            color=COLORS["canopy"],
            lw=LINEWIDTH_CANOPY,
            label="Canopy lines",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLORS["nodes"],
            markeredgecolor=COLORS["nodes"],
            markersize=4,
            label="Nodes" if include_bridles else "Canopy nodes",
        ),
        Line2D([0], [0], color=COLORS["force"], lw=LINEWIDTH_FORCE, label="Forces"),
    ]
    if include_bridles:
        handles.insert(
            2,
            Line2D(
                [0],
                [0],
                color=COLORS["bridle"],
                lw=LINEWIDTH_BRIDLE,
                label="Bridles",
            ),
        )
    return handles


def save_canopy_section_figure(
    *,
    output_pdf: Path,
    output_svg: Path,
    initial_coords: np.ndarray,
    converged_coords: np.ndarray,
    fe: np.ndarray,
    include_bridles: bool = False,
) -> Figure:
    fig = plt.figure(figsize=FIGSIZE)
    axes = [
        fig.add_subplot(1, 2, 1, projection="3d"),
        fig.add_subplot(1, 2, 2, projection="3d"),
    ]
    shared_limit_coords = [initial_coords, converged_coords]

    draw_canopy_section(
        axes[0],
        "Initial configuration",
        initial_coords,
        shared_limit_coords,
        include_bridles=include_bridles,
    )
    draw_canopy_section(
        axes[1],
        "Converged configuration",
        converged_coords,
        shared_limit_coords,
        fe=fe,
        include_bridles=include_bridles,
    )

    fig.legend(
        handles=legend_handles(include_bridles=include_bridles),
        loc="lower center",
        ncol=5 if include_bridles else 4,
        frameon=False,
        fontsize=LEGEND_FONT_SIZE,
    )
    fig.tight_layout(rect=[0, 0.08, 1, 1])

    fig.savefig(output_pdf, bbox_inches="tight")
    fig.savefig(output_svg, bbox_inches="tight")
    print(f"[plot_canopy_section] wrote {output_pdf}")
    print(f"[plot_canopy_section] wrote {output_svg}")
    return fig


def main(show: bool = SHOW) -> None:
    total_force = 350  # N
    fe = create_uniform_load(nodes_per_beam, chord, span, total_force)
    print(f"[plot_canopy_section] applied vertical load: {np.sum(fe[2::6]):.3f} N")

    initial_coords = canopy.coords_current.copy()
    converged, _ = canopy.solve(
        fe=fe,
        max_iterations=3000,
        I_stiffness=15,
        tolerance=0.01,
        relax_init=0.25,
        step_limit=0.1,
        print_info=False,
    )
    converged_coords = canopy.coords_current.copy()
    if not converged:
        print("[plot_canopy_section] warning: FEM solve did not meet convergence tolerance")

    figs = [
        save_canopy_section_figure(
            output_pdf=OUTPUT_PDF,
            output_svg=OUTPUT_SVG,
            initial_coords=initial_coords,
            converged_coords=converged_coords,
            fe=fe,
        ),
        save_canopy_section_figure(
            output_pdf=OUTPUT_WITH_BRIDLES_PDF,
            output_svg=OUTPUT_WITH_BRIDLES_SVG,
            initial_coords=initial_coords,
            converged_coords=converged_coords,
            fe=fe,
            include_bridles=True,
        ),
    ]

    for beam in canopy.beam_elements:
        if beam.collapsed:
            print("[plot_canopy_section] a beam has collapsed")
            break

    if show:
        plt.show()
    for fig in figs:
        plt.close(fig)


if __name__ == "__main__":
    main(show="--show" in {arg.lower() for arg in sys.argv[1:]})
