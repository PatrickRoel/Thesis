"""
Plot the initial hanging-test PSM and FEM geometries side by side.

The script uses the saved pre-load initial states when they are available:

    processed_data/psm_results/load_case_1.npz  -> coords_initial
    processed_data/fem_results/initial.npz      -> coords_current

If those files are missing, it falls back to the structural geometry YAML files.
The PSM z-coordinate is flipped to the FEM hanging-test convention, where
positive z is downward. Both subplots then use an inverted z-axis, so the kite
is shown upside down in the hanging orientation.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.lines import Line2D


def load_plot_styling():
    import importlib.util

    style_path = "/home/jellepoland/ownCloud/phd/code/dissertation_plot_styling.py"
    spec = importlib.util.spec_from_file_location(
        "dissertation_plot_styling", style_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


style = load_plot_styling()
style.set_plot_style()


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

FIGSIZE = (9.0, 4.6)
VIEW_ELEVATION = 20
VIEW_AZIMUTH = -120
LINEWIDTH_WING = 1.4
LINEWIDTH_BRIDLE = 0.75
NODE_SIZE = 9
FIXED_NODE_SIZE = 48
FIXED_NODE_LABEL_SIZE = 7
AXIS_LABEL_SIZE = 8
TITLE_SIZE = 10
LEGEND_FONT_SIZE = 8

PSM_TITLE = "PSM initial state"
FEM_TITLE = "FEM initial state"

COLORS = {
    "leading edge": "#E69F00",
    "struts": "#0072B2",
    "trailing edge": "#009E73",
    "diagonals": "#CC79A7",
    "bridles": "0.45",
    "nodes": "0.20",
    "fixed": "#D55E00",
}

# Mirrors FIXED_NODES in Hanging_test_fem.py.
FEM_FIXED_NODES = [0, 129, 128, 127, 72, 81, 82, 115, 116, 106]
FEM_HIDDEN_NODES = {0, 129, 128, 127, 72, 81, 115, 106}

SHOW = False


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
RESULTS_DIR = SCRIPT_DIR / "results"
PROCESSED_DATA_DIR = SCRIPT_DIR / "processed_data"
FEM_RESULTS_DIR = PROCESSED_DATA_DIR / "fem_results"
PSM_RESULTS_DIR = PROCESSED_DATA_DIR / "psm_results"

FEM_GEOMETRY_PATH = DATA_DIR / "struc_geometry_hanging_test_fem.yaml"
PSM_GEOMETRY_PATH = DATA_DIR / "struc_geometry_hanging_test_psm.yaml"
FEM_INITIAL_PATH = FEM_RESULTS_DIR / "initial.npz"
PSM_INITIAL_PATH = PSM_RESULTS_DIR / "load_case_1.npz"

OUTPUT_PDF = RESULTS_DIR / "plot_initial_fem_psm.pdf"
OUTPUT_SVG = RESULTS_DIR / "plot_initial_fem_psm.svg"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_npz(path: Path):
    if not path.exists():
        return None
    return np.load(path, allow_pickle=True)


def coords_from_yaml_indexed_by_id(cfg: dict) -> np.ndarray:
    rows = []
    rows.extend(cfg.get("wing_particles", {}).get("data", []))
    rows.extend(cfg.get("bridle_particles", {}).get("data", []))

    max_id = max(int(row[0]) for row in rows)
    coords = np.full((max_id + 1, 3), np.nan, dtype=float)
    coords[0] = np.asarray(cfg.get("bridle_point_node", [0.0, 0.0, 0.0]), dtype=float)
    for row in rows:
        coords[int(row[0])] = [float(row[1]), float(row[2]), float(row[3])]
    return coords


def coords_from_psm_yaml_zero_based(cfg: dict) -> np.ndarray:
    rows = []
    rows.extend(cfg.get("wing_particles", {}).get("data", []))
    rows.extend(cfg.get("bridle_particles", {}).get("data", []))

    max_id = max(int(row[0]) for row in rows)
    coords = np.full((max_id, 3), np.nan, dtype=float)
    for row in rows:
        coords[int(row[0]) - 1] = [float(row[1]), float(row[2]), float(row[3])]
    return coords


def load_fem_initial_coords(fem_cfg: dict) -> np.ndarray:
    data = load_npz(FEM_INITIAL_PATH)
    if data is not None and "coords_current" in data.files:
        return np.asarray(data["coords_current"], dtype=float).reshape((-1, 3))
    print(f"[plot_initial_fem_psm] missing {FEM_INITIAL_PATH.name}; using FEM YAML")
    return coords_from_yaml_indexed_by_id(fem_cfg)


def load_psm_initial_coords(psm_cfg: dict) -> tuple[np.ndarray, list[int]]:
    data = load_npz(PSM_INITIAL_PATH)
    if data is not None and "coords_initial" in data.files:
        coords = np.asarray(data["coords_initial"], dtype=float).reshape((-1, 3))
        if "fixed_nodes" in data.files:
            fixed_nodes = [int(idx) for idx in np.asarray(data["fixed_nodes"]).ravel()]
        else:
            fixed_nodes = [
                int(idx) - 1 for idx in psm_cfg.get("fixed_point_indices", [])
            ]
        return coords, fixed_nodes

    print(f"[plot_initial_fem_psm] missing {PSM_INITIAL_PATH.name}; using PSM YAML")
    coords = coords_from_psm_yaml_zero_based(psm_cfg)
    fixed_nodes = [int(idx) - 1 for idx in psm_cfg.get("fixed_point_indices", [])]
    return coords, fixed_nodes


# ---------------------------------------------------------------------------
# Connectivity
# ---------------------------------------------------------------------------


def add_segment(
    connectivity: dict[str, list[tuple[int, int]]],
    group: str,
    id1: int,
    id2: int,
) -> None:
    connectivity.setdefault(group, []).append((int(id1), int(id2)))


def fem_connectivity_by_group(cfg: dict) -> dict[str, list[tuple[int, int]]]:
    connectivity: dict[str, list[tuple[int, int]]] = {}

    for row in cfg.get("strut_tubes", {}).get("data", []):
        name = str(row[0]).lower()
        group = "struts" if name.startswith("strut") else "leading edge"
        node_indices = row[6] if len(row) > 6 and isinstance(row[6], list) else row[1:3]
        for id1, id2 in zip(node_indices[:-1], node_indices[1:]):
            add_segment(connectivity, group, id1, id2)

    for row in cfg.get("leading_edge_tubes", {}).get("data", []):
        add_segment(connectivity, "leading edge", row[1], row[2])

    for row in cfg.get("bridle_connections", {}).get("data", []):
        ids = [int(value) for value in row[1:]]
        for id1, id2 in zip(ids[:-1], ids[1:]):
            add_segment(connectivity, "bridles", id1, id2)

    return connectivity


def psm_connectivity_by_group(cfg: dict) -> dict[str, list[tuple[int, int]]]:
    connectivity: dict[str, list[tuple[int, int]]] = {}

    for name, ci, cj in cfg.get("wing_connections", {}).get("data", []):
        name = str(name).lower()
        if name.startswith("le"):
            group = "leading edge"
        elif name.startswith("strut"):
            group = "struts"
        elif name.startswith("te"):
            group = "trailing edge"
        elif name.startswith("dia"):
            group = "diagonals"
        else:
            group = "wing"
        add_segment(connectivity, group, int(ci) - 1, int(cj) - 1)

    for row in cfg.get("bridle_connections", {}).get("data", []):
        ids = [int(value) - 1 for value in row[1:]]
        for id1, id2 in zip(ids[:-1], ids[1:]):
            add_segment(connectivity, "bridles", id1, id2)

    return connectivity


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------


def valid_points(coords: np.ndarray) -> np.ndarray:
    finite = np.isfinite(coords).all(axis=1)
    return coords[finite]


def hide_nodes(coords: np.ndarray, node_indices: set[int]) -> np.ndarray:
    coords = coords.copy()
    for idx in node_indices:
        if 0 <= idx < len(coords):
            coords[idx] = np.nan
    return coords


def set_equal_3d_limits(ax, coords: np.ndarray, margin_fraction: float = 0.06) -> None:
    pts = valid_points(coords)
    if len(pts) == 0:
        return

    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    center = 0.5 * (mins + maxs)
    half_range = 0.5 * float(np.max(maxs - mins))
    half_range *= 1.0 + margin_fraction
    if half_range == 0:
        half_range = 1.0

    ax.set_xlim(center[0] - half_range, center[0] + half_range)
    ax.set_ylim(center[1] - half_range, center[1] + half_range)
    ax.set_zlim(center[2] - half_range, center[2] + half_range)
    ax.set_box_aspect((1.0, 1.0, 1.0))


def segment_is_valid(coords: np.ndarray, id1: int, id2: int) -> bool:
    if id1 < 0 or id2 < 0 or id1 >= len(coords) or id2 >= len(coords):
        return False
    return bool(np.isfinite(coords[[id1, id2]]).all())


def plot_connectivity(
    ax,
    coords: np.ndarray,
    connectivity: dict[str, list[tuple[int, int]]],
) -> None:
    plot_order = ["leading edge", "struts", "trailing edge", "diagonals", "bridles"]
    for group in plot_order:
        segments = connectivity.get(group, [])
        if not segments:
            continue
        lw = LINEWIDTH_BRIDLE if group == "bridles" else LINEWIDTH_WING
        alpha = 0.72 if group == "bridles" else 0.95
        for id1, id2 in segments:
            if not segment_is_valid(coords, id1, id2):
                continue
            p1 = coords[id1]
            p2 = coords[id2]
            ax.plot(
                [p1[0], p2[0]],
                [p1[1], p2[1]],
                [p1[2], p2[2]],
                color=COLORS[group],
                lw=lw,
                alpha=alpha,
                zorder=2,
            )


def plot_nodes(ax, coords: np.ndarray, fixed_nodes: list[int], fixed_label_offset: int):
    pts = valid_points(coords)
    if len(pts):
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],
            s=NODE_SIZE,
            color=COLORS["nodes"],
            alpha=0.45,
            depthshade=False,
            zorder=3,
        )

    fixed = [
        idx
        for idx in fixed_nodes
        if 0 <= idx < len(coords) and np.isfinite(coords[idx]).all()
    ]
    if not fixed:
        return

    fixed_pts = coords[fixed]
    ax.scatter(
        fixed_pts[:, 0],
        fixed_pts[:, 1],
        fixed_pts[:, 2],
        s=FIXED_NODE_SIZE,
        color=COLORS["fixed"],
        marker="^",
        edgecolor="black",
        linewidth=0.35,
        depthshade=False,
        zorder=5,
    )

    for idx, coord in zip(fixed, fixed_pts):
        ax.text(
            coord[0],
            coord[1],
            coord[2],
            str(idx + fixed_label_offset),
            color=COLORS["fixed"],
            fontsize=FIXED_NODE_LABEL_SIZE,
            zorder=6,
        )


def clean_3d_axis(ax) -> None:
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        axis.pane.set_edgecolor((1.0, 1.0, 1.0, 0.0))
        axis._axinfo["grid"]["linewidth"] = 0

    ax.tick_params(axis="both", labelsize=7, pad=0)
    ax.set_xlabel("x [m]", fontsize=AXIS_LABEL_SIZE, labelpad=-2)
    ax.set_ylabel("y [m]", fontsize=AXIS_LABEL_SIZE, labelpad=-2)
    ax.set_zlabel("z [m]", fontsize=AXIS_LABEL_SIZE, labelpad=-2)
    ax.view_init(elev=VIEW_ELEVATION, azim=VIEW_AZIMUTH)
    ax.invert_zaxis()


def draw_model(
    ax,
    title: str,
    coords: np.ndarray,
    connectivity: dict[str, list[tuple[int, int]]],
    fixed_nodes: list[int],
    *,
    fixed_label_offset: int,
) -> None:
    plot_connectivity(ax, coords, connectivity)
    plot_nodes(ax, coords, fixed_nodes, fixed_label_offset=fixed_label_offset)
    set_equal_3d_limits(ax, coords)
    clean_3d_axis(ax)
    ax.set_title(title, fontsize=TITLE_SIZE)


def legend_handles() -> list[Line2D]:
    return [
        Line2D([0], [0], color=COLORS["leading edge"], lw=LINEWIDTH_WING, label="LE"),
        Line2D([0], [0], color=COLORS["struts"], lw=LINEWIDTH_WING, label="Struts"),
        Line2D([0], [0], color=COLORS["trailing edge"], lw=LINEWIDTH_WING, label="TE"),
        Line2D(
            [0], [0], color=COLORS["diagonals"], lw=LINEWIDTH_WING, label="Diagonals"
        ),
        Line2D([0], [0], color=COLORS["bridles"], lw=LINEWIDTH_BRIDLE, label="Bridles"),
        Line2D(
            [0],
            [0],
            marker="^",
            color="none",
            markerfacecolor=COLORS["fixed"],
            markeredgecolor="black",
            markersize=6,
            label="Fixed nodes",
        ),
    ]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(show: bool = SHOW) -> None:
    psm_cfg = load_yaml(PSM_GEOMETRY_PATH)
    fem_cfg = load_yaml(FEM_GEOMETRY_PATH)

    psm_coords, psm_fixed_nodes = load_psm_initial_coords(psm_cfg)
    fem_coords = load_fem_initial_coords(fem_cfg)

    # PSM uses negative z as the downward hanging direction. FEM uses positive z.
    psm_coords = psm_coords.copy()
    psm_coords[:, 2] *= -1.0
    fem_coords = hide_nodes(fem_coords, FEM_HIDDEN_NODES)

    fig = plt.figure(figsize=FIGSIZE)
    axes = [
        fig.add_subplot(1, 2, 1, projection="3d"),
        fig.add_subplot(1, 2, 2, projection="3d"),
    ]

    draw_model(
        axes[0],
        PSM_TITLE,
        psm_coords,
        psm_connectivity_by_group(psm_cfg),
        psm_fixed_nodes,
        fixed_label_offset=1,
    )
    draw_model(
        axes[1],
        FEM_TITLE,
        fem_coords,
        fem_connectivity_by_group(fem_cfg),
        FEM_FIXED_NODES,
        fixed_label_offset=0,
    )

    fig.legend(
        handles=legend_handles(),
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=LEGEND_FONT_SIZE,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 1])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PDF, bbox_inches="tight")
    fig.savefig(OUTPUT_SVG, bbox_inches="tight")
    print(f"[plot_initial_fem_psm] wrote {OUTPUT_PDF}")
    print(f"[plot_initial_fem_psm] wrote {OUTPUT_SVG}")

    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main(show="--show" in {arg.lower() for arg in sys.argv[1:]})
