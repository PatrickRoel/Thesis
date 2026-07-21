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

ASKITE_SRC = Path("/home/jellepoland/ownCloud/phd/code/ASKITE/src")
if ASKITE_SRC.exists():
    sys.path.insert(0, str(ASKITE_SRC))

try:
    from kitesim import read_struc_geometry_yaml_level_2
except ImportError:
    read_struc_geometry_yaml_level_2 = None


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


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

FIGSIZE = (9.0, 4.6)
VIEW_ELEVATION = 15
VIEW_AZIMUTH = -160
LINEWIDTH_WING = 0.7
LINEWIDTH_LE = 5.0 * LINEWIDTH_WING
LINEWIDTH_STRUT = 3.0 * LINEWIDTH_WING
LINEWIDTH_BRIDLE = 0.75
LINEWIDTH_PULLEY = LINEWIDTH_BRIDLE
LINEWIDTH_BAR = 1.8
NODE_SIZE = 0.5
PULLEY_NODE_SIZE = 9
FIXED_NODE_SIZE = 18
TITLE_SIZE = 10
LEGEND_FONT_SIZE = 8

PSM_TITLE = "PSM initial state"
PSM_UNRELAXED_TITLE = "PSM unrelaxed initial geometry"
FEM_TITLE = "FEM initial state"

COLORS = {
    "leading edge": "black",
    "struts": "black",
    "trailing edge": "#0072B2",
    "diagonals": "#0072B2",
    "wing": "#0072B2",
    "bridles": "0.45",
    "pulley lines": "red",
    "pulley nodes": "#0072B2",
    "nodes": "red",
    "bar": "#E377C2",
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
# PSM_GEOMETRY_PATH = DATA_DIR / "struc_geometry_hanging_test_psm.yaml"
PSM_GEOMETRY_PATH = DATA_DIR / "struc_geometry_hanging_test_psm_18_05_2026.yaml"
FEM_INITIAL_PATH = FEM_RESULTS_DIR / "initial.npz"
PSM_INITIAL_PATH = PSM_RESULTS_DIR / "load_case_1.npz"

OUTPUT_PDF = RESULTS_DIR / "plot_initial_fem_psm.pdf"
OUTPUT_SVG = RESULTS_DIR / "plot_initial_fem_psm.svg"
OUTPUT_UNRELAXED_PDF = RESULTS_DIR / "plot_initial_fem_psm_unrelaxed.pdf"
OUTPUT_UNRELAXED_SVG = RESULTS_DIR / "plot_initial_fem_psm_unrelaxed.svg"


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


_FEM_LEVEL2_CACHE = None


def load_fem_level2_data(fem_cfg: dict):
    global _FEM_LEVEL2_CACHE
    if _FEM_LEVEL2_CACHE is None and read_struc_geometry_yaml_level_2 is not None:
        _FEM_LEVEL2_CACHE = read_struc_geometry_yaml_level_2.main(fem_cfg)
    return _FEM_LEVEL2_CACHE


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
    level2_data = load_fem_level2_data(fem_cfg)
    if level2_data is not None:
        print(
            f"[plot_initial_fem_psm] missing {FEM_INITIAL_PATH.name}; "
            "using generated FEM level-2 coordinates"
        )
        return np.asarray(level2_data[0], dtype=float).reshape((-1, 3))
    print(f"[plot_initial_fem_psm] missing {FEM_INITIAL_PATH.name}; using FEM YAML")
    return coords_from_yaml_indexed_by_id(fem_cfg)


def psm_fixed_nodes_from_data_or_yaml(psm_cfg: dict, data) -> list[int]:
    if data is not None and "fixed_nodes" in data.files:
        return [int(idx) for idx in np.asarray(data["fixed_nodes"]).ravel()]
    return [int(idx) - 1 for idx in psm_cfg.get("fixed_point_indices", [])]


def load_psm_initial_coords(psm_cfg: dict) -> tuple[np.ndarray, list[int]]:
    data = load_npz(PSM_INITIAL_PATH)
    if data is not None and "coords_initial" in data.files:
        coords = np.asarray(data["coords_initial"], dtype=float).reshape((-1, 3))
        return coords, psm_fixed_nodes_from_data_or_yaml(psm_cfg, data)

    print(f"[plot_initial_fem_psm] missing {PSM_INITIAL_PATH.name}; using PSM YAML")
    coords = coords_from_psm_yaml_zero_based(psm_cfg)
    return coords, psm_fixed_nodes_from_data_or_yaml(psm_cfg, data)


def load_psm_unrelaxed_coords(psm_cfg: dict) -> tuple[np.ndarray, list[int]]:
    data = load_npz(PSM_INITIAL_PATH)
    if data is not None and "coords_unrelaxed" in data.files:
        coords = np.asarray(data["coords_unrelaxed"], dtype=float).reshape((-1, 3))
        return coords, psm_fixed_nodes_from_data_or_yaml(psm_cfg, data)

    print(
        f"[plot_initial_fem_psm] missing coords_unrelaxed in "
        f"{PSM_INITIAL_PATH.name}; using PSM YAML"
    )
    coords = coords_from_psm_yaml_zero_based(psm_cfg)
    return coords, psm_fixed_nodes_from_data_or_yaml(psm_cfg, data)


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


def add_pulley_features(
    connectivity: dict[str, list[tuple[int, int]]],
    bridle_connection_rows: list,
    *,
    index_offset: int,
) -> None:
    for row in bridle_connection_rows:
        if len(row) != 4:
            continue
        ci, cj, ck = (int(value) + index_offset for value in row[1:])
        add_segment(connectivity, "pulley lines", ci, cj)
        add_segment(connectivity, "pulley lines", cj, ck)
        connectivity.setdefault("__pulley_nodes__", []).append((cj, cj))


def normalized_pair(id1: int, id2: int) -> tuple[int, int]:
    id1 = int(id1)
    id2 = int(id2)
    return (id1, id2) if id1 <= id2 else (id2, id1)


def fem_connectivity_by_group_from_yaml(cfg: dict) -> dict[str, list[tuple[int, int]]]:
    connectivity: dict[str, list[tuple[int, int]]] = {}

    for row in cfg.get("strut_tubes", {}).get("data", []):
        name = str(row[0]).lower()
        group = "struts" if name.startswith("strut") else "leading edge"
        node_indices = row[6] if len(row) > 6 and isinstance(row[6], list) else row[1:3]
        for id1, id2 in zip(node_indices[:-1], node_indices[1:]):
            add_segment(connectivity, group, id1, id2)

    for row in cfg.get("leading_edge_tubes", {}).get("data", []):
        add_segment(connectivity, "leading edge", row[1], row[2])

    wing_rows = cfg.get("wing_particles", {}).get("data", [])
    wing_pairs = [
        (int(le_row[0]), int(te_row[0]))
        for le_row, te_row in zip(wing_rows[0::2], wing_rows[1::2])
    ]
    for (_, te1), (_, te2) in zip(wing_pairs[:-1], wing_pairs[1:]):
        add_segment(connectivity, "trailing edge", te1, te2)
    for (le1, te1), (le2, te2) in zip(wing_pairs[:-1], wing_pairs[1:]):
        add_segment(connectivity, "diagonals", le1, te2)
        add_segment(connectivity, "diagonals", te1, le2)

    for row in cfg.get("bridle_connections", {}).get("data", []):
        ids = [int(value) for value in row[1:]]
        for id1, id2 in zip(ids[:-1], ids[1:]):
            add_segment(connectivity, "bridles", id1, id2)
    add_pulley_features(
        connectivity, cfg.get("bridle_connections", {}).get("data", []), index_offset=0
    )

    return connectivity


def fem_connectivity_by_group(cfg: dict) -> dict[str, list[tuple[int, int]]]:
    level2_data = load_fem_level2_data(cfg)
    if level2_data is None:
        return fem_connectivity_by_group_from_yaml(cfg)

    strut_sections = level2_data[8]
    kite_connectivity_arr = level2_data[10]
    bridle_connectivity_arr = level2_data[11]
    n_wing_connections = len(kite_connectivity_arr) - len(bridle_connectivity_arr)

    leading_edge_pairs: set[tuple[int, int]] = set()
    strut_pairs: set[tuple[int, int]] = set()

    for row, section in zip(cfg.get("strut_tubes", {}).get("data", []), strut_sections):
        name = str(row[0]).lower()
        pair_set = strut_pairs if name.startswith("strut") else leading_edge_pairs
        for id1, id2 in zip(section[:-1], section[1:]):
            pair_set.add(normalized_pair(id1, id2))

    for row in cfg.get("leading_edge_tubes", {}).get("data", []):
        leading_edge_pairs.add(normalized_pair(row[1], row[2]))

    connectivity: dict[str, list[tuple[int, int]]] = {}

    for id1, id2 in kite_connectivity_arr[:n_wing_connections]:
        pair = normalized_pair(id1, id2)
        if pair in leading_edge_pairs:
            group = "leading edge"
        elif pair in strut_pairs:
            group = "struts"
        else:
            group = "wing"
        add_segment(connectivity, group, int(id1), int(id2))

    for id1, id2 in bridle_connectivity_arr:
        add_segment(connectivity, "bridles", int(id1), int(id2))
    add_pulley_features(
        connectivity, cfg.get("bridle_connections", {}).get("data", []), index_offset=0
    )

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
    add_pulley_features(
        connectivity, cfg.get("bridle_connections", {}).get("data", []), index_offset=-1
    )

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
    plot_order = [
        "trailing edge",
        "diagonals",
        "wing",
        "bridles",
        "pulley lines",
        "struts",
        "leading edge",
    ]
    plot_order.extend(
        group
        for group in connectivity
        if group not in plot_order and not group.startswith("__")
    )
    for group in plot_order:
        segments = connectivity.get(group, [])
        if not segments:
            continue
        if group == "bridles":
            lw = LINEWIDTH_BRIDLE
        elif group == "pulley lines":
            lw = LINEWIDTH_PULLEY
        elif group == "leading edge":
            lw = LINEWIDTH_LE
        elif group == "struts":
            lw = LINEWIDTH_STRUT
        else:
            lw = LINEWIDTH_WING
        alpha = 1 if group == "bridles" else 1
        for id1, id2 in segments:
            if not segment_is_valid(coords, id1, id2):
                continue
            p1 = coords[id1]
            p2 = coords[id2]
            ax.plot(
                [p1[0], p2[0]],
                [p1[1], p2[1]],
                [p1[2], p2[2]],
                color=COLORS.get(group, COLORS["wing"]),
                lw=lw,
                alpha=alpha,
                zorder=2,
            )


def pulley_node_indices(connectivity: dict[str, list[tuple[int, int]]]) -> list[int]:
    return sorted({idx for idx, _ in connectivity.get("__pulley_nodes__", [])})


def plot_nodes(
    ax,
    coords: np.ndarray,
    fixed_nodes: list[int],
    pulley_nodes: list[int],
):
    pts = valid_points(coords)
    if len(pts):
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],
            s=NODE_SIZE,
            color=COLORS["nodes"],
            alpha=1,
            depthshade=False,
            zorder=3,
        )

    pulley = [
        idx
        for idx in pulley_nodes
        if 0 <= idx < len(coords) and np.isfinite(coords[idx]).all()
    ]
    if pulley:
        pulley_pts = coords[pulley]
        ax.scatter(
            pulley_pts[:, 0],
            pulley_pts[:, 1],
            pulley_pts[:, 2],
            s=PULLEY_NODE_SIZE,
            color=COLORS["pulley nodes"],
            depthshade=False,
            zorder=12,
        )

    fixed = [
        idx
        for idx in fixed_nodes
        if 0 <= idx < len(coords) and np.isfinite(coords[idx]).all()
    ]
    if not fixed:
        return

    fixed_pts = coords[fixed]
    if len(fixed_pts) >= 2:
        fixed_pts = fixed_pts[np.argsort(fixed_pts[:, 1])]
        ax.plot(
            fixed_pts[:, 0],
            fixed_pts[:, 1],
            fixed_pts[:, 2],
            color=COLORS["bar"],
            lw=LINEWIDTH_BAR,
            zorder=20,
        )
        bar_endpoints = fixed_pts[[0, -1]]
        ax.scatter(
            bar_endpoints[:, 0],
            bar_endpoints[:, 1],
            bar_endpoints[:, 2],
            s=FIXED_NODE_SIZE,
            color="black",
            depthshade=False,
            zorder=30,
        )


def clean_3d_axis(ax) -> None:
    ax.computed_zorder = False
    ax.grid(False)
    ax.set_axis_off()
    ax.view_init(elev=VIEW_ELEVATION, azim=VIEW_AZIMUTH)
    ax.invert_zaxis()


def draw_model(
    ax,
    title: str,
    coords: np.ndarray,
    connectivity: dict[str, list[tuple[int, int]]],
    fixed_nodes: list[int],
) -> None:
    plot_connectivity(ax, coords, connectivity)
    plot_nodes(ax, coords, fixed_nodes, pulley_node_indices(connectivity))
    set_equal_3d_limits(ax, coords)
    clean_3d_axis(ax)
    ax.set_title(title, fontsize=TITLE_SIZE)


def legend_handles() -> list[Line2D]:
    return [
        Line2D([0], [0], color=COLORS["leading edge"], lw=LINEWIDTH_LE, label="LE"),
        Line2D([0], [0], color=COLORS["struts"], lw=LINEWIDTH_STRUT, label="Struts"),
        Line2D(
            [0], [0], color=COLORS["wing"], lw=LINEWIDTH_WING, label="Wing elements"
        ),
        Line2D(
            [0],
            [0],
            color=COLORS["bridles"],
            lw=LINEWIDTH_BRIDLE,
            label="Bridle elements",
        ),
        Line2D(
            [0],
            [0],
            color=COLORS["pulley lines"],
            lw=LINEWIDTH_PULLEY,
            label="Pulley lines",
        ),
        Line2D([0], [0], color=COLORS["bar"], lw=LINEWIDTH_BAR, label="bar"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLORS["nodes"],
            markeredgecolor=COLORS["nodes"],
            markersize=4,
            label="Particles",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLORS["pulley nodes"],
            markeredgecolor=COLORS["pulley nodes"],
            markersize=5,
            label="Pulley nodes",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="black",
            markeredgecolor="black",
            markersize=5,
            label="Fixed particles",
        ),
    ]


def psm_coords_to_fem_z_convention(coords: np.ndarray) -> np.ndarray:
    coords = coords.copy()
    coords[:, 2] *= -1.0
    return coords


def save_comparison_figure(
    *,
    psm_title: str,
    fem_title: str,
    psm_coords: np.ndarray,
    fem_coords: np.ndarray,
    psm_connectivity: dict[str, list[tuple[int, int]]],
    fem_connectivity: dict[str, list[tuple[int, int]]],
    psm_fixed_nodes: list[int],
    fem_fixed_nodes: list[int],
    output_pdf: Path,
    output_svg: Path,
    show: bool,
) -> None:
    fig = plt.figure(figsize=FIGSIZE)
    axes = [
        fig.add_subplot(1, 2, 1, projection="3d"),
        fig.add_subplot(1, 2, 2, projection="3d"),
    ]

    draw_model(
        axes[0],
        psm_title,
        psm_coords,
        psm_connectivity,
        psm_fixed_nodes,
    )
    draw_model(
        axes[1],
        fem_title,
        fem_coords,
        fem_connectivity,
        fem_fixed_nodes,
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
    fig.savefig(output_pdf, bbox_inches="tight")
    fig.savefig(output_svg, bbox_inches="tight")
    print(f"[plot_initial_fem_psm] wrote {output_pdf}")
    print(f"[plot_initial_fem_psm] wrote {output_svg}")

    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(show: bool = SHOW) -> None:
    psm_cfg = load_yaml(PSM_GEOMETRY_PATH)
    fem_cfg = load_yaml(FEM_GEOMETRY_PATH)

    psm_coords, psm_fixed_nodes = load_psm_initial_coords(psm_cfg)
    psm_unrelaxed_coords, psm_unrelaxed_fixed_nodes = load_psm_unrelaxed_coords(psm_cfg)
    fem_coords = load_fem_initial_coords(fem_cfg)

    # PSM uses negative z as the downward hanging direction. FEM uses positive z.
    psm_coords = psm_coords_to_fem_z_convention(psm_coords)
    psm_unrelaxed_coords = psm_coords_to_fem_z_convention(psm_unrelaxed_coords)
    fem_coords = hide_nodes(fem_coords, FEM_HIDDEN_NODES)

    psm_connectivity = psm_connectivity_by_group(psm_cfg)
    fem_connectivity = fem_connectivity_by_group(fem_cfg)

    save_comparison_figure(
        psm_title=PSM_TITLE,
        fem_title=FEM_TITLE,
        psm_coords=psm_coords,
        fem_coords=fem_coords,
        psm_connectivity=psm_connectivity,
        fem_connectivity=fem_connectivity,
        psm_fixed_nodes=psm_fixed_nodes,
        fem_fixed_nodes=FEM_FIXED_NODES,
        output_pdf=OUTPUT_PDF,
        output_svg=OUTPUT_SVG,
        show=show,
    )
    save_comparison_figure(
        psm_title=PSM_UNRELAXED_TITLE,
        fem_title=FEM_TITLE,
        psm_coords=psm_unrelaxed_coords,
        fem_coords=fem_coords,
        psm_connectivity=psm_connectivity,
        fem_connectivity=fem_connectivity,
        psm_fixed_nodes=psm_unrelaxed_fixed_nodes,
        fem_fixed_nodes=FEM_FIXED_NODES,
        output_pdf=OUTPUT_UNRELAXED_PDF,
        output_svg=OUTPUT_UNRELAXED_SVG,
        show=show,
    )


if __name__ == "__main__":
    main(show="--show" in {arg.lower() for arg in sys.argv[1:]})
