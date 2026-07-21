"""
Create the chapter 8.5.2 hanging-test comparison plot.

The figure follows the alignment logic from ``Hanging_test_comparison/compare.py``:
photogrammetry traces are shifted to a symmetry-plane leading-edge origin,
rotated to the FEM frame, symmetrised, and then plotted in top, side, and
front views. FEM results are plotted in red and converged PSS results in blue.

Output:
    results/plot_8_5_2.pdf
    results/plot_8_5_2.svg
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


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

LOAD_CASES = [6, 9, 10]
PSS_CASE_BY_FEM_CASE = {6: 1, 9: 2, 10: 3}

FEM_ORIGIN_NODE = 29
FEM_ALIGNMENT_TE_NODE = 26
PSS_ORIGIN_LE_NODES = (8, 10)  # zero-based central leading-edge pair

MEASUREMENT_COLOR = "black"
DESIGN_COLOR = "0.45"
FEM_COLOR = "#D62728"
PSS_COLOR = "#1F77B4"

MEASUREMENT_LW = 1.6
DESIGN_LW = 1.6
MODEL_LW = 1.6

VIEWS = ["top", "side", "front"]
VIEW_TITLES = ["Top view", "Side view", "Front view"]

# Fixed axis limits matching compare.py
# top/front: y-physical spans -4.75..4.75 (9.5 units) on x-axis
# side:      x-physical spans -0.25..3.0  (3.25 units) on x-axis
# all views: z-up spans -0.25..3.0 (3.25 units) on y-axis
VIEW_X_LIMITS = {
    "top": (-4.75, 4.75),
    "side": (-1, 3.0),
    "front": (-4.75, 4.75),
}
VIEW_Y_LIMIT = (-1, 4)
VIEW_AXIS_LABELS = {
    "top": ("y (m)", "x (m)"),
    "side": ("x (m)", "z (m)"),
    "front": ("y (m)", "z (m)"),
}

# Width ratios match x-range proportions: top/front = 9.5 units, side = 3.25 units
# Using [7, 2.5, 7] as in compare.py (approx. 2.8:1:2.8).
FIG_WIDTH = 14
FIG_ROW_HEIGHT = 3.0
# ratio of4.667
FIG_WIDTH = 9
FIG_ROW_HEIGHT = FIG_WIDTH / 4.667
GRID_WIDTH_RATIOS = [7, 3, 7]
GRID_HSPACE = 0.1
GRID_WSPACE = 0.1

AXIS_ASPECT = "equal"
AXIS_ADJUSTABLE = "box"
GRID_COLOR = "0.88"
GRID_LW = 0.5
TICK_LABEL_SIZE = 12
TITLE_FONT_SIZE = 12
AXIS_LABEL_FONT_SIZE = 12

LEGEND_LOC = "upper center"
LEGEND_NCOL = 4
LEGEND_FRAMEON = False
LEGEND_FONT_SIZE = 12
TIGHT_LAYOUT_RECT = [0, 0, 1, 0.97]
SAVE_BBOX_INCHES = "tight"

SHOW = False


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
DATA_DIR = SCRIPT_DIR / "data"
RESULTS_DIR = SCRIPT_DIR / "results"
PROCESSED_DATA_DIR = SCRIPT_DIR / "processed_data"
FEM_RESULTS_DIR = PROCESSED_DATA_DIR / "fem_results"
PSS_RESULTS_DIR = PROCESSED_DATA_DIR / "psm_results"
MEASUREMENTS_DIR = REPO_ROOT / "Hanging_test_comparison" / "measurements"

FEM_GEOMETRY_PATH = DATA_DIR / "struc_geometry_hanging_test_fem.yaml"
PSS_GEOMETRY_PATH = DATA_DIR / "struc_geometry_hanging_test_psm.yaml"

OUTPUT_PDF = RESULTS_DIR / "plot_8_5_2.pdf"
OUTPUT_SVG = RESULTS_DIR / "plot_8_5_2.svg"


# ---------------------------------------------------------------------------
# Loading and geometry
# ---------------------------------------------------------------------------


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_npz(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    return np.load(path, allow_pickle=True)


def is_converged(data) -> bool:
    if "converged" not in data.files:
        return False
    return bool(np.asarray(data["converged"]).item())


def fem_tube_connectivity(cfg: dict) -> list[tuple[int, int]]:
    connectivity = []
    for row in cfg.get("strut_tubes", {}).get("data", []):
        node_indices = row[6] if len(row) > 6 and isinstance(row[6], list) else row[1:3]
        connectivity.extend(
            (int(id1), int(id2))
            for id1, id2 in zip(node_indices[:-1], node_indices[1:])
        )
    for row in cfg.get("leading_edge_tubes", {}).get("data", []):
        connectivity.append((int(row[1]), int(row[2])))
    return connectivity


def pss_tube_connectivity(cfg: dict) -> list[tuple[int, int]]:
    connectivity = []
    for row in cfg.get("wing_connections", {}).get("data", []):
        name = str(row[0]).lower()
        if name.startswith(("strut", "le_")):
            connectivity.append((int(row[1]) - 1, int(row[2]) - 1))
    return connectivity


def load_fem_coords(load_case: int | None) -> np.ndarray:
    result_name = "initial.npz" if load_case is None else f"load_case_{load_case}.npz"
    data = load_npz(FEM_RESULTS_DIR / result_name)
    coords = np.asarray(data["coords_current"], dtype=float).reshape((-1, 3))
    return coords - coords[FEM_ORIGIN_NODE]


def load_pss_coords(load_case: int) -> tuple[np.ndarray | None, bool]:
    pss_case = PSS_CASE_BY_FEM_CASE[load_case]
    data = load_npz(PSS_RESULTS_DIR / f"load_case_{pss_case}.npz")
    if not is_converged(data):
        print(
            f"[plot_8_5_2] skipping PSS for load case {load_case}: "
            f"PSS case {pss_case} did not converge"
        )
        return None, False

    coords = np.asarray(data["coords_final"], dtype=float).reshape((-1, 3))
    origin = 0.5 * (coords[PSS_ORIGIN_LE_NODES[0]] + coords[PSS_ORIGIN_LE_NODES[1]])
    coords = coords - origin
    coords[:, 2] *= -1.0
    return coords, True


def read_measurement_groups(path: Path) -> dict[str, np.ndarray]:
    grouped: dict[str, list[list[float]]] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            group = row["group"]
            point = [
                -float(row["y"]),
                float(row["x"]),
                float(row["z"]),
            ]
            grouped.setdefault(group, []).append(point)
    return {group: np.asarray(points, dtype=float) for group, points in grouped.items()}


# ---------------------------------------------------------------------------
# Measurement alignment from compare.py
# ---------------------------------------------------------------------------


def measurement_origin(grouped_coords: dict[str, np.ndarray]) -> np.ndarray:
    strut3 = grouped_coords.get("strut3", np.empty((0, 3)))
    strut4 = grouped_coords.get("strut4", np.empty((0, 3)))
    le = grouped_coords.get("LE", np.empty((0, 3)))

    if len(strut3) > 0 and len(strut4) > 0 and len(le) > 0:
        symmetry_y = (strut3[0, 1] + strut4[0, 1]) / 2.0
        y_distances = np.abs(le[:, 1] - symmetry_y)
        sorted_indices = np.argsort(y_distances)

        if len(le) > 1:
            idx1, idx2 = sorted_indices[0], sorted_indices[1]
            y1, y2 = le[idx1, 1], le[idx2, 1]
            if (y1 <= symmetry_y <= y2) or (y2 <= symmetry_y <= y1):
                if abs(y2 - y1) > 1e-10:
                    weight = abs(symmetry_y - y1) / abs(y2 - y1)
                    return le[idx1] * (1.0 - weight) + le[idx2] * weight
            return le[idx1]
        return le[0]

    if len(le) > 0:
        symmetry_y = (le[:, 1].min() + le[:, 1].max()) / 2.0
        closest_idx = int(np.argmin(np.abs(le[:, 1] - symmetry_y)))
        return le[closest_idx]

    return np.zeros(3)


def rotate_measurements_to_fem(
    grouped_coords: dict[str, np.ndarray], fem_coords: np.ndarray
) -> dict[str, np.ndarray]:
    strut4 = grouped_coords.get("strut4", np.empty((0, 3)))
    if len(strut4) == 0:
        return grouped_coords

    strut4_first = strut4[0]
    fem_te = fem_coords[FEM_ALIGNMENT_TE_NODE]

    strut4_xz = np.array([strut4_first[0], strut4_first[2]])
    fem_te_xz = np.array([fem_te[0], fem_te[2]])

    rotation_angle = np.arctan2(fem_te_xz[0], fem_te_xz[1]) - np.arctan2(
        strut4_xz[0], strut4_xz[1]
    )
    cos_theta = np.cos(rotation_angle)
    sin_theta = np.sin(rotation_angle)
    rotation_matrix = np.array(
        [
            [cos_theta, 0.0, sin_theta],
            [0.0, 1.0, 0.0],
            [-sin_theta, 0.0, cos_theta],
        ]
    )
    return {
        group: coords @ rotation_matrix.T for group, coords in grouped_coords.items()
    }


def symmetrise_measurements(
    grouped_coords: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    grouped_coords = {group: coords.copy() for group, coords in grouped_coords.items()}

    for group1, group2 in [
        ("strut0", "strut7"),
        ("strut1", "strut6"),
        ("strut2", "strut5"),
        ("strut3", "strut4"),
    ]:
        if group1 not in grouped_coords or group2 not in grouped_coords:
            continue
        coords1 = grouped_coords[group1]
        coords2 = grouped_coords[group2]
        min_len = min(len(coords1), len(coords2))
        if min_len == 0:
            continue

        sym1 = []
        sym2 = []
        for node1, node2 in zip(coords1[:min_len], coords2[:min_len]):
            avg_node = (node1 + node2) / 2.0
            avg_y = (node1[1] - node2[1]) / 2.0

            sym_node1 = avg_node.copy()
            sym_node2 = avg_node.copy()
            sym_node1[1] = avg_y
            sym_node2[1] = -avg_y
            sym1.append(sym_node1)
            sym2.append(sym_node2)

        grouped_coords[group1] = np.asarray(sym1)
        grouped_coords[group2] = np.asarray(sym2)

    for group_name in ["LE", "CAN"]:
        if group_name not in grouped_coords:
            continue
        coords = grouped_coords[group_name].copy()
        processed = np.zeros(len(coords), dtype=bool)
        for i, node in enumerate(coords):
            if processed[i]:
                continue
            mirrored = node.copy()
            mirrored[1] = -mirrored[1]
            distances = np.linalg.norm(coords - mirrored, axis=1)
            distances[processed] = np.inf
            distances[i] = np.inf
            min_idx = int(np.argmin(distances))

            if distances[min_idx] < 3.0:
                partner = coords[min_idx]
                avg_x = (node[0] + partner[0]) / 2.0
                avg_y = abs((node[1] - partner[1]) / 2.0)
                avg_z = (node[2] + partner[2]) / 2.0
                coords[i] = [avg_x, avg_y if node[1] > 0 else -avg_y, avg_z]
                coords[min_idx] = [
                    avg_x,
                    avg_y if partner[1] > 0 else -avg_y,
                    avg_z,
                ]
                processed[[i, min_idx]] = True
            else:
                coords[i, 1] = abs(node[1]) if node[1] > 0 else -abs(node[1])
                processed[i] = True

        grouped_coords[group_name] = coords

    return grouped_coords


def load_aligned_measurements(
    load_case: int, fem_coords: np.ndarray
) -> dict[str, np.ndarray]:
    path = MEASUREMENTS_DIR / f"load_case_{load_case}.csv"
    grouped = read_measurement_groups(path)
    origin = measurement_origin(grouped)
    grouped = {group: coords - origin for group, coords in grouped.items()}
    grouped = rotate_measurements_to_fem(grouped, fem_coords)
    return symmetrise_measurements(grouped)


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------


def iter_segments(coords: np.ndarray, connectivity: list[tuple[int, int]]):
    for id1, id2 in connectivity:
        if id1 >= len(coords) or id2 >= len(coords):
            continue
        yield coords[id1], coords[id2]


def plot_projected_line(ax, coords: np.ndarray, view: str, **kwargs) -> None:
    if view == "top":
        ax.plot(coords[:, 1], coords[:, 0], **kwargs)
    elif view == "side":
        ax.plot(coords[:, 0], -coords[:, 2], **kwargs)
    elif view == "front":
        ax.plot(coords[:, 1], -coords[:, 2], **kwargs)
    else:
        raise ValueError(f"Unknown view: {view}")


def plot_projected_segment(
    ax, p1: np.ndarray, p2: np.ndarray, view: str, **kwargs
) -> None:
    plot_projected_line(ax, np.vstack([p1, p2]), view, **kwargs)


def collect_projected_points(
    rows: list[dict],
    fem_connectivity: list[tuple[int, int]],
    pss_connectivity: list[tuple[int, int]],
    view: str,
) -> np.ndarray:
    points = []
    for row in rows:
        if row.get("measurements"):
            for group, coords in row["measurements"].items():
                if group != "CAN" and len(coords) > 0:
                    points.append(project_points(coords, view))

        for key, connectivity in [
            ("design", fem_connectivity),
            ("fem", fem_connectivity),
        ]:
            if row.get(key) is None:
                continue
            coords = row[key]
            for p1, p2 in iter_segments(coords, connectivity):
                points.append(project_points(np.vstack([p1, p2]), view))

        if row.get("pss") is not None:
            for p1, p2 in iter_segments(row["pss"], pss_connectivity):
                points.append(project_points(np.vstack([p1, p2]), view))

    return np.vstack(points)


def project_points(coords: np.ndarray, view: str) -> np.ndarray:
    if view == "top":
        return coords[:, [1, 0]]
    if view == "side":
        return np.column_stack([coords[:, 0], -coords[:, 2]])
    if view == "front":
        return np.column_stack([coords[:, 1], -coords[:, 2]])
    raise ValueError(f"Unknown view: {view}")


def set_axis_limits(
    ax, projected_points: np.ndarray, margin_fraction: float = 0.08
) -> None:
    mins = projected_points.min(axis=0)
    maxs = projected_points.max(axis=0)
    span = np.maximum(maxs - mins, 1e-9)
    margin = span * margin_fraction
    ax.set_xlim(mins[0] - margin[0], maxs[0] + margin[0])
    ax.set_ylim(mins[1] - margin[1], maxs[1] + margin[1])


def draw_row(
    axes,
    row: dict,
    fem_connectivity: list[tuple[int, int]],
    pss_connectivity: list[tuple[int, int]],
) -> None:
    for ax, view in zip(axes, VIEWS):
        if row.get("measurements"):
            for group, coords in row["measurements"].items():
                if group == "CAN" or len(coords) == 0:
                    continue
                plot_projected_line(
                    ax,
                    coords,
                    view,
                    color=MEASUREMENT_COLOR,
                    lw=MEASUREMENT_LW,
                    alpha=0.9,
                    zorder=1,
                )

        if row.get("design") is not None:
            for p1, p2 in iter_segments(row["design"], fem_connectivity):
                plot_projected_segment(
                    ax,
                    p1,
                    p2,
                    view,
                    color=DESIGN_COLOR,
                    lw=DESIGN_LW,
                    alpha=0.9,
                    zorder=2,
                )

        if row.get("fem") is not None:
            for p1, p2 in iter_segments(row["fem"], fem_connectivity):
                plot_projected_segment(
                    ax,
                    p1,
                    p2,
                    view,
                    color=FEM_COLOR,
                    lw=MODEL_LW,
                    alpha=0.95,
                    zorder=3,
                )

        if row.get("pss") is not None:
            for p1, p2 in iter_segments(row["pss"], pss_connectivity):
                plot_projected_segment(
                    ax,
                    p1,
                    p2,
                    view,
                    color=PSS_COLOR,
                    lw=MODEL_LW,
                    alpha=0.95,
                    zorder=4,
                )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_plot_rows() -> (
    tuple[list[dict], list[tuple[int, int]], list[tuple[int, int]]]
):
    fem_cfg = load_yaml(FEM_GEOMETRY_PATH)
    pss_cfg = load_yaml(PSS_GEOMETRY_PATH)
    fem_connectivity = fem_tube_connectivity(fem_cfg)
    pss_connectivity = pss_tube_connectivity(pss_cfg)

    rows = [
        {
            "label": "Design geometry",
            "design": load_fem_coords(load_case=None),
            "measurements": None,
            "fem": None,
            "pss": None,
        }
    ]

    for load_case in LOAD_CASES:
        fem_coords = load_fem_coords(load_case)
        pss_coords, _ = load_pss_coords(load_case)
        measurements = load_aligned_measurements(load_case, fem_coords)
        # tip 0 N 20 N 49 N
        print(f"load_case {load_case}")
        if load_case == 6:
            load_case_label = r"$F_\mathrm{tip} = 0~\mathrm{N}$"
        elif load_case == 9:
            load_case_label = r"$F_\mathrm{tip} = 20~\mathrm{N}$"
        elif load_case == 10:
            load_case_label = r"$F_\mathrm{tip} = 49~\mathrm{N}$"
        else:
            load_case_label = f"Design geometry"
        rows.append(
            {
                "label": load_case_label,
                "design": None,
                "measurements": measurements,
                "fem": fem_coords,
                "pss": pss_coords,
            }
        )

    return rows, fem_connectivity, pss_connectivity


def main() -> None:
    rows, fem_connectivity, pss_connectivity = build_plot_rows()

    # Row 0 (Design Geometry) is kept as a blank placeholder — no data drawn.
    rows[0]["design"] = None

    n_rows = len(rows)  # 4

    fig = plt.figure(figsize=(FIG_WIDTH, n_rows * FIG_ROW_HEIGHT))
    gs = gridspec.GridSpec(
        n_rows,
        len(VIEWS),
        figure=fig,
        width_ratios=GRID_WIDTH_RATIOS,
        hspace=GRID_HSPACE,
        wspace=GRID_WSPACE,
    )

    axes = np.empty((n_rows, len(VIEWS)), dtype=object)
    for row_idx in range(n_rows):
        for col_idx in range(len(VIEWS)):
            axes[row_idx, col_idx] = fig.add_subplot(gs[row_idx, col_idx])

    # Draw data (row 0 is empty because design=None)
    for row_idx, row in enumerate(rows):
        draw_row(axes[row_idx], row, fem_connectivity, pss_connectivity)

    # Apply uniform limits, aspect, labels, and tick formatting
    for row_idx, row in enumerate(rows):
        for col_idx, view in enumerate(VIEWS):
            ax = axes[row_idx, col_idx]

            ax.set_xlim(VIEW_X_LIMITS[view])
            ax.set_ylim(VIEW_Y_LIMIT)
            # box adjustment preserves the explicit data limits for every row.
            ax.set_aspect(AXIS_ASPECT, adjustable=AXIS_ADJUSTABLE)

            ax.grid(True, color=GRID_COLOR, lw=GRID_LW)
            ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))

            # Column title on first row
            if row_idx == 0:
                ax.set_title(VIEW_TITLES[col_idx], fontsize=TITLE_FONT_SIZE)

            # x-tick labels and x-label only on bottom row
            if row_idx < n_rows - 1:
                plt.setp(ax.get_xticklabels(), visible=False)
            else:
                ax.set_xlabel(VIEW_AXIS_LABELS[view][0], fontsize=AXIS_LABEL_FONT_SIZE)

            # y-tick labels only on left column; row label on left column
            if col_idx == 0:
                ax.set_ylabel(
                    f"{row['label']}\n{VIEW_AXIS_LABELS[view][1]}",
                    fontsize=AXIS_LABEL_FONT_SIZE,
                )
            else:
                plt.setp(ax.get_yticklabels(), visible=False)
                ax.set_ylabel(VIEW_AXIS_LABELS[view][1], fontsize=AXIS_LABEL_FONT_SIZE)

    handles = [
        Line2D([0], [0], color=DESIGN_COLOR, lw=DESIGN_LW, label="Design geometry"),
        Line2D(
            [0], [0], color=MEASUREMENT_COLOR, lw=MEASUREMENT_LW, label="Measurements"
        ),
        Line2D([0], [0], color=FEM_COLOR, lw=MODEL_LW, label="FEM"),
        Line2D([0], [0], color=PSS_COLOR, lw=MODEL_LW, label="PSS"),
    ]
    fig.legend(
        handles=handles,
        loc=LEGEND_LOC,
        ncol=LEGEND_NCOL,
        frameon=LEGEND_FRAMEON,
        fontsize=LEGEND_FONT_SIZE,
    )

    # tight_layout with a rect that reserves space for the legend strip at the top
    plt.tight_layout(rect=TIGHT_LAYOUT_RECT)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PDF, bbox_inches=SAVE_BBOX_INCHES)
    fig.savefig(OUTPUT_SVG, bbox_inches=SAVE_BBOX_INCHES)
    print(f"[plot_8_5_2] wrote {OUTPUT_PDF}")
    print(f"[plot_8_5_2] wrote {OUTPUT_SVG}")

    if SHOW:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
