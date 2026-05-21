"""
Plot saved hanging-test results.

Edit the constants below, then run:

    python src/jelle_ch_8/8_5_2_hanging/plot_result.py

The plot overlays the initial geometry from the YAML file and the final
coordinates from the saved ``load_case_X.npz`` result.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

MODEL = "fem"  # "psm" or "fem"
LOAD_CASE = 3
SHOW = True

INITIAL_COLOR = "0.70"
FINAL_COLOR = "crimson"
NODE_SIZE_INITIAL = 8
NODE_SIZE_FINAL = 14
LINE_WIDTH_INITIAL = 0.7
LINE_WIDTH_FINAL = 1.1


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
PROCESSED_DATA_DIR = SCRIPT_DIR / "processed_data"
RESULTS_DIR = SCRIPT_DIR / "results"

YAML_PATHS = {
    # "psm": DATA_DIR / "struc_geometry_hanging_test_psm.yaml",
    "psm": DATA_DIR / "struc_geometry_hanging_test_psm_18_05_2026.yaml",
    "fem": DATA_DIR / "struc_geometry_hanging_test_fem.yaml",
}
RESULT_DIRS = {
    "psm": PROCESSED_DATA_DIR / "psm_results",
    "fem": PROCESSED_DATA_DIR / "fem_results",
}


# ---------------------------------------------------------------------------
# YAML/result loading
# ---------------------------------------------------------------------------


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_coord_map(rows: list) -> dict[int, np.ndarray]:
    return {
        int(row[0]): np.array([float(row[1]), float(row[2]), float(row[3])])
        for row in rows
    }


def load_result(model: str, load_case: int):
    result_path = RESULT_DIRS[model] / f"load_case_{load_case}.npz"
    if not result_path.exists():
        raise FileNotFoundError(f"Result file not found: {result_path}")
    return np.load(result_path, allow_pickle=True), result_path


# ---------------------------------------------------------------------------
# Connectivity extraction
# ---------------------------------------------------------------------------


def psm_initial_geometry(cfg: dict):
    wing_map = build_coord_map(cfg.get("wing_particles", {}).get("data", []))
    bridle_map = build_coord_map(cfg.get("bridle_particles", {}).get("data", []))
    coord_map = {**wing_map, **bridle_map}

    connectivity = []
    for _, ci, cj in cfg.get("wing_connections", {}).get("data", []):
        connectivity.append((int(ci), int(cj)))
    for row in cfg.get("bridle_connections", {}).get("data", []):
        ids = [int(v) for v in row[1:] if str(v).lstrip("-").isdigit()]
        connectivity.extend((id1, id2) for id1, id2 in zip(ids, ids[1:]))

    return coord_map, connectivity


def fem_initial_geometry(cfg: dict):
    wing_map = build_coord_map(cfg.get("wing_particles", {}).get("data", []))
    bridle_map = build_coord_map(cfg.get("bridle_particles", {}).get("data", []))
    bridle_map[0] = np.array(cfg.get("bridle_point_node", [0.0, 0.0, 0.0]), dtype=float)
    coord_map = {**wing_map, **bridle_map}

    connectivity = []
    for row in cfg.get("strut_tubes", {}).get("data", []):
        ci, cj = int(row[1]), int(row[2])
        node_indices = row[6] if len(row) > 6 and isinstance(row[6], list) else [ci, cj]
        connectivity.extend(
            (id1, id2) for id1, id2 in zip(node_indices, node_indices[1:])
        )
    for row in cfg.get("leading_edge_tubes", {}).get("data", []):
        connectivity.append((int(row[1]), int(row[2])))
    for row in cfg.get("bridle_connections", {}).get("data", []):
        ids = [int(v) for v in row[1:] if str(v).lstrip("-").isdigit()]
        connectivity.extend((id1, id2) for id1, id2 in zip(ids, ids[1:]))

    return coord_map, connectivity


def result_coords_to_map(
    model: str, initial_ids: list[int], data
) -> dict[int, np.ndarray]:
    if model == "psm":
        if "coords_final" not in data.files:
            raise KeyError("PSM result archive does not contain 'coords_final'.")
        coords = np.asarray(data["coords_final"], dtype=float)
        expected_ids = [node_id for node_id in initial_ids if node_id != 0]
        if len(coords) != len(expected_ids):
            raise ValueError(
                f"PSM result has {len(coords)} nodes, but YAML has "
                f"{len(expected_ids)} plotted nodes."
            )
        return {node_id: coords[i] for i, node_id in enumerate(expected_ids)}

    if "coords_current" not in data.files:
        raise KeyError("FEM result archive does not contain 'coords_current'.")
    coords = np.asarray(data["coords_current"], dtype=float)
    if coords.ndim == 1:
        coords = coords.reshape((-1, 3))
    missing = [node_id for node_id in initial_ids if node_id >= len(coords)]
    if missing:
        raise ValueError(
            f"FEM result has {len(coords)} nodes, but YAML references node ids "
            f"outside that range: {missing[:10]}"
        )
    return {node_id: coords[node_id] for node_id in initial_ids}

    raise ValueError(f"Unsupported model: {model}")


def fem_initial_map_from_result(data) -> dict[int, np.ndarray] | None:
    """Return full FEM initial coordinates saved with the FEM result, if present."""
    if "initial_conditions_array" not in data.files:
        return None
    coords = np.asarray(data["initial_conditions_array"], dtype=float)[:, :3]
    return {idx: coords[idx] for idx in range(len(coords))}


# ---------------------------------------------------------------------------
# PSM line deformation reporting
# ---------------------------------------------------------------------------


def _element_dict(cfg: dict, section: str) -> dict:
    table = cfg.get(section, {})
    headers = table.get("headers", [])
    data_headers = headers[1:]
    return {row[0]: dict(zip(data_headers, row[1:])) for row in table.get("data", [])}


def _saved_l0(data, spring_indices: list[int], fallback: float) -> float:
    if "l0_arr" not in data.files:
        return fallback
    l0_arr = np.asarray(data["l0_arr"], dtype=float)
    if not spring_indices or max(spring_indices) >= len(l0_arr):
        return fallback
    return float(l0_arr[spring_indices].sum())


def psm_line_definitions(cfg: dict, data) -> list[dict]:
    """Return physical PSM lines in YAML node-id space.

    Pulleys are represented by one physical line with a three-node path
    ``ci-cj-ck``. The underlying PSM model stores those as two spring-damper
    entries, so their saved rest lengths are summed here.
    """
    line_defs = []
    spring_idx = 0

    wing_elements = _element_dict(cfg, "wing_elements")
    for conn_name, ci, cj in cfg.get("wing_connections", {}).get("data", []):
        element = wing_elements[conn_name]
        fallback_l0 = float(element["l0"])
        line_defs.append(
            {
                "name": str(conn_name),
                "section": "wing",
                "linktype": str(element.get("linktype", "")).lower(),
                "nodes": [int(ci), int(cj)],
                "l0": _saved_l0(data, [spring_idx], fallback_l0),
            }
        )
        spring_idx += 1

    bridle_elements = _element_dict(cfg, "bridle_elements")
    for conn_data in cfg.get("bridle_connections", {}).get("data", []):
        conn_name = conn_data[0]
        element = bridle_elements[conn_name]
        fallback_l0 = float(element["l0"])
        linktype = str(element.get("linktype", "")).lower()
        nodes = [int(node_id) for node_id in conn_data[1:]]

        if len(nodes) == 3:
            spring_indices = [spring_idx, spring_idx + 1]
            spring_idx += 2
        else:
            spring_indices = [spring_idx]
            spring_idx += 1

        line_defs.append(
            {
                "name": str(conn_name),
                "section": "bridle",
                "linktype": linktype,
                "nodes": nodes,
                "l0": _saved_l0(data, spring_indices, fallback_l0),
            }
        )

    return line_defs


def _path_length(coord_map: dict[int, np.ndarray], node_ids: list[int]) -> float:
    missing = [node_id for node_id in node_ids if node_id not in coord_map]
    if missing:
        raise KeyError(f"Missing node coordinates for line path nodes: {missing}")
    return float(
        sum(
            np.linalg.norm(coord_map[id1] - coord_map[id2])
            for id1, id2 in zip(node_ids, node_ids[1:])
        )
    )


def print_psm_line_deformation_stats(
    cfg: dict, data, final_map: dict[int, np.ndarray]
) -> None:
    records_by_name: dict[str, list[dict]] = {}
    for line_def in psm_line_definitions(cfg, data):
        current_length = _path_length(final_map, line_def["nodes"])
        rest_length = float(line_def["l0"])
        delta_length = current_length - rest_length
        strain = delta_length / rest_length if rest_length != 0.0 else np.nan

        record = {
            **line_def,
            "length": current_length,
            "delta_length": delta_length,
            "strain": strain,
        }
        records_by_name.setdefault(line_def["name"], []).append(record)

    print("[plot_result] PSM line elongation/contraction statistics")
    print("[plot_result]   signed values: + elongation, - contraction")
    print(
        "[plot_result]   pulleys use total path length "
        "(ci-cj + cj-ck), not individual spring halves"
    )
    print(
        "[plot_result]   "
        f"{'line':<12} {'n':>2} {'type':<21} "
        f"{'min_dL[m]':>11} {'max_dL[m]':>11} {'mean_dL[m]':>12} "
        f"{'min[%]':>9} {'max[%]':>9} {'mean[%]':>9}"
    )

    for name, records in records_by_name.items():
        delta_lengths = np.array([record["delta_length"] for record in records])
        strains = np.array([record["strain"] for record in records]) * 100.0
        types = {
            f"{record['section']}/{record['linktype'] or 'unknown'}"
            for record in records
        }
        type_label = sorted(types)[0] if len(types) == 1 else "mixed"

        print(
            "[plot_result]   "
            f"{name:<12} {len(records):>2d} {type_label:<21} "
            f"{delta_lengths.min():>11.6f} "
            f"{delta_lengths.max():>11.6f} "
            f"{delta_lengths.mean():>12.6f} "
            f"{strains.min():>9.3f} "
            f"{strains.max():>9.3f} "
            f"{strains.mean():>9.3f}"
        )


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_segments(ax, coord_map: dict[int, np.ndarray], connectivity, **kwargs):
    for id1, id2 in connectivity:
        if id1 not in coord_map or id2 not in coord_map:
            continue
        p1 = coord_map[id1]
        p2 = coord_map[id2]
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], **kwargs)


def plot_nodes(ax, coord_map: dict[int, np.ndarray], **kwargs):
    if not coord_map:
        return
    coords = np.array(list(coord_map.values()))
    ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2], **kwargs)


def set_equal_aspect(ax, coord_maps):
    coords = np.vstack([np.array(list(coord_map.values())) for coord_map in coord_maps])
    center = coords.mean(axis=0)
    half_range = max((coords.max(axis=0) - coords.min(axis=0)).max() / 2.0, 0.1)
    ax.set_xlim(center[0] - half_range, center[0] + half_range)
    ax.set_ylim(center[1] - half_range, center[1] + half_range)
    ax.set_zlim(center[2] - half_range, center[2] + half_range)


def main():
    model = MODEL.lower()
    if model not in YAML_PATHS:
        raise ValueError(f"MODEL must be one of {sorted(YAML_PATHS)}, got {MODEL!r}")

    cfg = load_yaml(YAML_PATHS[model])
    data, result_path = load_result(model, LOAD_CASE)

    if model == "psm":
        initial_map, connectivity = psm_initial_geometry(cfg)
    else:
        initial_map, connectivity = fem_initial_geometry(cfg)
        saved_initial_map = fem_initial_map_from_result(data)
        if saved_initial_map is not None:
            initial_map = saved_initial_map

    final_map = result_coords_to_map(model, sorted(initial_map), data)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    plot_segments(
        ax,
        initial_map,
        connectivity,
        color=INITIAL_COLOR,
        lw=LINE_WIDTH_INITIAL,
        alpha=0.55,
        label="_",
    )
    plot_segments(
        ax,
        final_map,
        connectivity,
        color=FINAL_COLOR,
        lw=LINE_WIDTH_FINAL,
        alpha=0.9,
        label="_",
    )
    plot_nodes(
        ax,
        initial_map,
        s=NODE_SIZE_INITIAL,
        color=INITIAL_COLOR,
        alpha=0.55,
        label="initial YAML",
    )
    plot_nodes(
        ax,
        final_map,
        s=NODE_SIZE_FINAL,
        color=FINAL_COLOR,
        alpha=0.9,
        label="final result",
    )

    set_equal_aspect(ax, [initial_map, final_map])
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title(f"{model.upper()} load case {LOAD_CASE}")
    ax.legend()
    ax.view_init(elev=20, azim=-120)

    converged = data["converged"].item() if "converged" in data.files else None
    print(f"[plot_result] source: {result_path}")
    if converged is not None:
        print(f"[plot_result] converged: {converged}")
    if model == "psm":
        print_psm_line_deformation_stats(cfg, data, final_map)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{model}_load_case_{LOAD_CASE}_result.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    print(f"[plot_result] saved -> {out_path}")

    if SHOW:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
