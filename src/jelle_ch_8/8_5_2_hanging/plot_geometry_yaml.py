"""
plot_geometry_yaml.py
---------------------
Plot the structural geometry from either the FEM or PSM hanging-test YAML.

Handles two YAML formats:
  FEM format  – struc_geometry_hanging_test_fem.yaml
                wing_particles / strut_tubes / leading_edge_tubes / bridle_particles
                / bridle_connections / bridle_lines
  PSM format  – struc_geometry_hanging_test_psm.yaml  (level-1)
                wing_particles / wing_connections / wing_elements
                / bridle_particles / bridle_connections / bridle_elements

Usage
-----
    python plot_geometry_yaml.py          # plots both; saves PNGs to results/
    python plot_geometry_yaml.py fem      # FEM only
    python plot_geometry_yaml.py psm      # PSM only
    python plot_geometry_yaml.py --show   # open interactive window instead of saving
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
RESULTS_DIR = SCRIPT_DIR / "results"

YAML_FEM = DATA_DIR / "struc_geometry_hanging_test_fem.yaml"
YAML_PSM = DATA_DIR / "struc_geometry_hanging_test_psm.yaml"

# Nodes fixed in the hanging-test FEM simulation (0-based YAML particle IDs).
# Mirrors FIXED_NODES in Hanging_test_fem.py.
FEM_FIXED_NODES = [0, 129, 128, 127, 72, 81, 82, 115, 116, 106]

# Matches Hanging_test_psm.py: YAML node 2 gets +y, YAML node 20 gets -y.
PSM_TIP_LOADS = {
    2: np.array([0.0, 1.0, 0.0]),
    20: np.array([0.0, -1.0, 0.0]),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build_coord_map(data: list) -> dict[int, np.ndarray]:
    """Convert [[id, x, y, z], ...] rows to {id: array([x,y,z])}."""
    return {
        int(row[0]): np.array([float(row[1]), float(row[2]), float(row[3])])
        for row in data
    }


def _plot_segment(ax, coord_map: dict, id1: int, id2: int, **kwargs):
    """Draw a line between two node ids if both exist."""
    if id1 in coord_map and id2 in coord_map:
        p1 = coord_map[id1]
        p2 = coord_map[id2]
        ax.plot(
            [p1[0], p2[0]],
            [p1[1], p2[1]],
            [p1[2], p2[2]],
            **kwargs,
        )


def _scatter_nodes(ax, coord_map: dict, ids, **kwargs):
    pts = np.array([coord_map[i] for i in ids if i in coord_map])
    if len(pts):
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], **kwargs)


def _equal_aspect(ax, coords: np.ndarray):
    """Set equal aspect ratio for a 3-D axes."""
    if len(coords) == 0:
        return
    ranges = coords.max(axis=0) - coords.min(axis=0)
    max_range = ranges.max() / 2.0
    mid = coords.mean(axis=0)
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)


def _plot_force_vectors(
    ax,
    coord_map: dict[int, np.ndarray],
    vectors: dict[int, np.ndarray],
    *,
    scale: float,
    color: str = "crimson",
    label: str = "tip load",
):
    """Draw nodal force vectors as 3-D arrows."""
    first = True
    for node_id, direction in vectors.items():
        if node_id not in coord_map:
            continue
        direction = np.asarray(direction, dtype=float)
        norm = np.linalg.norm(direction)
        if norm == 0:
            continue
        direction = direction / norm
        origin = coord_map[node_id]
        ax.quiver(
            origin[0],
            origin[1],
            origin[2],
            direction[0],
            direction[1],
            direction[2],
            length=scale,
            normalize=True,
            color=color,
            linewidth=2.2,
            arrow_length_ratio=0.2,
            label=label if first else "_",
        )
        first = False


# ---------------------------------------------------------------------------
# FEM YAML plot
# ---------------------------------------------------------------------------


def plot_fem_yaml(cfg: dict, ax=None, fig=None, title: str = "FEM geometry"):
    """Plot FEM-format YAML (strut_tubes / leading_edge_tubes / bridle)."""
    if ax is None:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")

    # Build coordinate maps
    wing_map = _build_coord_map(cfg.get("wing_particles", {}).get("data", []))
    bridle_map = _build_coord_map(cfg.get("bridle_particles", {}).get("data", []))
    bridle_map[0] = np.array(cfg.get("bridle_point_node", [0.0, 0.0, 0.0]), dtype=float)
    all_map = {**wing_map, **bridle_map}

    # Strut tubes – follow intermediate nodes when node_indices is present
    for row in cfg.get("strut_tubes", {}).get("data", []):
        ci, cj = int(row[1]), int(row[2])
        node_indices = row[6] if len(row) > 6 and isinstance(row[6], list) else [ci, cj]
        for id1, id2 in zip(node_indices, node_indices[1:]):
            _plot_segment(ax, all_map, id1, id2, color="steelblue", lw=1.5, label="_")

    # Leading-edge tubes
    for row in cfg.get("leading_edge_tubes", {}).get("data", []):
        ci, cj = int(row[1]), int(row[2])
        _plot_segment(ax, wing_map, ci, cj, color="darkorange", lw=1.5, label="_")

    # Bridle connections
    for conn_data in cfg.get("bridle_connections", {}).get("data", []):
        ids = [int(v) for v in conn_data[1:] if str(v).lstrip("-").isdigit()]
        for id1, id2 in zip(ids, ids[1:]):
            _plot_segment(
                ax, all_map, id1, id2, color="gray", lw=0.8, alpha=0.7, label="_"
            )

    # Nodes
    _scatter_nodes(ax, wing_map, wing_map.keys(), s=12, color="steelblue", zorder=5)
    _scatter_nodes(ax, bridle_map, bridle_map.keys(), s=8, color="gray", zorder=4)
    # Highlight fixed nodes (use simulation fixed nodes if available, else YAML field)
    fixed = FEM_FIXED_NODES if FEM_FIXED_NODES else cfg.get("fixed_point_indices", [0])
    _scatter_nodes(
        ax, all_map, fixed, s=60, color="red", marker="^", zorder=6, label="fixed nodes"
    )

    # Node index labels
    for nid, coord in wing_map.items():
        ax.text(coord[0], coord[1], coord[2], str(nid), fontsize=10, color="black")
    for nid, coord in bridle_map.items():
        ax.text(coord[0], coord[1], coord[2], str(nid), fontsize=10, color="black")

    # Legend proxies
    ax.plot([], [], color="steelblue", lw=1.5, label="strut tubes")
    ax.plot([], [], color="darkorange", lw=1.5, label="leading-edge tubes")
    ax.plot([], [], color="gray", lw=0.8, label="bridle lines")

    all_pts = np.array(list(all_map.values()))
    _equal_aspect(ax, all_pts)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return fig, ax


# ---------------------------------------------------------------------------
# PSM YAML plot  (level-1 format)
# ---------------------------------------------------------------------------


def plot_psm_yaml(cfg: dict, ax=None, fig=None, title: str = "PSM geometry (level-1)"):
    """Plot PSM level-1 YAML (wing_connections / bridle_connections)."""
    if ax is None:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")

    wing_map = _build_coord_map(cfg.get("wing_particles", {}).get("data", []))
    bridle_map = _build_coord_map(cfg.get("bridle_particles", {}).get("data", []))
    bridle_map[0] = np.array(cfg.get("bridle_point_node", [0.0, 0.0, 0.0]), dtype=float)
    all_map = {**wing_map, **bridle_map}

    # Wing connections – colour by type keyword in name
    wing_elem_dict = {
        row[0]: dict(zip(cfg["wing_elements"]["headers"][1:], row[1:]))
        for row in cfg.get("wing_elements", {}).get("data", [])
    }
    _colour_map = {
        "le": "darkorange",
        "strut": "steelblue",
        "te": "green",
        "dia": "orchid",
    }
    for conn_name, ci, cj in cfg.get("wing_connections", {}).get("data", []):
        ci, cj = int(ci), int(cj)
        colour = "dimgray"
        for key, col in _colour_map.items():
            if key in conn_name.lower():
                colour = col
                break
        _plot_segment(ax, wing_map, ci, cj, color=colour, lw=1.5, label="_")

    # Bridle connections
    for conn_data in cfg.get("bridle_connections", {}).get("data", []):
        ids = [int(v) for v in conn_data[1:] if str(v).lstrip("-").isdigit()]
        for id1, id2 in zip(ids, ids[1:]):
            _plot_segment(
                ax, all_map, id1, id2, color="gray", lw=0.8, alpha=0.7, label="_"
            )

    # Nodes
    _scatter_nodes(ax, wing_map, wing_map.keys(), s=25, color="steelblue", zorder=5)
    _scatter_nodes(ax, bridle_map, bridle_map.keys(), s=12, color="gray", zorder=4)
    fixed = cfg.get("fixed_point_indices", [0])
    _scatter_nodes(
        ax, all_map, fixed, s=80, color="red", marker="^", zorder=6, label="fixed nodes"
    )

    # Annotate wing- and bridle-node IDs
    for nid, coord in wing_map.items():
        ax.text(coord[0], coord[1], coord[2], str(nid), fontsize=10, color="black")
    for nid, coord in bridle_map.items():
        ax.text(coord[0], coord[1], coord[2], str(nid), fontsize=10, color="black")

    all_pts = np.array(list(all_map.values()))
    force_scale = max((all_pts.max(axis=0) - all_pts.min(axis=0)).max() * 0.12, 0.2)
    _plot_force_vectors(
        ax,
        wing_map,
        PSM_TIP_LOADS,
        scale=force_scale,
        color="crimson",
        label="tip-load direction",
    )

    # Legend proxies
    for key, col in _colour_map.items():
        ax.plot([], [], color=col, lw=1.5, label=key)
    ax.plot([], [], color="gray", lw=0.8, label="bridle lines")

    _equal_aspect(ax, all_pts)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return fig, ax


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _detect_format(cfg: dict) -> str:
    """Return 'fem' if FEM-format YAML, else 'psm'."""
    if "strut_tubes" in cfg or "leading_edge_tubes" in cfg:
        return "fem"
    if "wing_elements" in cfg:
        return "psm"
    return "psm"


def main(which: str = "both", show: bool = False):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    targets = []
    if which in ("both", "fem"):
        targets.append(("fem", YAML_FEM))
    if which in ("both", "psm"):
        targets.append(("psm", YAML_PSM))

    for name, yaml_path in targets:
        if not yaml_path.exists():
            print(f"[plot_geometry_yaml] {yaml_path.name} not found – skipping.")
            continue

        cfg = _load_yaml(yaml_path)
        fmt = _detect_format(cfg)
        title = yaml_path.stem.replace("_", " ")

        if fmt == "fem":
            fig, ax = plot_fem_yaml(cfg, title=title)
        else:
            fig, ax = plot_psm_yaml(cfg, title=title)

        ax.view_init(elev=20, azim=-120)

        if show:
            plt.show()
        else:
            out_path = RESULTS_DIR / f"{yaml_path.stem}.png"
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            print(f"[plot_geometry_yaml] saved → {out_path}")
        plt.close(fig)


if __name__ == "__main__":
    args = [a.lower() for a in sys.argv[1:]]
    show = "--show" in args
    args = [a for a in args if a != "--show"]
    which = args[0] if args else "both"
    main(which=which, show=show)
