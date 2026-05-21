from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"


# FEM_GEOMETRY_PATH = DATA_DIR / "struc_geometry_full_fem.yaml"
# PSM_GEOMETRY_PATH = DATA_DIR / "struc_geometry_full_psm.yaml"

FEM_GEOMETRY_PATH = DATA_DIR / "struc_geometry_hanging_test_fem.yaml"
PSM_GEOMETRY_PATH = DATA_DIR / "struc_geometry_hanging_test_psm.yaml"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def table_as_dict(cfg: dict[str, Any], section: str) -> dict[str, dict[str, Any]]:
    table = cfg[section]
    headers = table["headers"]
    return {
        str(row[0]): dict(zip(headers[1:], row[1:])) for row in table.get("data", [])
    }


def line_length(element: dict[str, Any]) -> float:
    return float(element.get("rest_length", element.get("l0")))


def line_diameter(element: dict[str, Any]) -> float:
    return float(element.get("diameter", element.get("d")))


def line_cross_section_area(element: dict[str, Any]) -> float:
    return math.pi * (line_diameter(element) / 2.0) ** 2


def line_projected_area(element: dict[str, Any]) -> float:
    return line_diameter(element) * line_length(element)


def line_volume(element: dict[str, Any]) -> float:
    return line_cross_section_area(element) * line_length(element)


def line_mass(cfg: dict[str, Any], element: dict[str, Any]) -> float:
    length = line_length(element)
    material = cfg[str(element["material"])]
    density = float(material["density"])
    area = line_cross_section_area(element)
    return density * area * length


def fem_wing_mass(cfg: dict[str, Any]) -> float:
    return float(cfg["mass_without_bridles"])


def psm_wing_mass(cfg: dict[str, Any]) -> float:
    elements = table_as_dict(cfg, "wing_elements")
    return sum(
        float(elements[str(conn[0])]["m"])
        for conn in cfg["wing_connections"].get("data", [])
    )


def bridle_mass_and_area(
    cfg: dict[str, Any], element_section: str
) -> tuple[float, float, int, int, float, float, float]:
    elements = table_as_dict(cfg, element_section)
    line_total = 0.0
    volume_total = 0.0
    projected_area_total = 0.0
    cross_section_area_total = 0.0
    pulley_count = 0
    connection_count = 0

    for conn in cfg["bridle_connections"].get("data", []):
        connection_count += 1
        element = elements[str(conn[0])]
        line_total += line_mass(cfg, element)
        volume_total += line_volume(element)
        projected_area_total += line_projected_area(element)
        cross_section_area_total += line_cross_section_area(element)
        if len(conn) == 4:
            pulley_count += 1

    pulley_total = pulley_count * float(cfg.get("pulley_mass", 0.0))
    return (
        line_total,
        pulley_total,
        pulley_count,
        connection_count,
        volume_total,
        projected_area_total,
        cross_section_area_total,
    )


def print_model_masses(
    label: str,
    wing_mass: float,
    bridle_line_mass: float,
    pulley_mass: float,
    pulley_count: int,
    connection_count: int,
    bridle_volume: float,
    bridle_projected_area: float,
    bridle_cross_section_area: float,
) -> None:
    bridle_total = bridle_line_mass + pulley_mass
    combined_total = wing_mass + bridle_total
    print(f"{label}:")
    print(f"  wing mass:          {wing_mass:.6f} kg")
    print(f"  bridle mass:        {bridle_total:.6f} kg")
    print(f"    line mass:        {bridle_line_mass:.6f} kg")
    print(f"    pulley mass:      {pulley_mass:.6f} kg ({pulley_count} pulleys)")
    print(f"    connections:      {connection_count}")
    print(f"    line volume:      {bridle_volume:.9f} m^3")
    print(f"  combined mass:      {combined_total:.6f} kg")
    print(f"  bridle area:        {bridle_projected_area:.6f} m^2")
    print(f"    cross-section:    {bridle_cross_section_area:.9f} m^2")


def main() -> None:
    fem_cfg = load_yaml(FEM_GEOMETRY_PATH)
    psm_cfg = load_yaml(PSM_GEOMETRY_PATH)

    (
        fem_bridle_line,
        fem_pulleys,
        fem_pulley_count,
        fem_connection_count,
        fem_bridle_volume,
        fem_bridle_area,
        fem_bridle_cross_section_area,
    ) = bridle_mass_and_area(fem_cfg, "bridle_lines")
    (
        psm_bridle_line,
        psm_pulleys,
        psm_pulley_count,
        psm_connection_count,
        psm_bridle_volume,
        psm_bridle_area,
        psm_bridle_cross_section_area,
    ) = bridle_mass_and_area(psm_cfg, "bridle_elements")

    print_model_masses(
        "FEM",
        fem_wing_mass(fem_cfg),
        fem_bridle_line,
        fem_pulleys,
        fem_pulley_count,
        fem_connection_count,
        fem_bridle_volume,
        fem_bridle_area,
        fem_bridle_cross_section_area,
    )
    print()
    print_model_masses(
        "PSM",
        psm_wing_mass(psm_cfg),
        psm_bridle_line,
        psm_pulleys,
        psm_pulley_count,
        psm_connection_count,
        psm_bridle_volume,
        psm_bridle_area,
        psm_bridle_cross_section_area,
    )


if __name__ == "__main__":
    main()
