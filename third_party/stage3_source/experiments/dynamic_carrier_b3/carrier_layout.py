from typing import Dict, Iterable, List


def audit_layout(manifest: Iterable[Dict[str, object]]) -> Dict[str, object]:
    rows = list(manifest)
    direction_coordinates = sum(max(int(value) for value in row["shape"]) for row in rows)
    return {
        "projected_objects": len(rows),
        "projected_parameters": sum(int(row["numel"]) for row in rows),
        "coordinates_per_direction": direction_coordinates,
        "structural_cap": min(min(int(value) for value in row["shape"]) for row in rows),
        "parameter_names": [str(row["parameter_name"]) for row in rows],
    }
