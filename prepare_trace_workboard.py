from __future__ import annotations

import argparse
from pathlib import Path

import ezdxf


TARGET_LAYERS = {
    "AI_DONE_BOUNDARY": 8,
    "AI_DONE_WATER": 4,
    "AI_DONE_GREEN": 3,
    "AI_DONE_TREE": 3,
    "AI_REF_BUILDING": 30,
    "AI_REF_ROAD": 9,
    "MANUAL_BUILDING": 1,
    "MANUAL_ROAD": 5,
    "MANUAL_NOTE": 2,
}


LAYER_MAPPING = {
    "SITE_BOUNDARY": "AI_DONE_BOUNDARY",
    "WATER": "AI_DONE_WATER",
    "GREEN": "AI_DONE_GREEN",
    "TREE": "AI_DONE_TREE",
    "BUILDING": "AI_REF_BUILDING",
    "HARDSCAPE": "AI_REF_ROAD",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reorganize AI-generated DXF layers into a tracing workboard.")
    parser.add_argument("--input", required=True, type=Path, help="Source DXF path.")
    parser.add_argument("--output", required=True, type=Path, help="Destination DXF path.")
    return parser.parse_args()


def ensure_layers(doc: ezdxf.EzDxf, layer_specs: dict[str, int]) -> None:
    for name, color in layer_specs.items():
        if name not in doc.layers:
            doc.layers.new(name, dxfattribs={"color": color})
        else:
            doc.layers.get(name).dxf.color = color


def remap_entities(doc: ezdxf.EzDxf, layer_mapping: dict[str, str]) -> dict[str, int]:
    counts = {target: 0 for target in layer_mapping.values()}
    for entity in doc.modelspace():
        source = entity.dxf.layer
        if source not in layer_mapping:
            continue
        target = layer_mapping[source]
        entity.dxf.layer = target
        counts[target] += 1
    return counts


def remove_unused_legacy_layers(doc: ezdxf.EzDxf, legacy_layers: set[str]) -> list[str]:
    used_layers = {entity.dxf.layer for entity in doc.modelspace()}
    removed: list[str] = []
    for name in sorted(legacy_layers):
        if name in {"0", "Defpoints"}:
            continue
        if name in used_layers:
            continue
        if name in doc.layers:
            doc.layers.remove(name)
            removed.append(name)
    return removed


def main() -> None:
    args = parse_args()
    doc = ezdxf.readfile(args.input)
    ensure_layers(doc, TARGET_LAYERS)
    counts = remap_entities(doc, LAYER_MAPPING)
    removed_layers = remove_unused_legacy_layers(doc, set(LAYER_MAPPING))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(args.output)

    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"DXF version: {doc.dxfversion}")
    print(f"Remapped entities: {counts}")
    print(f"Removed legacy layers: {removed_layers}")
    print("Manual layers ready: MANUAL_BUILDING, MANUAL_ROAD, MANUAL_NOTE")


if __name__ == "__main__":
    main()
