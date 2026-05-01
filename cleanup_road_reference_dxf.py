from __future__ import annotations

import argparse
from pathlib import Path

import ezdxf
import numpy as np
from PIL import Image, ImageDraw


SOURCE_LAYER = "AI_REF_ROAD"
DEFAULT_BACKUP_LAYER = "AI_REF_ROAD_STEP1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean small AI road reference polylines while preserving a backup layer.")
    parser.add_argument("--input", required=True, type=Path, help="Source DXF path.")
    parser.add_argument("--output", required=True, type=Path, help="Destination DXF path.")
    parser.add_argument("--preview", type=Path, help="Optional preview image path.")
    parser.add_argument(
        "--min-area",
        type=float,
        default=700.0,
        help="Minimum polygon area to keep in AI_REF_ROAD.",
    )
    parser.add_argument(
        "--backup-layer",
        default=DEFAULT_BACKUP_LAYER,
        help="Layer name used to preserve the current AI_REF_ROAD before cleanup.",
    )
    parser.add_argument(
        "--source-image",
        type=Path,
        help="Optional original image path used to render a line-only preview.",
    )
    return parser.parse_args()


def ensure_layer(doc: ezdxf.EzDxfDocument, name: str, color: int) -> None:
    if name not in doc.layers:
        doc.layers.new(name, dxfattribs={"color": color})
    else:
        doc.layers.get(name).dxf.color = color


def poly_points(entity) -> np.ndarray:
    pts = np.array([(point.x, point.y) for point in entity.points()], dtype=float)
    if len(pts) > 1 and np.linalg.norm(pts[0] - pts[-1]) < 1e-6:
        pts = pts[:-1]
    return pts


def polygon_area(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def save_preview(doc: ezdxf.EzDxfDocument, source_image: Path, preview_path: Path, backup_layer: str) -> None:
    image = Image.open(source_image).convert("RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    for entity in doc.modelspace():
        if entity.dxftype() != "POLYLINE":
            continue
        points = [(point.x, point.y) for point in entity.points()]
        if entity.dxf.layer == backup_layer:
            draw.line(points + [points[0]], fill=(120, 120, 120, 80), width=1)
        elif entity.dxf.layer == SOURCE_LAYER:
            draw.line(points + [points[0]], fill=(220, 30, 30, 255), width=2)
        elif entity.dxf.layer == "AI_REF_BUILDING":
            draw.line(points + [points[0]], fill=(40, 90, 220, 170), width=2)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(preview_path)


def main() -> None:
    args = parse_args()
    doc = ezdxf.readfile(args.input)
    ensure_layer(doc, args.backup_layer, 250)

    msp = doc.modelspace()
    current_roads = [entity for entity in list(msp) if entity.dxf.layer == SOURCE_LAYER and entity.dxftype() == "POLYLINE"]
    kept_points: list[list[tuple[float, float]]] = []
    dropped = 0

    for entity in current_roads:
        points = poly_points(entity)
        entity.dxf.layer = args.backup_layer
        entity.dxf.color = 8
        if len(points) < 4:
            dropped += 1
            continue
        area = polygon_area(points)
        if area < args.min_area:
            dropped += 1
            continue
        kept_points.append([(float(x), float(y)) for x, y in points])

    for points in kept_points:
        msp.add_polyline2d(points, close=True, dxfattribs={"layer": SOURCE_LAYER, "color": 256})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(args.output)

    if args.preview and args.source_image:
        updated = ezdxf.readfile(args.output)
        save_preview(updated, args.source_image, args.preview, args.backup_layer)

    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Backed up roads: {len(current_roads)}")
    print(f"Kept roads: {len(kept_points)}")
    print(f"Dropped roads: {dropped}")
    print(f"Min area: {args.min_area}")
    print(f"Backup layer: {args.backup_layer}")
    if args.preview:
        print(f"Preview: {args.preview}")


if __name__ == "__main__":
    main()
