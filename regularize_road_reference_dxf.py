from __future__ import annotations

import argparse
from pathlib import Path

import ezdxf
import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image, ImageDraw
from scipy import ndimage

matplotlib.use("Agg")

RAW_LAYER = "AI_REF_ROAD_RAW"
TARGET_LAYER = "AI_REF_ROAD"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild AI_REF_ROAD into a cleaner internal-road tracing reference.")
    parser.add_argument("--input", required=True, type=Path, help="Source tracing workboard DXF.")
    parser.add_argument("--output", required=True, type=Path, help="Destination DXF path.")
    parser.add_argument("--source-image", required=True, type=Path, help="Original site plan image.")
    parser.add_argument("--preview", type=Path, help="Optional preview output path.")
    parser.add_argument(
        "--keep-original-layer",
        default=RAW_LAYER,
        help="Layer used to preserve the original AI road references.",
    )
    return parser.parse_args()


def ensure_layer(doc: ezdxf.EzDxfDocument, name: str, color: int) -> None:
    if name not in doc.layers:
        doc.layers.new(name, dxfattribs={"color": color})
    else:
        doc.layers.get(name).dxf.color = color


def crop_main_component(arr: np.ndarray, padding: int = 24) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    white = np.array([255, 255, 255], dtype=np.int32)
    diff = arr.astype(np.int32) - white
    dist = np.sqrt(np.sum(diff * diff, axis=2))
    mask = dist > 12
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3)))
    mask = ndimage.binary_closing(mask, structure=np.ones((9, 9)))

    labels, count = ndimage.label(mask)
    if count == 0:
        return arr, (0, 0, arr.shape[1], arr.shape[0])

    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    largest = sizes.argmax()
    ys, xs = np.where(labels == largest)
    x0 = max(0, int(xs.min()) - padding)
    y0 = max(0, int(ys.min()) - padding)
    x1 = min(arr.shape[1], int(xs.max()) + padding + 1)
    y1 = min(arr.shape[0], int(ys.max()) + padding + 1)
    return arr[y0:y1, x0:x1], (x0, y0, x1, y1)


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    arr = rgb.astype(np.float32) / 255.0
    maxc = arr.max(axis=2)
    minc = arr.min(axis=2)
    deltac = maxc - minc

    hue = np.zeros_like(maxc)
    sat = np.zeros_like(maxc)
    val = maxc

    nonzero = maxc > 0
    sat[nonzero] = deltac[nonzero] / maxc[nonzero]

    mask = deltac > 1e-6
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    red = mask & (maxc == r)
    green = mask & (maxc == g)
    blue = mask & (maxc == b)
    hue[red] = ((g[red] - b[red]) / deltac[red]) % 6.0
    hue[green] = ((b[green] - r[green]) / deltac[green]) + 2.0
    hue[blue] = ((r[blue] - g[blue]) / deltac[blue]) + 4.0
    hue = (hue / 6.0) % 1.0

    return np.stack([hue, sat, val], axis=2)


def rasterize_layer(doc: ezdxf.EzDxfDocument, layer: str, size: tuple[int, int]) -> np.ndarray:
    image = Image.new("1", size, 0)
    draw = ImageDraw.Draw(image)
    for entity in doc.modelspace():
        if entity.dxf.layer != layer or entity.dxftype() != "POLYLINE":
            continue
        points = [(point.x, point.y) for point in entity.points()]
        draw.polygon(points, fill=1, outline=1)
    return np.array(image, dtype=bool)


def rdp(points: np.ndarray, epsilon: float) -> np.ndarray:
    if len(points) < 3:
        return points

    start = points[0]
    end = points[-1]
    vec = end - start
    norm = np.linalg.norm(vec)
    if norm == 0:
        distances = np.linalg.norm(points - start, axis=1)
    else:
        rel = points - start
        distances = np.abs(vec[0] * rel[:, 1] - vec[1] * rel[:, 0]) / norm
    index = int(np.argmax(distances))
    dmax = float(distances[index])

    if dmax <= epsilon:
        return np.vstack([start, end])

    left = rdp(points[: index + 1], epsilon)
    right = rdp(points[index:], epsilon)
    return np.vstack([left[:-1], right])


def mask_to_loops(mask: np.ndarray, simplify: float) -> list[np.ndarray]:
    if not mask.any():
        return []

    padded = np.pad(mask.astype(float), 1, constant_values=0)
    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_subplot(111)
    contour = ax.contour(padded, levels=[0.5], linewidths=1)
    plt.close(fig)

    loops: list[np.ndarray] = []
    for polygon in contour.allsegs[0]:
        if len(polygon) < 4:
            continue
        polygon = polygon - 1.0
        polygon = rdp(polygon, simplify)
        if len(polygon) < 4:
            continue
        if np.linalg.norm(polygon[0] - polygon[-1]) > 1e-6:
            polygon = np.vstack([polygon, polygon[0]])
        loops.append(polygon)
    return loops


def polygon_area(points: np.ndarray) -> float:
    pts = points
    if len(pts) > 1 and np.linalg.norm(pts[0] - pts[-1]) < 1e-6:
        pts = pts[:-1]
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def build_road_mask(cropped_rgb: np.ndarray, doc: ezdxf.EzDxfDocument) -> np.ndarray:
    hsv = rgb_to_hsv(cropped_rgb)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    rgb_range = cropped_rgb.max(axis=2) - cropped_rgb.min(axis=2)

    size = (cropped_rgb.shape[1], cropped_rgb.shape[0])
    building = rasterize_layer(doc, "AI_REF_BUILDING", size)
    green = rasterize_layer(doc, "AI_DONE_GREEN", size)
    water = rasterize_layer(doc, "AI_DONE_WATER", size)
    site = ndimage.binary_fill_holes(rasterize_layer(doc, "AI_DONE_BOUNDARY", size))
    core_site = ndimage.binary_erosion(site, structure=np.ones((101, 101)))

    paved = (
        ((s < 0.18) & (v > 0.74) & (rgb_range < 90))
        | ((h > 0.05) & (h < 0.18) & (s > 0.05) & (s < 0.38) & (v > 0.40))
        | ((s < 0.24) & (v > 0.40) & (v < 0.95) & (rgb_range < 96))
    )

    near_building = ndimage.binary_dilation(building, structure=np.ones((61, 61)))
    near_open = ndimage.binary_dilation(green | water, structure=np.ones((51, 51)))

    road = paved & core_site & near_building & near_open
    road &= ~water
    road &= ~green
    road &= ~ndimage.binary_dilation(building, structure=np.ones((7, 7)))

    road = ndimage.binary_opening(road, structure=np.ones((2, 2)))
    road = ndimage.binary_closing(road, structure=np.ones((5, 5)))
    road = ndimage.binary_closing(road, structure=np.ones((3, 17)))
    road = ndimage.binary_closing(road, structure=np.ones((17, 3)))
    road = ndimage.binary_fill_holes(road)

    labels, count = ndimage.label(road)
    sizes = np.bincount(labels.ravel())
    keep = np.zeros_like(sizes, dtype=bool)
    for label_id in range(1, count + 1):
        if sizes[label_id] < 500:
            continue
        keep[label_id] = True
    return keep[labels]


def save_preview(cropped_rgb: np.ndarray, doc: ezdxf.EzDxfDocument, road_mask: np.ndarray, preview_path: Path) -> None:
    preview = cropped_rgb.copy()
    preview[road_mask] = (0.55 * preview[road_mask] + 0.45 * np.array([255, 0, 0])).astype(np.uint8)

    overlay = Image.fromarray(preview)
    draw = ImageDraw.Draw(overlay, "RGBA")
    for entity in doc.modelspace():
        if entity.dxftype() != "POLYLINE":
            continue
        points = [(point.x, point.y) for point in entity.points()]
        if entity.dxf.layer == RAW_LAYER:
            draw.line(points, fill=(110, 110, 110, 120), width=1)
        elif entity.dxf.layer == TARGET_LAYER:
            draw.line(points, fill=(220, 30, 30, 230), width=2)

    preview_path.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(preview_path)


def main() -> None:
    args = parse_args()
    doc = ezdxf.readfile(args.input)
    ensure_layer(doc, args.keep_original_layer, 252)
    ensure_layer(doc, TARGET_LAYER, 9)

    original_roads = [entity for entity in list(doc.modelspace()) if entity.dxf.layer == TARGET_LAYER and entity.dxftype() == "POLYLINE"]
    for entity in original_roads:
        entity.dxf.layer = args.keep_original_layer
        entity.dxf.color = 8

    full_rgb = np.array(Image.open(args.source_image).convert("RGB"))
    cropped_rgb, _ = crop_main_component(full_rgb)
    road_mask = build_road_mask(cropped_rgb, doc)

    loops = mask_to_loops(road_mask, simplify=3.5)
    emitted = 0
    for loop in loops:
        if polygon_area(loop) < 350.0:
            continue
        points = [(float(x), float(y)) for x, y in loop]
        doc.modelspace().add_polyline2d(points, close=True, dxfattribs={"layer": TARGET_LAYER, "color": 256})
        emitted += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(args.output)

    if args.preview:
        updated_doc = ezdxf.readfile(args.output)
        save_preview(cropped_rgb, updated_doc, road_mask, args.preview)

    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Original road polylines backed up: {len(original_roads)}")
    print(f"New road loops: {emitted}")
    if args.preview:
        print(f"Preview: {args.preview}")
    print(f"Backup layer: {args.keep_original_layer}")


if __name__ == "__main__":
    main()
