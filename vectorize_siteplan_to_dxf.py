from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import ezdxf
import matplotlib
import numpy as np
from matplotlib import colors as mcolors
from matplotlib import pyplot as plt
from PIL import Image
from scipy import ndimage

matplotlib.use("Agg")


@dataclass(frozen=True)
class LayerSpec:
    name: str
    color: int
    simplify: float


LAYER_SPECS = {
    "SITE_BOUNDARY": LayerSpec("SITE_BOUNDARY", 8, 3.0),
    "WATER": LayerSpec("WATER", 4, 2.5),
    "GREEN": LayerSpec("GREEN", 3, 2.5),
    "HARDSCAPE": LayerSpec("HARDSCAPE", 9, 1.5),
    "BUILDING": LayerSpec("BUILDING", 7, 1.0),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert a colored site plan image into a rough DXF base map.")
    parser.add_argument("--input", required=True, type=Path, help="Source image path.")
    parser.add_argument("--output", required=True, type=Path, help="Destination DXF path.")
    parser.add_argument("--preview", type=Path, help="Optional segmentation preview image.")
    parser.add_argument(
        "--dxf-version",
        default="R12",
        choices=["R12", "R2000", "R2004", "R2007", "R2010"],
        help="DXF version to export. Default R12 for maximum compatibility (AutoCAD 2008+).",
    )
    parser.add_argument(
        "--max-dim",
        default=1600,
        type=int,
        help="Maximum processing dimension in pixels. Increase for finer geometry at the cost of slower export.",
    )
    parser.add_argument(
        "--simplify-factor",
        default=1.0,
        type=float,
        help="Polyline simplification multiplier. Values below 1.0 keep more detail.",
    )
    return parser.parse_args()


def dominant_color(arr: np.ndarray, levels: int = 16) -> np.ndarray:
    reduced = (arr // levels) * levels
    flat = reduced.reshape(-1, 3)
    colors, counts = np.unique(flat, axis=0, return_counts=True)
    return colors[counts.argmax()]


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


def resize_for_processing(arr: np.ndarray, max_dim: int = 1600) -> tuple[np.ndarray, float]:
    height, width = arr.shape[:2]
    current_max = max(height, width)
    if current_max <= max_dim:
        return arr, 1.0

    scale = max_dim / current_max
    image = Image.fromarray(arr)
    resized = image.resize((int(width * scale), int(height * scale)), Image.Resampling.LANCZOS)
    return np.array(resized), scale


def clean_mask(
    mask: np.ndarray,
    *,
    open_size: int = 0,
    close_size: int = 0,
    min_area: int = 0,
    fill_holes: bool = False,
) -> np.ndarray:
    out = mask.astype(bool)
    if open_size > 1:
        out = ndimage.binary_opening(out, structure=np.ones((open_size, open_size)))
    if close_size > 1:
        out = ndimage.binary_closing(out, structure=np.ones((close_size, close_size)))
    if fill_holes:
        out = ndimage.binary_fill_holes(out)
    if min_area > 0:
        labels, count = ndimage.label(out)
        if count:
            sizes = np.bincount(labels.ravel())
            keep = sizes >= min_area
            keep[0] = False
            out = keep[labels]
    return out


def disk(radius: int) -> np.ndarray:
    radius = max(1, int(radius))
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return (x * x + y * y) <= radius * radius


def connected_to_seed(candidate: np.ndarray, seed: np.ndarray) -> np.ndarray:
    labels, count = ndimage.label(candidate)
    if count == 0:
        return np.zeros_like(candidate, dtype=bool)
    keep_ids = np.unique(labels[seed])
    keep_ids = keep_ids[keep_ids > 0]
    if len(keep_ids) == 0:
        return np.zeros_like(candidate, dtype=bool)
    return np.isin(labels, keep_ids)


def component_metrics(component: np.ndarray) -> tuple[int, int, int, float, float, bool]:
    ys, xs = np.where(component)
    area = int(component.sum())
    width = int(xs.max() - xs.min() + 1)
    height = int(ys.max() - ys.min() + 1)
    fill_ratio = area / max(1, width * height)
    aspect = max(width, height) / max(1, min(width, height))
    touches_border = (
        xs.min() == 0
        or ys.min() == 0
        or xs.max() == component.shape[1] - 1
        or ys.max() == component.shape[0] - 1
    )
    return area, width, height, fill_ratio, aspect, touches_border


def is_building_component(component: np.ndarray, min_area: int, max_area: int) -> bool:
    area, width, height, fill_ratio, aspect, touches_border = component_metrics(component)
    min_dim = min(width, height)
    max_dim = max(width, height)
    if touches_border:
        return False
    if area < min_area or area > max_area:
        return False
    if min_dim < 8 or max_dim > 320:
        return False
    if aspect > 7.5:
        return False
    if fill_ratio < 0.14:
        return False
    return True


def extract_buildings(
    hsv: np.ndarray,
    rgb_range: np.ndarray,
    site_extent: np.ndarray,
    water: np.ndarray,
    green: np.ndarray,
) -> np.ndarray:
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    base_mask = site_extent & ~water & ~green
    roof_core = (s < 0.12) & (v > 0.82) & (rgb_range < 58) & base_mask
    roof_core = clean_mask(roof_core, close_size=2, min_area=20)

    roof_context = (
        ((s < 0.20) & (v > 0.52) & (v < 0.98) & (rgb_range < 88))
        | ((h > 0.05) & (h < 0.18) & (s > 0.05) & (s < 0.30) & (v > 0.34) & (v < 0.88))
        | ((s < 0.28) & (v > 0.18) & (v < 0.62) & (rgb_range < 104))
    ) & base_mask

    labels, count = ndimage.label(roof_core)
    buildings = np.zeros_like(roof_core, dtype=bool)
    for label_id in range(1, count + 1):
        component = labels == label_id
        if not is_building_component(component, min_area=20, max_area=9000):
            continue

        area, width, height, _, _, _ = component_metrics(component)
        radius = 4
        if area > 140:
            radius = 5
        if max(width, height) > 46:
            radius = 6
        if max(width, height) > 90:
            radius = 7

        grown = ndimage.binary_dilation(component, structure=disk(radius))
        grown = connected_to_seed((grown & roof_context) | component, component)
        grown = ndimage.binary_closing(grown, structure=disk(2))
        grown = ndimage.binary_fill_holes(grown)
        grown = ndimage.binary_dilation(grown, structure=disk(1))

        if is_building_component(grown, min_area=55, max_area=26000):
            buildings |= grown
            continue

        expanded = ndimage.binary_dilation(component, structure=disk(radius + 2))
        expanded = connected_to_seed((expanded & roof_context) | component, component)
        expanded = ndimage.binary_closing(expanded, structure=disk(3))
        expanded = ndimage.binary_fill_holes(expanded)
        if is_building_component(expanded, min_area=70, max_area=26000):
            buildings |= expanded

    return clean_mask(buildings, close_size=3, min_area=80, fill_holes=True)


def extract_hardscape(
    hsv: np.ndarray,
    rgb_range: np.ndarray,
    site_extent: np.ndarray,
    water: np.ndarray,
    green: np.ndarray,
    buildings: np.ndarray,
) -> np.ndarray:
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    paved_light = (s < 0.16) & (v > 0.74) & (rgb_range < 82)
    paved_warm = (h > 0.05) & (h < 0.18) & (s > 0.06) & (s < 0.42) & (v > 0.42)
    paved_neutral = (s < 0.24) & (v > 0.36) & (v < 0.94) & (rgb_range < 98)

    building_buffer = ndimage.binary_dilation(buildings, structure=disk(4))
    road = (paved_light | paved_warm | paved_neutral) & site_extent & ~water & ~green & ~building_buffer
    road = ndimage.binary_opening(road, structure=np.ones((2, 2)))
    road = ndimage.binary_closing(road, structure=np.ones((5, 5)))
    road = ndimage.binary_closing(road, structure=np.ones((3, 15)))
    road = ndimage.binary_closing(road, structure=np.ones((15, 3)))
    road = clean_mask(road, close_size=4, min_area=180, fill_holes=True)
    return road


def extract_tree_circles(rgb: np.ndarray) -> list[tuple[float, float, float]]:
    hsv = mcolors.rgb_to_hsv(rgb / 255.0)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    dark_green = (h > 0.22) & (h < 0.42) & (s > 0.45) & (v > 0.18) & (v < 0.72)
    dark_green = clean_mask(dark_green, open_size=2, min_area=12)
    labels, count = ndimage.label(dark_green)
    circles: list[tuple[float, float, float]] = []

    for label_id in range(1, count + 1):
        component = labels == label_id
        area = int(component.sum())
        if not (18 <= area <= 600):
            continue

        ys, xs = np.where(component)
        width = int(xs.max() - xs.min() + 1)
        height = int(ys.max() - ys.min() + 1)
        if width > 40 or height > 40:
            continue
        aspect = max(width, height) / max(1, min(width, height))
        fill_ratio = area / max(1, width * height)
        if aspect > 1.6 or fill_ratio < 0.35:
            continue

        cx = float(xs.mean())
        cy = float(ys.mean())
        radius = max(width, height) / 2.0
        circles.append((cx, cy, radius))

    return circles


def segment_layers(rgb: np.ndarray) -> dict[str, np.ndarray]:
    hsv = mcolors.rgb_to_hsv(rgb / 255.0)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    rgb_range = rgb.max(axis=2) - rgb.min(axis=2)

    background = dominant_color(rgb)
    diff = rgb.astype(np.int32) - background.astype(np.int32)
    bg_distance = np.sqrt(np.sum(diff * diff, axis=2))
    non_background = clean_mask(bg_distance > 14, close_size=5, min_area=5000)

    water = (h > 0.44) & (h < 0.62) & (s > 0.18) & (v > 0.45)
    water = clean_mask(water, close_size=5, min_area=900, fill_holes=True)

    bright_green = (h > 0.18) & (h < 0.42) & (s > 0.18) & (v > 0.42)
    dark_green = (h > 0.18) & (h < 0.42) & (s > 0.28) & (v > 0.16) & (v < 0.74)
    green = clean_mask(bright_green | dark_green, close_size=4, min_area=280, fill_holes=True)
    green &= ~water

    paved_seed = ((h > 0.05) & (h < 0.18) & (s > 0.06) & (s < 0.45) & (v > 0.42)) | (
        (s < 0.22) & (v > 0.44) & (v < 0.95) & (rgb_range < 96)
    )
    site_seed = clean_mask((water | green | paved_seed) & non_background, close_size=7, min_area=16000, fill_holes=True)
    site_extent = ndimage.binary_dilation(site_seed, structure=np.ones((41, 41)))

    buildings = extract_buildings(hsv, rgb_range, site_extent, water, green)
    hardscape = extract_hardscape(hsv, rgb_range, site_extent, water, green, buildings)

    site = clean_mask(site_seed | hardscape | buildings, close_size=11, min_area=30000, fill_holes=True)

    return {
        "SITE_BOUNDARY": site,
        "WATER": water,
        "GREEN": green,
        "HARDSCAPE": hardscape,
        "BUILDING": buildings,
    }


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


def add_polylines(
    msp,
    layer: LayerSpec,
    mask: np.ndarray,
    image_height: int,
    coord_scale: float,
    dxf_version: str,
    simplify_factor: float,
) -> int:
    count = 0
    for loop in mask_to_loops(mask, max(0.2, layer.simplify * simplify_factor)):
        points = [(float(x * coord_scale), float((image_height - y) * coord_scale)) for x, y in loop]
        if dxf_version == "R12":
            msp.add_polyline2d(points, close=True, dxfattribs={"layer": layer.name})
        else:
            msp.add_lwpolyline(points, close=True, dxfattribs={"layer": layer.name})
        count += 1
    return count


def save_preview(rgb: np.ndarray, layers: dict[str, np.ndarray], tree_circles: list[tuple[float, float, float]], path: Path) -> None:
    preview = rgb.copy()
    overlays = {
        "WATER": np.array([0, 170, 255], dtype=np.uint8),
        "GREEN": np.array([60, 200, 80], dtype=np.uint8),
        "HARDSCAPE": np.array([200, 160, 80], dtype=np.uint8),
        "BUILDING": np.array([235, 235, 235], dtype=np.uint8),
    }

    for name, color in overlays.items():
        mask = layers[name]
        preview[mask] = (0.45 * preview[mask] + 0.55 * color).astype(np.uint8)

    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_subplot(111)
    ax.imshow(preview)
    for cx, cy, radius in tree_circles:
        circle = plt.Circle((cx, cy), radius, color="#107a2f", fill=False, linewidth=0.6)
        ax.add_patch(circle)
    ax.set_axis_off()
    fig.tight_layout(pad=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def build_dxf(
    layers: dict[str, np.ndarray],
    tree_circles: list[tuple[float, float, float]],
    output_path: Path,
    coord_scale: float,
    dxf_version: str,
    simplify_factor: float,
) -> dict[str, int]:
    doc = ezdxf.new(dxf_version)
    if dxf_version != "R12":
        doc.header["$INSUNITS"] = 0
    msp = doc.modelspace()

    for spec in LAYER_SPECS.values():
        if spec.name not in doc.layers:
            doc.layers.new(spec.name, dxfattribs={"color": spec.color})
    if "TREE" not in doc.layers:
        doc.layers.new("TREE", dxfattribs={"color": 3})

    image_height = next(iter(layers.values())).shape[0]
    stats: dict[str, int] = {}

    for key, spec in LAYER_SPECS.items():
        stats[key] = add_polylines(msp, spec, layers[key], image_height, coord_scale, dxf_version, simplify_factor)

    for cx, cy, radius in tree_circles:
        msp.add_circle(
            (float(cx * coord_scale), float((image_height - cy) * coord_scale)),
            float(radius * coord_scale),
            dxfattribs={"layer": "TREE"},
        )
    stats["TREE"] = len(tree_circles)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(output_path)
    return stats


def main() -> None:
    args = parse_args()
    image = Image.open(args.input).convert("RGB")
    full_rgb = np.array(image)
    cropped_rgb, bbox = crop_main_component(full_rgb)
    working_rgb, scale = resize_for_processing(cropped_rgb, args.max_dim)
    coord_scale = 1.0 / scale
    layers = segment_layers(working_rgb)
    tree_circles = extract_tree_circles(working_rgb)
    stats = build_dxf(layers, tree_circles, args.output, coord_scale, args.dxf_version, args.simplify_factor)

    if args.preview:
        save_preview(working_rgb, layers, tree_circles, args.preview)

    print(f"Input: {args.input}")
    print(f"Crop bbox: {bbox}")
    print(f"Processing scale: {scale:.4f}")
    print(f"Processing max_dim: {args.max_dim}")
    print(f"Simplify factor: {args.simplify_factor:.3f}")
    print(f"DXF version: {args.dxf_version}")
    print(f"Output: {args.output}")
    if args.preview:
        print(f"Preview: {args.preview}")
    print(f"Entities: {stats}")


if __name__ == "__main__":
    main()
