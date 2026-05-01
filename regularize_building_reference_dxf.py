from __future__ import annotations

import argparse
import math
from pathlib import Path

import ezdxf
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


RAW_LAYER = "AI_REF_BUILDING_RAW"
TARGET_LAYER = "AI_REF_BUILDING"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regularize AI_REF_BUILDING polylines into straighter tracing references.")
    parser.add_argument("--input", required=True, type=Path, help="Source tracing workboard DXF.")
    parser.add_argument("--output", required=True, type=Path, help="Destination DXF path.")
    parser.add_argument("--source-image", type=Path, help="Original site plan image used to validate building candidates.")
    parser.add_argument(
        "--keep-original-layer",
        default=RAW_LAYER,
        help="Layer name used to preserve the original AI building references.",
    )
    return parser.parse_args()


def points_from_polyline(entity) -> np.ndarray:
    pts = np.array([(point.x, point.y) for point in entity.points()], dtype=float)
    if len(pts) > 1 and np.linalg.norm(pts[0] - pts[-1]) < 1e-6:
        pts = pts[:-1]
    return pts


def polygon_area(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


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


def dedupe_points(points: np.ndarray, tolerance: float = 1.2) -> np.ndarray:
    if len(points) == 0:
        return points

    result = [points[0]]
    for point in points[1:]:
        if np.linalg.norm(point - result[-1]) >= tolerance:
            result.append(point)
    out = np.array(result, dtype=float)
    if len(out) > 1 and np.linalg.norm(out[0] - out[-1]) < tolerance:
        out = out[:-1]
    return out


def remove_short_segments(points: np.ndarray, tolerance: float = 2.5) -> np.ndarray:
    if len(points) < 4:
        return points

    changed = True
    out = points.copy()
    while changed and len(out) >= 4:
        changed = False
        keep = np.ones(len(out), dtype=bool)
        for idx in range(len(out)):
            prev_pt = out[idx - 1]
            cur_pt = out[idx]
            nxt_pt = out[(idx + 1) % len(out)]
            if np.linalg.norm(cur_pt - prev_pt) < tolerance:
                keep[idx] = False
                changed = True
                continue
            if np.linalg.norm(nxt_pt - cur_pt) < tolerance:
                keep[(idx + 1) % len(out)] = False
                changed = True
        out = out[keep]
    return out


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


def simplify_closed_polygon(points: np.ndarray, epsilon: float = 2.2) -> np.ndarray:
    if len(points) < 4:
        return points

    ring = np.vstack([points, points[0]])
    simplified = rdp(ring, epsilon)
    if len(simplified) > 1 and np.linalg.norm(simplified[0] - simplified[-1]) < 1e-6:
        simplified = simplified[:-1]
    return simplified


def dominant_orientation(points: np.ndarray) -> tuple[float, float]:
    segments = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(segments, axis=1)
    valid = lengths > 1.0
    segments = segments[valid]
    lengths = lengths[valid]
    if len(segments) == 0:
        return 0.0, 0.0

    angles = np.mod(np.arctan2(segments[:, 1], segments[:, 0]), math.pi / 2)
    bins = np.linspace(0.0, math.pi / 2, 181)
    hist, edges = np.histogram(angles, bins=bins, weights=lengths)
    idx = int(hist.argmax())
    theta = 0.5 * (edges[idx] + edges[idx + 1])

    axis_angles = np.mod(angles - theta, math.pi / 2)
    deviation = np.minimum(axis_angles, math.pi / 2 - axis_angles)
    axis_ratio = float(lengths[deviation <= math.radians(16)].sum() / lengths.sum())
    return theta, axis_ratio


def rotate(points: np.ndarray, theta: float, origin: np.ndarray) -> np.ndarray:
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    centered = points - origin
    rotated = np.empty_like(centered)
    rotated[:, 0] = centered[:, 0] * cos_t - centered[:, 1] * sin_t
    rotated[:, 1] = centered[:, 0] * sin_t + centered[:, 1] * cos_t
    return rotated + origin


def mask_to_edges(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    edges: dict[tuple[int, int], list[tuple[int, int]]] = {}
    rows, cols = mask.shape
    for row in range(rows):
        for col in range(cols):
            if not mask[row, col]:
                continue
            if row == 0 or not mask[row - 1, col]:
                edges.setdefault((col, row), []).append((col + 1, row))
            if col == cols - 1 or not mask[row, col + 1]:
                edges.setdefault((col + 1, row), []).append((col + 1, row + 1))
            if row == rows - 1 or not mask[row + 1, col]:
                edges.setdefault((col + 1, row + 1), []).append((col, row + 1))
            if col == 0 or not mask[row, col - 1]:
                edges.setdefault((col, row + 1), []).append((col, row))

    loops: list[list[tuple[int, int]]] = []
    while edges:
        start = next(iter(edges))
        current = start
        loop = [start]
        guard = 0
        while True:
            guard += 1
            if guard > 100000:
                break
            next_options = edges.get(current)
            if not next_options:
                break
            nxt = next_options.pop()
            if not next_options:
                edges.pop(current, None)
            current = nxt
            if current == start:
                loop.append(current)
                loops.append(loop)
                break
            loop.append(current)
    return loops


def remove_collinear(points: np.ndarray, tolerance: float = 1e-6) -> np.ndarray:
    if len(points) < 4:
        return points

    changed = True
    out = points.copy()
    while changed and len(out) >= 4:
        changed = False
        keep: list[np.ndarray] = []
        count = len(out)
        for idx in range(count):
            prev_pt = out[idx - 1]
            cur_pt = out[idx]
            nxt_pt = out[(idx + 1) % count]
            vec1 = cur_pt - prev_pt
            vec2 = nxt_pt - cur_pt
            cross = abs(vec1[0] * vec2[1] - vec1[1] * vec2[0])
            if cross <= tolerance and np.dot(vec1, vec2) >= 0:
                changed = True
                continue
            keep.append(cur_pt)
        out = np.array(keep, dtype=float)
    return out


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
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    red = mask & (maxc == r)
    green = mask & (maxc == g)
    blue = mask & (maxc == b)

    hue[red] = ((g[red] - b[red]) / deltac[red]) % 6.0
    hue[green] = ((b[green] - r[green]) / deltac[green]) + 2.0
    hue[blue] = ((r[blue] - g[blue]) / deltac[blue]) + 4.0
    hue = (hue / 6.0) % 1.0

    return np.stack([hue, sat, val], axis=2)


def polygon_mask(points: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    image = Image.new("1", size, 0)
    draw = ImageDraw.Draw(image)
    draw.polygon([(float(x), float(y)) for x, y in points], fill=1, outline=1)
    return np.array(image, dtype=bool)


def building_image_score(points: np.ndarray, cropped_rgb: np.ndarray, cropped_hsv: np.ndarray) -> tuple[float, float]:
    min_x = max(0, int(math.floor(points[:, 0].min())) - 1)
    min_y = max(0, int(math.floor(points[:, 1].min())) - 1)
    max_x = min(cropped_rgb.shape[1] - 1, int(math.ceil(points[:, 0].max())) + 1)
    max_y = min(cropped_rgb.shape[0] - 1, int(math.ceil(points[:, 1].max())) + 1)
    if max_x - min_x < 3 or max_y - min_y < 3:
        return 0.0, 0.0

    local_points = points - np.array([min_x, min_y], dtype=float)
    mask = polygon_mask(local_points, (max_x - min_x + 1, max_y - min_y + 1))
    if not mask.any():
        return 0.0, 0.0

    rgb = cropped_rgb[min_y : max_y + 1, min_x : max_x + 1]
    hsv = cropped_hsv[min_y : max_y + 1, min_x : max_x + 1]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    rgb_range = rgb.max(axis=2) - rgb.min(axis=2)

    bright_roof = (s < 0.18) & (v > 0.74) & (rgb_range < 90)
    mid_roof = (s < 0.25) & (v > 0.52) & (v < 0.92) & (rgb_range < 105)

    bright_score = float(bright_roof[mask].mean())
    roof_score = float((bright_roof | mid_roof)[mask].mean())
    return roof_score, bright_score


def should_keep_candidate(
    points: np.ndarray,
    mode: str,
    cropped_rgb: np.ndarray | None,
    cropped_hsv: np.ndarray | None,
) -> bool:
    area = polygon_area(points)
    if area < 140.0:
        return False
    x_span = points[:, 0].max() - points[:, 0].min()
    y_span = points[:, 1].max() - points[:, 1].min()
    if min(x_span, y_span) < 6.0:
        return False

    segments = np.roll(points, -1, axis=0) - points
    perimeter = float(np.linalg.norm(segments, axis=1).sum())
    box_area = max(1.0, x_span * y_span)
    fill_ratio = float(area / box_area)
    compactness = float(4.0 * math.pi * area / max(1.0, perimeter * perimeter))
    if compactness < 0.12 and fill_ratio < 0.16:
        return False

    if cropped_rgb is None or cropped_hsv is None:
        return True

    roof_score, bright_score = building_image_score(points, cropped_rgb, cropped_hsv)
    if mode == "regularized":
        return roof_score >= 0.22 or bright_score >= 0.10
    return roof_score >= 0.28 or bright_score >= 0.14


def orthogonalize_polygon(points: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    points = dedupe_points(points)
    points = remove_short_segments(points)
    points = simplify_closed_polygon(points)
    if len(points) < 4 or polygon_area(points) < 80.0:
        return points, {"mode": "keep", "axis_ratio": 0.0}

    centroid = points.mean(axis=0)
    theta, axis_ratio = dominant_orientation(points)
    if axis_ratio < 0.58:
        return points, {"mode": "keep", "axis_ratio": axis_ratio}

    rotated = rotate(points, -theta, centroid)
    min_xy = rotated.min(axis=0)
    max_xy = rotated.max(axis=0)
    span = max_xy - min_xy
    if span.min() < 4.0:
        return points, {"mode": "keep", "axis_ratio": axis_ratio}

    scale = 2.0
    padding = 4
    width = max(8, int(math.ceil(span[0] * scale)) + padding * 2 + 2)
    height = max(8, int(math.ceil(span[1] * scale)) + padding * 2 + 2)
    image = Image.new("1", (width, height), 0)
    draw = ImageDraw.Draw(image)
    raster_points = [
        (
            float((pt[0] - min_xy[0]) * scale + padding),
            float((pt[1] - min_xy[1]) * scale + padding),
        )
        for pt in rotated
    ]
    draw.polygon(raster_points, fill=1, outline=1)
    mask = np.array(image, dtype=bool)
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3)))
    mask = ndimage.binary_fill_holes(mask)

    loops = mask_to_edges(mask)
    if not loops:
        return points, {"mode": "keep", "axis_ratio": axis_ratio}

    best_loop = max(loops, key=len)
    loop = np.array(best_loop[:-1], dtype=float)
    loop = remove_collinear(loop)
    if len(loop) < 4:
        return points, {"mode": "keep", "axis_ratio": axis_ratio}

    local = np.empty_like(loop)
    local[:, 0] = loop[:, 0] / scale + min_xy[0] - padding / scale
    local[:, 1] = loop[:, 1] / scale + min_xy[1] - padding / scale
    regularized = rotate(local, theta, centroid)
    regularized = dedupe_points(regularized, tolerance=1.0)
    regularized = remove_short_segments(regularized, tolerance=2.0)
    regularized = remove_collinear(regularized, tolerance=0.05)
    if len(regularized) < 4 or polygon_area(regularized) < 80.0:
        return points, {"mode": "keep", "axis_ratio": axis_ratio}
    return regularized, {"mode": "regularized", "axis_ratio": axis_ratio}


def ensure_layer(doc: ezdxf.EzDxfDocument, name: str, color: int) -> None:
    if name not in doc.layers:
        doc.layers.new(name, dxfattribs={"color": color})
    else:
        doc.layers.get(name).dxf.color = color


def main() -> None:
    args = parse_args()
    doc = ezdxf.readfile(args.input)
    ensure_layer(doc, args.keep_original_layer, 253)
    ensure_layer(doc, TARGET_LAYER, 30)

    cropped_rgb = None
    cropped_hsv = None
    if args.source_image:
        full_rgb = np.array(Image.open(args.source_image).convert("RGB"))
        cropped_rgb, _ = crop_main_component(full_rgb)
        cropped_hsv = rgb_to_hsv(cropped_rgb)

    msp = doc.modelspace()
    original_entities = [entity for entity in list(msp) if entity.dxf.layer == TARGET_LAYER and entity.dxftype() == "POLYLINE"]

    for entity in original_entities:
        entity.dxf.layer = args.keep_original_layer
        entity.dxf.color = 8

    kept = 0
    regularized_count = 0
    emitted = 0
    dropped = 0
    vertex_before = 0
    vertex_after = 0

    for entity in original_entities:
        points = points_from_polyline(entity)
        vertex_before += len(points)
        if len(points) < 4:
            continue
        regularized, meta = orthogonalize_polygon(points)
        vertex_after += len(regularized)
        if meta["mode"] == "regularized":
            regularized_count += 1
        else:
            kept += 1

        if not should_keep_candidate(regularized, meta["mode"], cropped_rgb, cropped_hsv):
            dropped += 1
            continue

        msp.add_polyline2d(
            [(float(x), float(y)) for x, y in regularized],
            close=True,
            dxfattribs={"layer": TARGET_LAYER, "color": 256},
        )
        emitted += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(args.output)

    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Processed buildings: {len(original_entities)}")
    print(f"Regularized buildings: {regularized_count}")
    print(f"Kept original-like buildings: {kept}")
    print(f"Emitted buildings: {emitted}")
    print(f"Dropped buildings: {dropped}")
    print(f"Vertices before: {vertex_before}")
    print(f"Vertices after: {vertex_after}")
    print(f"Original layer backup: {args.keep_original_layer}")


if __name__ == "__main__":
    main()
