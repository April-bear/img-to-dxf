"""Convert a black-and-white hand-drawn engineering sketch to a layered DXF file.

Uses edge detection + Hough transforms (lines & circles) + contour analysis,
complementing the color-segmentation approach in vectorize_siteplan_to_dxf.py.
"""

from __future__ import annotations

import argparse
import io
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import ezdxf
import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image

matplotlib.use("Agg")

# ---------------------------------------------------------------------------
# Force UTF-8 stdout on Windows (GBK crashes on Unicode chars)
# ---------------------------------------------------------------------------
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Layer definitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SketchLayerSpec:
    name: str
    color: int  # ACI color index


SKETCH_LAYERS = {
    "SKETCH_OUTLINE": SketchLayerSpec("SKETCH_OUTLINE", 7),   # white – main part outlines
    "SKETCH_LINE":    SketchLayerSpec("SKETCH_LINE",    1),   # red   – straight lines
    "SKETCH_CIRCLE":  SketchLayerSpec("SKETCH_CIRCLE",  5),   # blue  – circles/holes
    "SKETCH_DETAIL":  SketchLayerSpec("SKETCH_DETAIL",  3),   # green – small features
    "SKETCH_REF":     SketchLayerSpec("SKETCH_REF",     8),   # gray  – all raw contours
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Convert a B&W engineering sketch image to a layered DXF base map."
    )
    p.add_argument("--input", required=True, type=Path, help="Source image (JPG/PNG).")
    p.add_argument("--output", required=True, type=Path, help="Destination DXF path.")
    p.add_argument("--preview", type=Path, help="Optional preview overlay image.")
    p.add_argument(
        "--dxf-version", default="R12",
        choices=["R12", "R2000", "R2004", "R2007", "R2010"],
        help="DXF version. Default R12 for AutoCAD 2008+ compatibility.",
    )
    p.add_argument("--max-dim", default=1600, type=int,
                   help="Max processing dimension in pixels.")
    p.add_argument("--threshold-block-size", default=25, type=int,
                   help="Adaptive threshold block size (odd, >=3). Default 25.")
    p.add_argument("--min-line-length", default=30, type=int,
                   help="HoughLinesP minimum line length. Default 30.")
    p.add_argument("--min-circle-radius", default=5, type=int,
                   help="HoughCircles minimum radius. Default 5.")
    p.add_argument("--max-circle-radius", default=100, type=int,
                   help="HoughCircles maximum radius. Default 100.")
    p.add_argument("--min-contour-area", default=500, type=int,
                   help="Minimum contour area to keep. Default 500.")
    p.add_argument("--simplify-factor", default=1.0, type=float,
                   help="Contour approximation strength. Lower = more detail.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def resize_for_processing(arr: np.ndarray, max_dim: int) -> tuple[np.ndarray, float]:
    """Down-sample so the longest side <= *max_dim*. Returns (resized, scale)."""
    h, w = arr.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return arr, 1.0
    scale = max_dim / longest
    new_w, new_h = int(w * scale), int(h * scale)
    img = Image.fromarray(arr)
    img = img.resize((new_w, new_h), Image.LANCZOS)
    return np.array(img), scale


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess(image: np.ndarray, block_size: int) -> np.ndarray:
    """Grayscale -> denoise -> adaptive threshold -> morphological open+close.

    Returns binary image: ink pixels = 255, paper = 0.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Bilateral filter: strong noise reduction while preserving edges
    denoised = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    # Validate block_size: must be odd and >= 3
    bs = max(3, block_size)
    if bs % 2 == 0:
        bs += 1

    # Higher C value (10) to ignore subtle paper texture
    binary = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        bs, 10,
    )

    # Open to remove small noise dots (erode then dilate)
    kernel_open = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)

    # Close to bridge small gaps in hand-drawn strokes (larger kernel)
    kernel_close = np.ones((5, 5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close)
    return binary


# ---------------------------------------------------------------------------
# Track A: Line detection
# ---------------------------------------------------------------------------

def detect_lines(binary: np.ndarray, min_length: int) -> list[tuple[int, int, int, int]]:
    """Detect straight line segments via HoughLinesP.

    Lines longer than 40% of image diagonal are discarded as spurious.
    """
    h, w = binary.shape[:2]
    max_len = 0.4 * math.hypot(w, h)

    lines_raw = cv2.HoughLinesP(
        binary, rho=1, theta=np.pi / 180,
        threshold=80, minLineLength=min_length, maxLineGap=8,
    )
    if lines_raw is None:
        return []
    result = []
    for l in lines_raw:
        x1, y1, x2, y2 = int(l[0][0]), int(l[0][1]), int(l[0][2]), int(l[0][3])
        if math.hypot(x2 - x1, y2 - y1) <= max_len:
            # Verify ink density along the line — reject ghost detections
            if _line_ink_density(binary, x1, y1, x2, y2) >= 0.3:
                result.append((x1, y1, x2, y2))
    return result


def _line_ink_density(binary: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                      num_samples: int = 30) -> float:
    """Sample pixels along a line and return fraction that are ink (255)."""
    h, w = binary.shape[:2]
    ink = 0
    for i in range(num_samples):
        t = i / max(num_samples - 1, 1)
        sx = int(x1 + t * (x2 - x1))
        sy = int(y1 + t * (y2 - y1))
        sx = max(0, min(w - 1, sx))
        sy = max(0, min(h - 1, sy))
        if binary[sy, sx] > 0:
            ink += 1
    return ink / num_samples


def _line_angle(x1: float, y1: float, x2: float, y2: float) -> float:
    """Angle in degrees [0, 180)."""
    a = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180
    return a


def _perp_distance(mx: float, my: float, angle_deg: float,
                   rx: float, ry: float) -> float:
    """Perpendicular distance from point (rx,ry) to line through (mx,my) at angle."""
    rad = math.radians(angle_deg)
    dx, dy = rx - mx, ry - my
    return abs(-math.sin(rad) * dx + math.cos(rad) * dy)


def merge_collinear_lines(
    lines: list[tuple[int, int, int, int]],
    angle_thresh: float = 5.0,
    dist_thresh: float = 10.0,
) -> list[tuple[int, int, int, int]]:
    """Merge nearly collinear line segments.

    Groups by angle, then merges segments within perpendicular distance
    *dist_thresh* by projecting endpoints onto the shared direction axis.
    """
    if not lines:
        return []

    # Represent each line with angle, midpoint, endpoints
    entries = []
    for x1, y1, x2, y2 in lines:
        ang = _line_angle(x1, y1, x2, y2)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        entries.append((ang, mx, my, x1, y1, x2, y2))

    # Sort by angle for bucket grouping
    entries.sort(key=lambda e: e[0])

    # Group by angle proximity
    groups: list[list[int]] = []
    used = [False] * len(entries)
    for i in range(len(entries)):
        if used[i]:
            continue
        group = [i]
        used[i] = True
        for j in range(i + 1, len(entries)):
            if used[j]:
                continue
            angle_diff = abs(entries[j][0] - entries[i][0])
            if angle_diff > 180 - angle_thresh:
                angle_diff = 180 - angle_diff
            if angle_diff <= angle_thresh:
                group.append(j)
                used[j] = True
        groups.append(group)

    merged = []
    for group in groups:
        if len(group) == 1:
            idx = group[0]
            merged.append((entries[idx][3], entries[idx][4],
                           entries[idx][5], entries[idx][6]))
            continue

        # Within this angle group, cluster by perpendicular distance
        group_entries = [entries[idx] for idx in group]
        avg_angle = np.mean([e[0] for e in group_entries])
        rad = math.radians(avg_angle)
        dx_dir, dy_dir = math.cos(rad), math.sin(rad)

        # Simple greedy clustering
        clustered = [False] * len(group_entries)
        for i in range(len(group_entries)):
            if clustered[i]:
                continue
            cluster = [i]
            clustered[i] = True
            mx_i, my_i = group_entries[i][1], group_entries[i][2]
            for j in range(i + 1, len(group_entries)):
                if clustered[j]:
                    continue
                mx_j, my_j = group_entries[j][1], group_entries[j][2]
                pdist = _perp_distance(mx_i, my_i, avg_angle, mx_j, my_j)
                if pdist <= dist_thresh:
                    cluster.append(j)
                    clustered[j] = True

            # Merge cluster: project all endpoints onto direction axis, keep extremes
            all_pts = []
            for ci in cluster:
                e = group_entries[ci]
                all_pts.extend([(e[3], e[4]), (e[5], e[6])])
            projections = [(px * dx_dir + py * dy_dir, px, py)
                           for px, py in all_pts]
            projections.sort(key=lambda t: t[0])
            p_min = projections[0]
            p_max = projections[-1]
            merged.append((int(round(p_min[1])), int(round(p_min[2])),
                           int(round(p_max[1])), int(round(p_max[2]))))

    return merged


# ---------------------------------------------------------------------------
# Track B: Circle detection
# ---------------------------------------------------------------------------

def detect_circles(
    binary: np.ndarray,
    min_radius: int,
    max_radius: int,
) -> list[tuple[float, float, float]]:
    """Detect circles via HoughCircles. Returns [(cx, cy, radius), ...]."""
    # HoughCircles works better on the inverted binary (white paper, dark ink)
    gray_for_hough = cv2.bitwise_not(binary)
    gray_for_hough = cv2.medianBlur(gray_for_hough, 5)

    circles = cv2.HoughCircles(
        gray_for_hough,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=25,
        param1=80,
        param2=45,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is None:
        return []
    return [(float(c[0]), float(c[1]), float(c[2])) for c in circles[0]]


# ---------------------------------------------------------------------------
# Track C: Contour detection + classification
# ---------------------------------------------------------------------------

def detect_contours(
    binary: np.ndarray,
    min_area: int,
    simplify_factor: float,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Extract and classify contours.

    Returns (outlines, details, all_raw):
      - outlines: large closed contours (area > 5000)
      - details: smaller non-circular contours
      - all_raw: all contours above min_area (for SKETCH_REF)
    """
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    outlines = []
    details = []
    all_raw = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        epsilon = 0.015 * cv2.arcLength(cnt, True) * simplify_factor
        approx = cv2.approxPolyDP(cnt, epsilon, closed=True)
        all_raw.append(approx)

        if area > 2000:
            outlines.append(approx)
        else:
            details.append(approx)

    return outlines, details, all_raw


def classify_circular_contours(
    contours: list[np.ndarray],
    circularity_thresh: float = 0.70,
) -> tuple[list[tuple[float, float, float]], list[np.ndarray]]:
    """Separate circular contours from non-circular ones.

    Returns (circles, remaining_contours).
    Circles are (cx, cy, radius) tuples.
    """
    circles = []
    remaining = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            remaining.append(cnt)
            continue

        circularity = 4 * math.pi * area / (perimeter * perimeter)
        if circularity >= circularity_thresh:
            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            circles.append((float(cx), float(cy), float(radius)))
        else:
            remaining.append(cnt)

    return circles, remaining


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

def _build_line_mask(
    lines: list[tuple[int, int, int, int]],
    shape: tuple[int, int],
    thickness: int = 6,
) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    for x1, y1, x2, y2 in lines:
        cv2.line(mask, (x1, y1), (x2, y2), 255, thickness)
    return mask


def _build_circle_mask(
    circles: list[tuple[float, float, float]],
    shape: tuple[int, int],
    thickness: int = 6,
) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    for cx, cy, r in circles:
        cv2.circle(mask, (int(cx), int(cy)), int(r), 255, thickness)
    return mask


def filter_contour_overlap(
    contours: list[np.ndarray],
    feature_mask: np.ndarray,
    overlap_thresh: float = 0.5,
) -> list[np.ndarray]:
    """Remove contours whose pixels mostly overlap with already-detected features."""
    kept = []
    for cnt in contours:
        tmp = np.zeros(feature_mask.shape, dtype=np.uint8)
        cv2.drawContours(tmp, [cnt], -1, 255, 2)
        total = np.count_nonzero(tmp)
        if total == 0:
            continue
        overlap = np.count_nonzero(tmp & feature_mask)
        if overlap / total < overlap_thresh:
            kept.append(cnt)
    return kept


# ---------------------------------------------------------------------------
# DXF output
# ---------------------------------------------------------------------------

def _flip_y(y: float, image_height: int) -> float:
    return float(image_height - y)


def build_dxf(
    lines: list[tuple[int, int, int, int]],
    circles: list[tuple[float, float, float]],
    outlines: list[np.ndarray],
    details: list[np.ndarray],
    all_raw: list[np.ndarray],
    image_height: int,
    coord_scale: float,
    dxf_version: str,
    output_path: Path,
) -> dict[str, int]:
    """Build and save DXF. Returns per-layer entity counts."""
    doc = ezdxf.new(dxf_version)
    if dxf_version != "R12":
        doc.header["$INSUNITS"] = 0
    msp = doc.modelspace()

    # Create layers
    for spec in SKETCH_LAYERS.values():
        if spec.name not in doc.layers:
            doc.layers.new(spec.name, dxfattribs={"color": spec.color})

    h = image_height
    s = coord_scale
    stats: dict[str, int] = {}

    # Lines
    for x1, y1, x2, y2 in lines:
        msp.add_line(
            (x1 * s, _flip_y(y1, h) * s),
            (x2 * s, _flip_y(y2, h) * s),
            dxfattribs={"layer": "SKETCH_LINE"},
        )
    stats["SKETCH_LINE"] = len(lines)

    # Circles
    for cx, cy, r in circles:
        msp.add_circle(
            (cx * s, _flip_y(cy, h) * s),
            r * s,
            dxfattribs={"layer": "SKETCH_CIRCLE"},
        )
    stats["SKETCH_CIRCLE"] = len(circles)

    # Outlines (closed polylines)
    stats["SKETCH_OUTLINE"] = _add_contours_as_polylines(
        msp, outlines, "SKETCH_OUTLINE", h, s, dxf_version, closed=True,
    )

    # Details (closed polylines)
    stats["SKETCH_DETAIL"] = _add_contours_as_polylines(
        msp, details, "SKETCH_DETAIL", h, s, dxf_version, closed=True,
    )

    # Raw reference
    stats["SKETCH_REF"] = _add_contours_as_polylines(
        msp, all_raw, "SKETCH_REF", h, s, dxf_version, closed=True,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(output_path)
    return stats


def _add_contours_as_polylines(
    msp,
    contours: list[np.ndarray],
    layer_name: str,
    image_height: int,
    coord_scale: float,
    dxf_version: str,
    closed: bool = True,
) -> int:
    count = 0
    for cnt in contours:
        pts = np.squeeze(cnt, axis=1) if cnt.ndim == 3 else cnt
        if len(pts) < 3:
            continue
        points = [
            (float(p[0] * coord_scale), float(_flip_y(p[1], image_height) * coord_scale))
            for p in pts
        ]
        if dxf_version == "R12":
            msp.add_polyline2d(points, close=closed, dxfattribs={"layer": layer_name})
        else:
            msp.add_lwpolyline(points, close=closed, dxfattribs={"layer": layer_name})
        count += 1
    return count


# ---------------------------------------------------------------------------
# Preview
# ---------------------------------------------------------------------------

def save_preview(
    rgb: np.ndarray,
    lines: list[tuple[int, int, int, int]],
    circles: list[tuple[float, float, float]],
    outlines: list[np.ndarray],
    details: list[np.ndarray],
    path: Path,
) -> None:
    """Draw detected features on the original image and save."""
    preview = rgb.copy()

    # Outlines in white
    cv2.drawContours(preview, outlines, -1, (255, 255, 255), 2)

    # Details in green
    cv2.drawContours(preview, details, -1, (0, 200, 0), 1)

    # Lines in red
    for x1, y1, x2, y2 in lines:
        cv2.line(preview, (x1, y1), (x2, y2), (255, 50, 50), 2)

    # Circles in blue
    for cx, cy, r in circles:
        cv2.circle(preview, (int(cx), int(cy)), int(r), (50, 50, 255), 2)

    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_subplot(111)
    ax.imshow(preview)
    ax.set_axis_off()
    fig.tight_layout(pad=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # Load & resize
    image = Image.open(args.input).convert("RGB")
    full_rgb = np.array(image)
    working_rgb, scale = resize_for_processing(full_rgb, args.max_dim)
    coord_scale = 1.0 / scale
    h_img = working_rgb.shape[0]

    # Preprocess
    binary = preprocess(working_rgb, args.threshold_block_size)

    # Track A: Lines
    raw_lines = detect_lines(binary, args.min_line_length)
    merged_lines = merge_collinear_lines(raw_lines)
    # Post-merge ink density filter — catch merged ghost lines spanning empty space
    lines = [
        ln for ln in merged_lines
        if _line_ink_density(binary, ln[0], ln[1], ln[2], ln[3]) >= 0.3
    ]

    # Track B: Circles (Hough)
    hough_circles = detect_circles(binary, args.min_circle_radius, args.max_circle_radius)

    # Track C: Contours
    outlines, details, all_raw = detect_contours(
        binary, args.min_contour_area, args.simplify_factor,
    )

    # Extract circular contours from details and merge with Hough circles
    contour_circles, details = classify_circular_contours(details)
    all_circles = hough_circles + contour_circles

    # Deduplicate: suppress contour segments that overlap Hough detections
    # Outlines use high threshold (0.85) — they naturally share edges with Hough lines
    # Details use lower threshold (0.5) — small fragments are likely true duplicates
    feature_mask = _build_line_mask(lines, binary.shape)
    feature_mask |= _build_circle_mask(all_circles, binary.shape)
    outlines = filter_contour_overlap(outlines, feature_mask, overlap_thresh=0.85)
    details = filter_contour_overlap(details, feature_mask, overlap_thresh=0.5)

    # Build DXF
    stats = build_dxf(
        lines, all_circles, outlines, details, all_raw,
        h_img, coord_scale, args.dxf_version, args.output,
    )

    # Preview
    if args.preview:
        save_preview(working_rgb, lines, all_circles, outlines, details, args.preview)

    # Report
    total = sum(stats.values())
    print(f"Input: {args.input}")
    print(f"Image size: {full_rgb.shape[1]}x{full_rgb.shape[0]}")
    print(f"Processing scale: {scale:.4f}")
    print(f"DXF version: {args.dxf_version}")
    print(f"Output: {args.output}")
    if args.preview:
        print(f"Preview: {args.preview}")
    print(f"Hough lines (raw): {len(raw_lines)} -> merged: {len(lines)}")
    print(f"Hough circles: {len(hough_circles)}, contour circles: {len(contour_circles)}")
    print(f"Entities per layer: {stats}")
    print(f"Total entities: {total}")


if __name__ == "__main__":
    main()
