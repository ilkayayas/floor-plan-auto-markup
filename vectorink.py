"""Vector-informed ink mask.

Instead of thresholding rendered pixels (fragile: hairline strokes
antialias to near-white, colors have arbitrary luma), draw the PDF's own
vector items onto a clean raster. Per stroke color we compute segment
statistics; colors whose segments are mostly short (text, dashes, hatch
ticks, dimension furniture) are excluded from the structural mask by
default. The caller can override the included color set.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np
import fitz


def _flatten(items, zoom):
    """Yield (pts, kind) polylines in pixel space for each path item."""
    for it in items:
        k = it[0]
        if k == "l":
            p1, p2 = it[1], it[2]
            yield np.array([[p1.x, p1.y], [p2.x, p2.y]]) * zoom, "l"
        elif k == "re":
            r = it[1]
            yield np.array([[r.x0, r.y0], [r.x1, r.y0], [r.x1, r.y1],
                            [r.x0, r.y1], [r.x0, r.y0]]) * zoom, "re"
        elif k == "qu":
            q = it[1]
            yield np.array([[q.ul.x, q.ul.y], [q.ur.x, q.ur.y],
                            [q.lr.x, q.lr.y], [q.ll.x, q.ll.y],
                            [q.ul.x, q.ul.y]]) * zoom, "qu"
        elif k == "c":
            p0, p1, p2, p3 = it[1], it[2], it[3], it[4]
            ts = np.linspace(0, 1, 12)
            pts = [((1 - t) ** 3 * np.array([p0.x, p0.y])
                    + 3 * (1 - t) ** 2 * t * np.array([p1.x, p1.y])
                    + 3 * (1 - t) * t ** 2 * np.array([p2.x, p2.y])
                    + t ** 3 * np.array([p3.x, p3.y])) for t in ts]
            yield np.array(pts) * zoom, "c"


@dataclass
class ColorStat:
    color: tuple
    n_items: int
    median_len_pt: float
    included: bool


def analyze_vectors(page: fitz.Page):
    """Group path items by stroke color, measure segment lengths in points."""
    groups = {}
    for d in page.get_drawings():
        col = d.get("color")
        key = tuple(round(c, 2) for c in col) if col else ("fill",)
        g = groups.setdefault(key, {"lens": [], "draws": []})
        g["draws"].append(d)
        for it in d["items"]:
            if it[0] == "l":
                g["lens"].append(abs(it[2] - it[1]))
            elif it[0] == "re":
                r = it[1]
                g["lens"].append(max(r.width, r.height))
            elif it[0] in ("c", "qu"):
                g["lens"].append(12.0)  # curves and quads count as mid length
    stats = []
    for key, g in groups.items():
        med = float(np.median(g["lens"])) if g["lens"] else 0.0
        stats.append(ColorStat(color=key, n_items=len(g["lens"]),
                               median_len_pt=med, included=False))
    if not stats:
        return [], groups
    # auto rule: structural colors have long median segments; always keep
    # the single busiest color as a safety net (walls dominate path counts
    # in most CAD exports)
    busiest = max(stats, key=lambda s: s.n_items)
    for s in stats:
        s.included = s.median_len_pt >= 9.0 or s is busiest
    return stats, groups


def vector_ink(page: fitz.Page, zoom: float, shape,
               include_colors=None, min_seg_px=0):
    """Rasterize selected vector items into a crisp binary ink mask."""
    stats, groups = analyze_vectors(page)
    if include_colors is None:
        include_colors = {s.color for s in stats if s.included}
    mask = np.zeros(shape[:2], np.uint8)
    for key, g in groups.items():
        if key not in include_colors and key != ("fill",):
            continue
        for d in g["draws"]:
            th = max(2, int(round((d.get("width") or 0) * zoom)))
            filled = d.get("fill") is not None and \
                sum(d["fill"]) < 2.9 if d.get("fill") else False
            for pts, kind in _flatten(d["items"], zoom):
                ip = pts.astype(np.int32).reshape(-1, 1, 2)
                if kind == "l" and min_seg_px > 0:
                    if np.linalg.norm(pts[1] - pts[0]) < min_seg_px:
                        continue
                if filled and kind in ("re", "qu"):
                    cv2.fillPoly(mask, [ip], 255)
                else:
                    cv2.polylines(mask, [ip], False, 255, th)
    return mask, stats


def has_usable_vectors(page: fitz.Page, min_items=25) -> bool:
    return len(page.get_drawings()) >= min_items


def per_color_masks(page: fitz.Page, zoom: float, shape, top_k=8):
    """Rasterize each of the busiest stroke colors into its own mask.

    Returns (color_masks dict, fill_mask, stats sorted by item count desc).
    Colors beyond top_k are merged into a single ('rest',) mask.
    """
    stats, groups = analyze_vectors(page)
    stats.sort(key=lambda s: -s.n_items)
    main = {s.color for s in stats[:top_k]}
    masks = {}
    fill_mask = np.zeros(shape[:2], np.uint8)

    def target(key):
        k = key if key in main else ("rest",)
        if k not in masks:
            masks[k] = np.zeros(shape[:2], np.uint8)
        return masks[k]

    for key, g in groups.items():
        if key == ("fill",):
            continue
        m = target(key)
        for d in g["draws"]:
            th = max(2, int(round((d.get("width") or 0) * zoom)))
            fl = d.get("fill")
            filled = fl is not None and sum(fl) < 2.9
            for pts, kind in _flatten(d["items"], zoom):
                ip = pts.astype(np.int32).reshape(-1, 1, 2)
                if filled and kind in ("re", "qu"):
                    cv2.fillPoly(fill_mask, [ip], 255)
                else:
                    cv2.polylines(m, [ip], False, 255, th)
    return masks, fill_mask, stats


def build_ink(page: fitz.Page, zoom: float, shape, include_keys=None):
    """Single source of truth for the structural ink mask.

    include_keys: set of color keys as returned by per_color_masks
    (real color tuples plus optional ('rest',)). None = everything.
    Fills are always included. Returns (ink, stats, available_keys).
    """
    masks, fill_mask, stats = per_color_masks(page, zoom, shape)
    if include_keys is None:
        include_keys = set(masks.keys())
    ink = fill_mask.copy()
    for k, m in masks.items():
        if k in include_keys:
            ink |= m
    return ink, stats, set(masks.keys())
