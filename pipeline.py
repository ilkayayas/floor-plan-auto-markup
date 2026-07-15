"""
Floor plan markup pipeline.

Takes a CAD-exported PDF, detects enclosed rooms on each page, then writes
an X marker at every room center and an outlet symbol near every room corner
onto a separate, toggleable PDF layer (Optional Content Group).

Detection is raster based:
  render page -> erase text (if a text layer exists) -> binarize ink ->
  dilate to seal door gaps -> connected components of free space = rooms ->
  polygon simplification -> centers via distance transform, corners via
  interior-angle filtering.

No ML, CPU only, fully deterministic.
"""

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
import fitz  # PyMuPDF

import vectorink
import rfrooms

LAYER_NAME = "Elektro-Markup"
RED = (0.85, 0.05, 0.05)


@dataclass
class Params:
    dpi: int = 200                 # render resolution
    ink_thresh: int = 250          # min RGB channel < thresh counts as ink
    gap_close_px: int = 0          # ink dilation radius; 0 = auto (1.5% of short page side)
    speck_px: int = 30             # remove ink specks smaller than this area (text-as-curves noise)
    min_area_frac: float = 0.0025  # min room area as fraction of page pixels
    max_area_frac: float = 0.45    # rooms above this fraction are flagged as leaks (still drawn)
    simplify_frac: float = 0.012   # approxPolyDP epsilon as fraction of contour perimeter
    angle_lo: float = 55.0         # accepted interior corner angle range (degrees)
    angle_hi: float = 125.0
    min_edge_px: int = 18          # both edges at a corner must be at least this long
    inset_px: int = 10             # symbol inset from corner along the bisector
    x_size_pt: float = 9.0         # half length of the X marker, PDF points
    sym_r_pt: float = 4.0          # outlet symbol radius, PDF points
    max_rooms: int = 80            # safety cap per page
    wall_colors: object = None     # None = auto per page; else set of color tuples
    min_seg_frac: float = 0.35     # drop stroke segments shorter than this * gap (kills dashes)
    # --- Roboflow room-segmentation engine ---
    use_roboflow: bool = False     # True = detect rooms with the Roboflow model
    rf_model: str = "room-segmentation-model/2"
    rf_api_url: str = "https://serverless.roboflow.com"
    rf_conf: float = 0.30          # drop room predictions below this confidence
    rf_max_px: int = 1024          # long side of the render sent to the model


@dataclass
class Room:
    center_px: tuple
    corners_px: list               # list of (corner_point, inset_symbol_point)
    contour_px: np.ndarray
    area_px: float
    leak_suspect: bool = False


@dataclass
class PageResult:
    page_index: int
    zoom: float
    rooms: list = field(default_factory=list)
    render_bgr: Optional[np.ndarray] = None
    auto_info: str = ""


# ---------------------------------------------------------------- raster side

def render_page(page: fitz.Page, dpi: int):
    zoom = dpi / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img, zoom


def erase_text(gray: np.ndarray, page: fitz.Page, zoom: float, pad: int = 2):
    """White out every text word using the PDF's own text boxes."""
    words = page.get_text("words")
    for w in words:
        x0, y0, x1, y1 = (int(v * zoom) for v in w[:4])
        cv2.rectangle(gray, (x0 - pad, y0 - pad), (x1 + pad, y1 + pad), 255, -1)
    return len(words)


def to_mono(img_bgr: np.ndarray) -> np.ndarray:
    """Distance-from-white channel that sees colored and hairline strokes.

    Any colored stroke (cyan, yellow, magenta, light gray) pulls at least one
    channel below white, and antialiased hairlines keep a light tint, so the
    per-pixel min channel is a far more generic ink signal than luma.
    Handles inverted (dark background) exports by flipping first.
    """
    border = np.concatenate([img_bgr[0, :].ravel(), img_bgr[-1, :].ravel(),
                             img_bgr[:, 0].ravel(), img_bgr[:, -1].ravel()])
    if np.median(border) < 128:
        img_bgr = 255 - img_bgr
    return img_bgr.min(axis=2).astype(np.uint8)


def despeckle(ink: np.ndarray, p: Params):
    if p.speck_px <= 0:
        return ink
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros_like(ink)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= p.speck_px:
            keep[lab == i] = 255
    return keep


def ink_mask(gray: np.ndarray, p: Params):
    ink = (gray < p.ink_thresh).astype(np.uint8) * 255
    # consolidate sub-pixel hairlines so double lines and hatches connect
    ink = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return despeckle(ink, p)


def resolve_gap(p: Params, shape) -> int:
    if p.gap_close_px > 0:
        return p.gap_close_px
    return max(6, int(round(0.015 * min(shape[:2]))))


def sealed_ink(ink: np.ndarray, p: Params):
    g = resolve_gap(p, ink.shape)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1))
    return cv2.dilate(ink, k)


def _room_geometry(mask: np.ndarray, p: Params):
    """Center, simplified contour and filtered corners for one room mask."""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    _, _, _, max_loc = cv2.minMaxLoc(dist)
    center = max_loc

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    eps = p.simplify_frac * cv2.arcLength(cnt, True)
    poly = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2).astype(np.float64)
    if len(poly) < 3:
        return None

    h, w = mask.shape
    corners = []
    n = len(poly)
    g = resolve_gap(p, mask.shape)
    min_edge = max(p.min_edge_px, int(0.75 * g))
    for i in range(n):
        pt = poly[i]
        a = poly[(i - 1) % n] - pt
        b = poly[(i + 1) % n] - pt
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        if la < min_edge or lb < min_edge:
            continue
        cosang = np.clip(np.dot(a, b) / (la * lb), -1.0, 1.0)
        ang = np.degrees(np.arccos(cosang))
        if not (p.angle_lo <= ang <= p.angle_hi):
            continue
        bis = a / la + b / lb
        nb = np.linalg.norm(bis)
        if nb < 1e-6:
            continue
        bis /= nb
        cand = pt + bis * p.inset_px
        x, y = int(round(cand[0])), int(round(cand[1]))
        if not (0 <= x < w and 0 <= y < h) or mask[y, x] == 0:
            cand = pt - bis * p.inset_px
            x, y = int(round(cand[0])), int(round(cand[1]))
            if not (0 <= x < w and 0 <= y < h) or mask[y, x] == 0:
                continue
        corners.append((ang, (float(pt[0]), float(pt[1])),
                        (float(cand[0]), float(cand[1]))))

    # dedupe corners closer than ~1.5 sealing radii, prefer the squarer one
    corners.sort(key=lambda c: abs(c[0] - 90.0))
    kept = []
    lim2 = (1.2 * g) ** 2
    for ang, cp, sp in corners:
        if all((cp[0] - k[0][0]) ** 2 + (cp[1] - k[0][1]) ** 2 > lim2 for k in kept):
            kept.append((cp, sp))

    return center, kept, poly


def _recover(mask: np.ndarray, ink: np.ndarray, p: Params):
    """Grow the shrunken room mask back until it meets real ink."""
    g = resolve_gap(p, mask.shape)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1))
    grown = cv2.dilate(mask, k)
    return cv2.bitwise_and(grown, cv2.bitwise_not(ink))


def detect_rooms_auto(ink: np.ndarray, p: Params):
    walls = sealed_ink(ink, p)
    free = cv2.bitwise_not(walls)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    h, w = free.shape
    page_px = h * w
    border = set(np.unique(np.concatenate(
        [lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]])))

    rooms = []
    order = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    for i in order:
        if i in border:
            continue
        area = stats[i, cv2.CC_STAT_AREA]
        if area < p.min_area_frac * page_px:
            continue
        mask = _recover((lab == i).astype(np.uint8) * 255, ink, p)
        geo = _room_geometry(mask, p)
        if geo is None:
            continue
        center, corners, poly = geo
        rooms.append(Room(center_px=center, corners_px=corners,
                          contour_px=poly, area_px=float(area),
                          leak_suspect=area > p.max_area_frac * page_px))
        if len(rooms) >= p.max_rooms:
            break
    return rooms


def detect_rooms_seeded(ink: np.ndarray, seeds, p: Params):
    """Flood fill the free space from user-clicked seed points."""
    walls = sealed_ink(ink, p)
    free = (cv2.bitwise_not(walls) > 0).astype(np.uint8)
    h, w = free.shape
    taken = np.zeros((h, w), np.uint8)

    rooms = []
    for sx, sy in seeds:
        sx, sy = int(round(sx)), int(round(sy))
        if not (0 <= sx < w and 0 <= sy < h):
            continue
        if free[sy, sx] == 0:
            # nudge to nearest free pixel in a small window
            win = 15
            ys, xs = np.where(free[max(0, sy - win):sy + win, max(0, sx - win):sx + win] > 0)
            if len(xs) == 0:
                continue
            j = np.argmin((xs - win) ** 2 + (ys - win) ** 2)
            sx = max(0, sx - win) + int(xs[j])
            sy = max(0, sy - win) + int(ys[j])
        if taken[sy, sx]:
            continue
        ff_mask = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill(free.copy(), ff_mask, (sx, sy), 1,
                      flags=4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8))
        mask = ff_mask[1:-1, 1:-1]
        taken |= mask
        mask255 = _recover((mask > 0).astype(np.uint8) * 255, ink, p)
        geo = _room_geometry(mask255, p)
        if geo is None:
            continue
        center, corners, poly = geo
        area = float(mask.sum() / 255)
        rooms.append(Room(center_px=center, corners_px=corners,
                          contour_px=poly, area_px=area,
                          leak_suspect=area > p.max_area_frac * h * w))
    return rooms


def _count_valid(ink, p: Params):
    walls = sealed_ink(ink, p)
    free = cv2.bitwise_not(walls)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    h, w = free.shape
    border = set(np.unique(np.concatenate(
        [lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]])))
    areas = [stats[i, cv2.CC_STAT_AREA] for i in range(1, n)
             if i not in border
             and p.min_area_frac * h * w <= stats[i, cv2.CC_STAT_AREA]
             <= p.max_area_frac * h * w]
    return len(areas), float(sum(areas))


TUNE_DPI = 150


def auto_tune(page: fitz.Page, p: Params):
    """Deterministic search over pen-color subsets and sealing radii.

    Scores each candidate by how many valid rooms it yields (then by total
    room area). Returns (color_set, gap_px_at_TUNE_DPI, info_string).
    """
    zoom = TUNE_DPI / 72.0
    shape = (int(page.rect.height * zoom) + 1, int(page.rect.width * zoom) + 1)
    masks, fill_mask, stats = vectorink.per_color_masks(page, zoom, shape)
    keys = [s.color for s in stats[:4] if s.color in masks]
    allk = set(masks.keys())

    subsets = [("all", allk)]
    for i, k in enumerate(keys):
        subsets.append((f"only {i+1}", {k}))
        subsets.append((f"all minus {i+1}", allk - {k}))
    if len(keys) >= 2:
        subsets.append(("top two", {keys[0], keys[1]}))
    seen, uniq = set(), []
    for label, cols in subsets:
        fz = frozenset(cols)
        if fz and fz not in seen:
            seen.add(fz)
            uniq.append((label, cols))

    base = resolve_gap(Params(gap_close_px=0), shape)
    gaps = sorted({max(4, int(base * f)) for f in (0.7, 1.0, 1.6)})

    best = None
    prm = Params(**{**p.__dict__})
    for label, cols in uniq:
        ink = fill_mask.copy()
        for k in cols:
            ink |= masks[k]
        ink = despeckle(ink, prm)
        for g in gaps:
            prm.gap_close_px = g
            cnt, area = _count_valid(ink, prm)
            h, w = ink.shape
            score = (int(area / (0.05 * h * w)), cnt, area)
            if best is None or score > best[0]:
                best = (score, cols, g, label, cnt)
    if best is None or best[4] == 0:
        return None, 0, "auto-tune found no enclosed rooms"
    (_, cols, g, label, cnt) = best
    info = (f"auto-tuned: pen subset '{label}' "
            f"({len(cols)} color groups), sealing {g}px at {TUNE_DPI} dpi, "
            f"{cnt} rooms at tuning scale")
    return cols, g, info


# ------------------------------------------------------------------ PDF side

def _draw_marks(page: fitz.Page, rooms, zoom: float, ocg: int, p: Params):
    s = p.x_size_pt
    r = p.sym_r_pt
    for room in rooms:
        cx, cy = room.center_px[0] / zoom, room.center_px[1] / zoom
        page.draw_line(fitz.Point(cx - s, cy - s), fitz.Point(cx + s, cy + s),
                       color=RED, width=1.4, oc=ocg)
        page.draw_line(fitz.Point(cx - s, cy + s), fitz.Point(cx + s, cy - s),
                       color=RED, width=1.4, oc=ocg)
        for corner_pt, sym_pt in room.corners_px:
            x, y = sym_pt[0] / zoom, sym_pt[1] / zoom
            page.draw_circle(fitz.Point(x, y), r, color=RED, width=1.1, oc=ocg)
            # two prongs pointing back at the corner, schematic socket look
            dx, dy = corner_pt[0] / zoom - x, corner_pt[1] / zoom - y
            nl = max((dx * dx + dy * dy) ** 0.5, 1e-6)
            dx, dy = dx / nl, dy / nl
            page.draw_line(fitz.Point(x + dx * r, y + dy * r),
                           fitz.Point(x + dx * (r + 3.0), y + dy * (r + 3.0)),
                           color=RED, width=1.1, oc=ocg)


def process_pdf(pdf_bytes: bytes, p: Params, pages=None, seeds_by_page=None,
                want_renders=True):
    """
    Returns (marked_pdf_bytes, [PageResult]).
    pages: iterable of 0-based page indices, default all.
    seeds_by_page: {page_index: [(x_px, y_px), ...]} switches those pages
    to seeded mode. Seed coordinates are in render pixels at Params.dpi.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    ocg = doc.add_ocg(LAYER_NAME, on=True)
    seeds_by_page = seeds_by_page or {}
    if pages is None:
        pages = range(len(doc))

    results = []
    for pi in pages:
        page = doc[pi]
        img, zoom = render_page(page, p.dpi)
        info = ""
        pw = Params(**{**p.__dict__})
        seeded = pi in seeds_by_page and seeds_by_page[pi]

        rooms = None
        if pw.use_roboflow and not seeded:
            try:
                rooms = rfrooms.detect_rooms(page, pw)
                info = (f"AI room detection: {len(rooms)} rooms "
                        f"(conf >= {pw.rf_conf:.2f}, {pw.rf_max_px}px render)")
            except Exception as e:
                info = f"AI detection unavailable ({e}); used local detection"
                rooms = None

        if rooms is None:
            if vectorink.has_usable_vectors(page):
                include = p.wall_colors
                if include is None:
                    include, tuned_gap, tinfo = auto_tune(page, p)
                    info = info or tinfo
                    if include is not None and p.gap_close_px == 0:
                        pw.gap_close_px = max(4, int(round(
                            tuned_gap * p.dpi / TUNE_DPI)))
                ink0, _, _ = vectorink.build_ink(
                    page, zoom, img.shape, include_keys=include)
                ink0 = despeckle(ink0, pw)
            else:
                gray = to_mono(img)
                erase_text(gray, page, zoom)
                ink0 = ink_mask(gray, pw)
            if seeded:
                rooms = detect_rooms_seeded(ink0, seeds_by_page[pi], pw)
            else:
                rooms = detect_rooms_auto(ink0, pw)
        _draw_marks(page, rooms, zoom, ocg, pw)
        results.append(PageResult(page_index=pi, zoom=zoom, rooms=rooms,
                                  render_bgr=img if want_renders else None,
                                  auto_info=info))

    out = doc.tobytes(garbage=3, deflate=True)
    doc.close()
    return out, results


def preview_image(res: PageResult, p: Params):
    """Overlay detection results on the page render, returns BGR image."""
    img = res.render_bgr.copy()
    for room in res.rooms:
        col = (60, 170, 60) if not room.leak_suspect else (0, 140, 255)
        cv2.polylines(img, [room.contour_px.astype(np.int32).reshape(-1, 1, 2)],
                      True, col, 2)
        cx, cy = int(room.center_px[0]), int(room.center_px[1])
        t = int(p.x_size_pt * res.zoom * 0.9)
        cv2.line(img, (cx - t, cy - t), (cx + t, cy + t), (40, 40, 220), 3)
        cv2.line(img, (cx - t, cy + t), (cx + t, cy - t), (40, 40, 220), 3)
        for _, sym in room.corners_px:
            cv2.circle(img, (int(sym[0]), int(sym[1])),
                       int(p.sym_r_pt * res.zoom * 0.9), (220, 60, 40), 2)
    return img


# ------------------------------------------------------------------ CLI

if __name__ == "__main__":
    import argparse, pathlib
    ap = argparse.ArgumentParser(description="Mark rooms in a CAD floor plan PDF")
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--preview", help="save an overlay PNG of page 1 here")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--gap", type=int, default=0, help="0 = auto")
    ap.add_argument("--min-area", type=float, default=0.0025)
    args = ap.parse_args()

    prm = Params(dpi=args.dpi, gap_close_px=args.gap, min_area_frac=args.min_area)
    data = pathlib.Path(args.input).read_bytes()
    out, results = process_pdf(data, prm)
    pathlib.Path(args.output).write_bytes(out)
    for r in results:
        flags = sum(1 for x in r.rooms if x.leak_suspect)
        print(f"page {r.page_index + 1}: {len(r.rooms)} rooms, "
              f"{sum(len(x.corners_px) for x in r.rooms)} outlets, {flags} leak-suspect")
    if args.preview and results:
        cv2.imwrite(args.preview, preview_image(results[0], prm))
        print("preview:", args.preview)
