"""Roboflow room-segmentation detector.

Calls the hosted (or self-hosted) Roboflow instance-segmentation model that
predicts one polygon per room, then converts each polygon into the same
Room shape the deterministic pipeline produces, so _draw_marks and
preview_image work unchanged.

The model degrades if the page is rendered too large (it downscales to its
own training resolution), so detection runs on a separate small render
(~1024 px long side) and the resulting coordinates are scaled into the
pipeline's render space at Params.dpi.

Key comes from the ROBOFLOW_API_KEY environment variable (or Streamlit
secret, injected into the environment by the app). No key -> not available.
"""

import os
import tempfile

import cv2
import numpy as np
import fitz

DEFAULT_MODEL = "room-segmentation-model/2"
DEFAULT_API_URL = "https://serverless.roboflow.com"


def api_key() -> str:
    # The key is never stored in the code. Provide it in ONE of these ways:
    #   1. export ROBOFLOW_API_KEY="add your roboflow api key here"
    #   2. copy .streamlit/secrets.toml.example -> .streamlit/secrets.toml
    #      and put your key there (that file is gitignored).
    return os.environ.get("ROBOFLOW_API_KEY", "").strip()


def is_available() -> bool:
    if not api_key():
        return False
    try:
        import inference_sdk  # noqa: F401
    except Exception:
        return False
    return True


def _client(api_url: str):
    from inference_sdk import InferenceHTTPClient
    return InferenceHTTPClient(api_url=api_url, api_key=api_key())


def _render(page: fitz.Page, target_px: int):
    """Render the page with its long side near target_px. Returns bgr, model_zoom."""
    long_side = max(page.rect.width, page.rect.height)
    model_zoom = target_px / long_side
    pix = page.get_pixmap(matrix=fitz.Matrix(model_zoom, model_zoom), alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img, model_zoom


def detect_rooms(page: fitz.Page, p) -> list:
    """Return a list of pipeline.Room built from Roboflow room polygons.

    Coordinates are in the pipeline render space (Params.dpi), so the
    existing PDF drawing and preview code consume them directly.
    """
    from pipeline import Room  # local import avoids a circular top-level dependency

    bgr, model_zoom = _render(page, p.rf_max_px)
    tmp = os.path.join(tempfile.gettempdir(), "rfrooms_infer.png")
    cv2.imwrite(tmp, bgr)

    client = _client(p.rf_api_url)
    res = client.infer(tmp, model_id=p.rf_model)

    # model pixel -> pipeline render pixel (Params.dpi)
    render_zoom = p.dpi / 72.0
    scale = render_zoom / model_zoom

    h_r = int(page.rect.height * render_zoom)
    w_r = int(page.rect.width * render_zoom)

    rooms = []
    for pred in res.get("predictions", []):
        if pred.get("confidence", 0.0) < p.rf_conf:
            continue
        pts = pred.get("points", [])
        if len(pts) < 3:
            continue
        poly = np.array([[pt["x"] * scale, pt["y"] * scale] for pt in pts],
                        dtype=np.float64)
        area = float(cv2.contourArea(poly.astype(np.float32)))
        if area <= 0:
            continue

        # centroid via moments; fall back to bbox center
        M = cv2.moments(poly.astype(np.float32))
        if M["m00"] > 1e-6:
            cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
        else:
            cx, cy = float(poly[:, 0].mean()), float(poly[:, 1].mean())
        center = (cx, cy)

        # corners: simplify the polygon, then push each vertex inward toward
        # the room center so the outlet symbol sits inside the room
        peri = cv2.arcLength(poly.astype(np.float32), True)
        eps = max(2.0, p.simplify_frac * peri)
        ap = cv2.approxPolyDP(poly.astype(np.float32), eps, True).reshape(-1, 2)
        corners = []
        for vx, vy in ap:
            dx, dy = cx - vx, cy - vy
            nl = max((dx * dx + dy * dy) ** 0.5, 1e-6)
            ix = vx + dx / nl * p.inset_px
            iy = vy + dy / nl * p.inset_px
            corners.append(((float(vx), float(vy)), (float(ix), float(iy))))

        rooms.append(Room(center_px=center, corners_px=corners,
                          contour_px=poly, area_px=area,
                          leak_suspect=area > p.max_area_frac * h_r * w_r))
    return rooms
