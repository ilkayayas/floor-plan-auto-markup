"""Floor Plan Auto-Markup, feasibility demo.

Upload a CAD-exported floor plan PDF. The app detects enclosed rooms,
places an X at every room center and outlet symbols near every corner,
and returns the same PDF with the marks on a separate toggleable layer
named "Elektro-Markup".
"""

import os
import hashlib

import cv2
import numpy as np
from PIL import Image
import streamlit as st
import fitz

import pipeline as pl
import vectorink
import rfrooms

# Let a Streamlit secret populate the env var the Roboflow client reads.
try:
    if "ROBOFLOW_API_KEY" not in os.environ and st.secrets.get("ROBOFLOW_API_KEY"):
        os.environ["ROBOFLOW_API_KEY"] = st.secrets["ROBOFLOW_API_KEY"]
except Exception:
    pass

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
    HAS_CLICKS = True
except Exception:
    HAS_CLICKS = False

DISP_W = 860

st.set_page_config(page_title="Floor Plan Auto-Markup", layout="wide")


# ------------------------------------------------------------- password gate
def _get_pw():
    pw = os.environ.get("APP_PASSWORD")
    if pw:
        return pw
    try:
        return st.secrets.get("APP_PASSWORD", None)
    except Exception:
        return None


def _password_ok() -> bool:
    pw = _get_pw()
    if not pw:
        return True
    if st.session_state.get("_auth_ok"):
        return True
    st.title("Floor Plan Auto-Markup")
    entered = st.text_input("Access password", type="password")
    if entered and entered == pw:
        st.session_state["_auth_ok"] = True
        st.rerun()
    elif entered:
        st.error("Wrong password.")
    return False


if not _password_ok():
    st.stop()

# ------------------------------------------------------------------- helpers
@st.cache_data(show_spinner=False)
def color_options(pdf_bytes: bytes, page_index: int):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    stats, _ = vectorink.analyze_vectors(doc[page_index])
    doc.close()
    stats.sort(key=lambda s: -s.n_items)
    opts = []
    for s in stats[:8]:
        r, g, b = (int(round(c * 255)) for c in s.color)
        opts.append((f"#{r:02X}{g:02X}{b:02X}  ({s.n_items} paths)", s.color))
    if len(stats) > 8:
        opts.append(("Other pens (rest)", ("rest",)))
    return opts


@st.cache_data(show_spinner=False)
def render_cached(pdf_bytes: bytes, page_index: int, dpi: int):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    img, zoom = pl.render_page(doc[page_index], dpi)
    n = len(doc)
    doc.close()
    return img, zoom, n


def bgr_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------- UI
st.title("Floor Plan Auto-Markup")
st.caption(
    "Upload a CAD-exported floor plan PDF. Rooms are detected automatically "
    "(AI room detection, with a deterministic OpenCV fallback). X = drill "
    "point at each room center, symbols = outlets at the corners, written to "
    "a separate toggleable PDF layer (Elektro-Markup) that leaves the "
    "original drawing untouched.")

with st.sidebar:
    with st.expander("Detection engine", expanded=False):
        rf_ok = rfrooms.is_available()
        engine_opts = ["Roboflow rooms (AI)", "Local (classic)"]
        engine = st.radio(
            "Engine", engine_opts,
            index=0 if rf_ok else 1,
            help="Roboflow uses a trained room-segmentation model and needs "
                 "ROBOFLOW_API_KEY. Local is the deterministic OpenCV pipeline.")
        if engine == engine_opts[0]:
            if rf_ok:
                st.caption("✅ ROBOFLOW_API_KEY detected.")
            else:
                st.caption("⚠️ No ROBOFLOW_API_KEY / inference-sdk — will fall "
                           "back to local detection.")
            rf_conf = st.slider("Room confidence", 0.05, 0.9, 0.30, 0.05)
            rf_max_px = st.select_slider("Model render (long side px)",
                                         options=[640, 800, 1024, 1280], value=1024)
        else:
            rf_conf, rf_max_px = 0.30, 1024
        use_roboflow = engine == engine_opts[0]

    with st.expander("Parameters", expanded=False):
        dpi = st.select_slider("Render DPI", options=[150, 200, 250], value=200)
        gap = st.slider("Door gap sealing (px, 0 = auto)", 0, 50, 0)
        min_area = st.slider("Min room area (% of page)", 0.05, 3.0, 0.25, 0.05)
        simplify = st.slider("Contour simplification", 0.004, 0.030, 0.012, 0.001)
        a_lo, a_hi = st.slider("Corner angle range (deg)", 30, 160, (55, 125))
        inset = st.slider("Outlet inset from corner (px)", 4, 30, 10)
        x_size = st.slider("X marker size (pt)", 4, 20, 9)
        sym_r = st.slider("Outlet symbol radius (pt)", 2, 10, 4)
        st.caption("Tip: if rooms merge or leak outside, raise the gap sealing. "
                   "If small rooms vanish, lower it or lower min area.")
        pen_mode = st.radio("Wall pen colors", ["Auto (per-page tuner)", "Manual"],
                            help="The tuner tries pen-color subsets and sealing "
                                 "radii, then keeps whichever segmentation covers "
                                 "the most room area.")


def make_params(wall_colors=None):
    return pl.Params(dpi=dpi, gap_close_px=gap, min_area_frac=min_area / 100.0,
                     simplify_frac=simplify, angle_lo=float(a_lo),
                     angle_hi=float(a_hi), inset_px=inset,
                     x_size_pt=float(x_size), sym_r_pt=float(sym_r),
                     wall_colors=wall_colors,
                     use_roboflow=use_roboflow, rf_conf=float(rf_conf),
                     rf_max_px=int(rf_max_px))


up = st.file_uploader("Upload a CAD-exported floor plan PDF", type=["pdf"])

# Optional convenience button: only shown if a local sample file is present.
# (No sample ships with the public repo, so this is hidden by default.)
SAMPLE = "sample_swiss.pdf"
if os.path.exists(SAMPLE):
    col_s1, _ = st.columns([1, 3])
    with col_s1:
        if st.button("Or load the bundled sample plan"):
            st.session_state["pdf_bytes"] = open(SAMPLE, "rb").read()
            st.session_state["pdf_name"] = SAMPLE
            st.session_state.pop("marked", None)
            st.session_state["seeds"] = {}
if up is not None:
    data = up.getvalue()
    digest = hashlib.md5(data).hexdigest()
    if st.session_state.get("pdf_digest") != digest:
        st.session_state["pdf_bytes"] = data
        st.session_state["pdf_name"] = up.name
        st.session_state["pdf_digest"] = digest
        st.session_state.pop("marked", None)
        st.session_state["seeds"] = {}

pdf_bytes = st.session_state.get("pdf_bytes")
if not pdf_bytes:
    st.info("Upload a CAD-exported floor plan PDF to begin.")
    st.stop()

img0, zoom0, n_pages = render_cached(pdf_bytes, 0, dpi)
page_idx = 0
if n_pages > 1:
    page_idx = st.number_input("Page", 1, n_pages, 1) - 1
img, zoom, _ = render_cached(pdf_bytes, page_idx, dpi)

wall_colors = None
if pen_mode == "Manual":
    opts = color_options(pdf_bytes, page_idx)
    labels = [o[0] for o in opts]
    chosen = st.multiselect("Pens to treat as structure (walls)",
                            labels, default=labels)
    wall_colors = {dict(opts)[l] for l in chosen}

mode = "Automatic"
if HAS_CLICKS:
    mode = st.radio("Detection mode", ["Automatic", "Click rooms manually"],
                    horizontal=True)

seeds_key = f"{st.session_state.get('pdf_name')}:{page_idx}:{dpi}"
seeds_all = st.session_state.setdefault("seeds", {})
seeds = seeds_all.setdefault(seeds_key, [])

if mode == "Click rooms manually":
    st.write("Click once inside each room, then press Process.")
    scale = img.shape[1] / DISP_W
    disp = bgr_to_rgb(img).copy()
    for sx, sy in seeds:
        cv2.drawMarker(disp, (int(sx), int(sy)), (200, 30, 30),
                       cv2.MARKER_CROSS, 28, 4)
    click = streamlit_image_coordinates(Image.fromarray(disp), width=DISP_W,
                                        key=f"clk:{seeds_key}")
    if click:
        pt = (click["x"] * scale, click["y"] * scale)
        if st.session_state.get("_last_click") != (seeds_key, click["x"], click["y"]):
            st.session_state["_last_click"] = (seeds_key, click["x"], click["y"])
            seeds.append(pt)
            st.rerun()
    c1, c2, _ = st.columns([1, 1, 4])
    if c1.button("Undo last click") and seeds:
        seeds.pop()
        st.rerun()
    if c2.button("Clear clicks"):
        seeds.clear()
        st.rerun()

if st.button("Process PDF", type="primary"):
    prm = make_params(wall_colors)
    seeds_by_page = {page_idx: list(seeds)} if (mode == "Click rooms manually"
                                                and seeds) else None
    with st.spinner("Detecting rooms and writing the markup layer..."):
        out_bytes, results = pl.process_pdf(pdf_bytes, prm,
                                            seeds_by_page=seeds_by_page)
    st.session_state["marked"] = out_bytes
    st.session_state["results"] = results
    st.session_state["prm"] = prm

if "marked" in st.session_state:
    results = st.session_state["results"]
    prm = st.session_state["prm"]
    res = next((r for r in results if r.page_index == page_idx), results[0])
    n_rooms = len(res.rooms)
    n_out = sum(len(r.corners_px) for r in res.rooms)
    leaks = sum(1 for r in res.rooms if r.leak_suspect)
    msg = f"Page {res.page_index + 1}: {n_rooms} rooms, {n_out} outlet positions."
    if leaks:
        msg += f" {leaks} region(s) look like a leak (orange), raise gap sealing."
    st.success(msg)
    if res.auto_info:
        st.caption(res.auto_info)

    left, right = st.columns(2)
    with left:
        st.subheader("Original")
        st.image(bgr_to_rgb(res.render_bgr), width="stretch")
    with right:
        st.subheader("Detection overlay")
        st.image(bgr_to_rgb(pl.preview_image(res, prm)), width="stretch")

    base = os.path.splitext(st.session_state.get("pdf_name", "plan.pdf"))[0]
    st.download_button("Download marked PDF (layer: Elektro-Markup)",
                       data=st.session_state["marked"],
                       file_name=f"{base}_marked.pdf", mime="application/pdf")
    st.caption("Open the file in Acrobat or any layer-aware viewer and toggle "
               "the Elektro-Markup layer on and off.")
