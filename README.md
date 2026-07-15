# Floor Plan Auto-Markup

Upload a CAD-exported floor plan PDF. The app detects the individual rooms,
drops an **X at every room center** (drill point) and an **outlet symbol near
every room corner**, and writes them onto a **separate, toggleable PDF layer**
named `Elektro-Markup` — the original drawing is left completely untouched.

Two detection engines:

- **AI room detection** (default) — a trained room-segmentation model returns
  one polygon per room. This handles messy CAD exports where walls are broken
  into thousands of tiny segments, and correctly splits multi-apartment sheets
  into individual rooms.
- **Local (classic)** — a fully deterministic, CPU-only OpenCV pipeline
  (render → erase text → binarize → seal door gaps → connected components →
  distance-transform center + angle-filtered corners). Used as an automatic
  fallback when no AI key is configured.

There is also a **manual mode**: if automatic detection struggles, switch to
"Click rooms manually" and click once inside each room.

## Demo

![Floor Plan Auto-Markup demo](floorplan.gif)

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Roboflow API key (for the AI engine)

The AI room-detection engine calls a hosted [Roboflow](https://roboflow.com)
model, so it needs a Roboflow **Private API key**. The free "Public" plan is
enough to try it.

1. Sign up at [app.roboflow.com](https://app.roboflow.com) (free, no card).
2. Copy your **Private API Key** from **Settings → API Keys**.
3. Provide it in **one** of these ways:

   **Environment variable:**
   ```bash
   export ROBOFLOW_API_KEY="add your roboflow api key here"
   ```

   **Streamlit secret:** copy the example and fill in your key
   ```bash
   cp .streamlit/secrets.toml.example .streamlit/secrets.toml
   # then edit .streamlit/secrets.toml
   ```
   The real `secrets.toml` is gitignored, so your key is never committed.

The key is never stored in the source. If it is missing, the app quietly
falls back to the local (classic) engine.

## Run

```bash
streamlit run app.py
```

Open the app, upload a plan, press **Process PDF**, then download the marked
PDF. Open it in Acrobat (or any layer-aware viewer) and toggle the
`Elektro-Markup` layer on and off.

## Optional password gate

Set `APP_PASSWORD` (env var or Streamlit secret) to require a password. If
unset, the app is open.

```bash
APP_PASSWORD=demo123 streamlit run app.py
```

---

## CLI (local engine)

```bash
python pipeline.py input.pdf output.pdf --preview overlay.png
```

## Knobs that matter

**AI engine**

- **Room confidence** — drop predictions below this score.
- **Model render (long side px)** — the model downscales large pages, so a
  render around 1024 px on the long side usually detects the most rooms;
  higher is not always better.

**Local engine**

- **Door gap sealing** — `0` = auto (1.5% of the short page side). Raise it if
  rooms merge or leak to the outside; lower it if small rooms disappear.
- **Min room area** — filters shafts, hatch cells and text islands.
- **Corner angle range / inset** — which polygon vertices count as corners and
  how far the outlet symbol sits inside the room.

---

## Project layout

| File | Role |
|------|------|
| `app.py` | Streamlit UI (engine toggle, upload, manual mode, download) |
| `pipeline.py` | Detection orchestration + PDF markup (OCG layer) |
| `rfrooms.py` | AI room detection: model call → room polygons |
| `vectorink.py` | Vector-informed ink mask for the local engine |
| `.streamlit/secrets.toml.example` | Template for your API key (copy → `secrets.toml`) |

## Known limitations

- Angled / rotated rooms can be missed by the AI engine (it is strongest on
  axis-aligned rooms). Use the manual click mode for those.
- Every enclosed region is marked, including stairwells and shafts.
- No scale awareness or area-stamp validation yet.

## License

MIT — see [LICENSE](LICENSE).
