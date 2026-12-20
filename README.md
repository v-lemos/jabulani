# Jabulani

High-recall, camera-motion-aware football (soccer) ball detection and tracking pipeline tailored for wide-angle, panning, and zooming match footage.

---

## Project Structure

```text
.
├── track.py                  # CLI entrypoint
├── src/ball_tracker/
│   ├── __init__.py           # Package exports
│   ├── camera.py             # LK+RANSAC camera motion compensation & 3-frame motion cues
│   ├── detector.py           # Hybrid local-crop + 1920px global YOLO detector (ball + person)
│   ├── tracker.py            # Static-FP suppression, DAG tracklet solver & parabolic bridging
│   ├── video.py              # Faststart H.264 FFmpeg writer & trajectory renderer
│   └── pipeline.py           # Two-pass streaming pipeline with Pass 1.5 gap recovery
├── models/
│   ├── yolov8m.pt            # Default model (best accuracy/recall, yet heavier)
│   └── yolov8n.pt            # Optional lightweight fallback
├── footage/
│   ├── input/                # Input match clips
│   ├── cache/                # Local Pass 1 detection caches (*.pkl, gitignored)
│   └── output/               # Rendered tracked videos (default location)
└── requirements.txt
```

---

## Model Selection: `yolov8m.pt` vs `yolov8n.pt`

Empirical testing on the project's 1080p match footage showed:
- **`models/yolov8m.pt` (default)**: Substantially higher true-ball recall on distant, fast-moving, and high-aerial balls, with far fewer false positives on players' white socks/boots.
- **`models/yolov8n.pt`**: Faster per-frame inference, but missed high aerial balls across all tested scales and triggered more false positives on footwear and background spots.

Running `yolov8m.pt` natively at `imgsz=1920` for global scans (combined with fast `384 -> 640` local pursuit crops) covers the full frame—including high lobs into the sky—while outperforming heavy multi-tile upscaling in both accuracy and speed.

---

## Pipeline Architecture

1. **Camera Motion Compensation (CMC)**: Estimates frame-to-frame similarity transforms (`dx, dy, scale, rotation`) via bidirectional Lucas-Kanade optical flow + RANSAC so tracking and trails stay locked in world coordinates during fast pans and zooms.
2. **3-Frame Motion Cues**: Warps adjacent frames (`t-1`, `t+1`) into frame `t` to isolate small, fast-moving ball blobs when motion blur or cluttered backgrounds (trees, far white walls) cause temporary YOLO misses.
3. **Hybrid YOLO + Person Context**: Runs `classes=[person, sports ball]` in a single pass. Free player bounding boxes help reject upper-body false positives and relax velocity-turn gating during kicks/volleys.
4. **Offline Global DAG Solver**:
   - Filters stationary background false positives (pitch dots, wall markers) via world-coordinate clustering.
   - Builds kick-tolerant tracklets and links them across occlusions/lobs using exact DAG dynamic programming and parabolic/Hermite physics bridging.
   - Runs a targeted **Pass 1.5** zoomed scan (`288 -> 640`) on short unresolved gaps and clip boundaries.
5. **Seekable Output (`+faststart`)**: Renders color-coded markers (`detected` green, `motion` cyan, `interpolated` amber), camera-compensated tapered trails, and preserves source audio via FFmpeg.

---

## Hardware Acceleration (Mac & Google Colab)

The same codebase auto-selects hardware acceleration per platform with no extra flags:

- **Apple Silicon (macOS):** Automatically exports and caches FP16 **CoreML** `.mlpackage` models under `models/.coreml/` (gitignored) to run YOLO on the **Apple Neural Engine** (`local=640x640`, rectangular aspect-matched `global`), encodes video with **VideoToolbox** (`h264_videotoolbox`), and overlaps video decode + optical flow via background prefetch threads.
- **Google Colab / Linux (CUDA):** Automatically runs PyTorch **FP16** on CUDA and uses **NVENC** (`h264_nvenc`) when available, falling back cleanly to `libx264`.
- **Caches are portable:** `.pkl` caches generated on Colab load directly on Mac and vice versa.

---

## Setup & Usage

Activate the existing virtual environment (or install from `requirements.txt`):

```bash
source .venv/bin/activate
```

Run tracking on a video:

```bash
python track.py footage/input/1.mp4 -o footage/output/1a.mp4
```

With diagnostic CSV export:

```bash
python track.py footage/input/1.mp4 -o footage/output/1a.mp4 --csv /tmp/1a_diag.csv
```

### Detection Caching (Fast Tracker Iteration)

Nearly all runtime (~99%) is **Pass 1** (YOLO detection + camera motion estimation). Using `--cache` saves Pass 1 outputs—per-frame ball detections, person boxes, motion energy, and camera transforms—to a small `.pkl` file (gitignored under `footage/cache/`), so you can iterate on `tracker.py` across all clips in seconds without re-running YOLO.

- **Build cache once while tracking & rendering:**
  ```bash
  python track.py footage/input/1.mp4 -o footage/output/1a.mp4 --device mps --cache footage/cache/1.pkl
  ```
- **Build caches only for all clips (leaves `footage/output/` untouched):**
  ```bash
  for i in 1 2 3 4 5 6; do
    python track.py footage/input/${i}.mp4 --device mps --cache footage/cache/${i}.pkl --no-render --no-recovery
  done
  ```
- **Instant tracker-only run (sub-second, skips YOLO & video encoding):**
  ```bash
  python track.py footage/input/1.mp4 --cache footage/cache/1.pkl --no-render --no-recovery --csv /tmp/1a_diag.csv
  ```
- **Re-render MP4 from cache (fast, skips Pass 1 YOLO):**
  ```bash
  python track.py footage/input/1.mp4 -o footage/output/1a.mp4 --device mps --cache footage/cache/1.pkl
  ```
  *(Pass `--no-recovery` to skip Pass 1.5 zoomed YOLO gap scans as well.)*
- **When to refresh the cache:** Pass `--refresh-cache` whenever you change **Pass 1** itself (model weights, `--conf`, `--global-imgsz`, `--local-roi`, `--global-interval`, `--scan-all-frames`, `OnlineGuide`, or motion-map computation). Changes confined to `tracker.py`'s offline solver never require refreshing the cache.

### Key CLI Options

| Option | Default | Description |
|---|---|---|
| `source` | *(required)* | Input video path |
| `-o`, `--out` | `footage/output/tracked.mp4` | Output video path |
| `--model` | `models/yolov8m.pt` | YOLO weights path |
| `--device` | `auto` | Inference device (`auto`, `coreml`, `mps`, `cuda`, `cpu`) |
| `--backend` | `auto` | Detector backend (`auto`, `coreml`, `pytorch`) |
| `--encoder` | `auto` | FFmpeg H.264 encoder (`auto`, `videotoolbox`, `nvenc`, `libx264`) |
| `--conf` | `0.05` | YOLO ball confidence threshold |
| `--global-imgsz` | `1920` | Full-frame global scan resolution |
| `--local-roi` | `384` | Local pursuit crop size (pixels) |
| `--local-imgsz` | `640` | Local pursuit YOLO inference size |
| `--global-interval` | `0.5` | Safety global scan interval while locked (seconds) |
| `--scan-all-frames` | `False` | Run full-frame `1920px` scan on every frame |
| `--no-audio` | `False` | Omit source audio from output |
| `--csv` | `None` | Export per-frame coordinates and diagnostics to CSV |
| `--max-frames` | `None` | Limit processing to the first N frames |
| `--cache` | `None` | Path to save/load Pass 1 detections & camera motion cache (`.pkl`) |
| `--refresh-cache` | `False` | Ignore existing cache file and re-run Pass 1 YOLO detection |
| `--no-recovery` | `False` | Skip Pass 1.5 zoomed YOLO gap recovery |
| `--no-render` | `False` | Skip rendering output MP4 (stats + optional `--csv` only) |
