"""End-to-end two-pass soccer ball detection and tracking pipeline."""
from __future__ import annotations

import csv
import math
import os
import pickle
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .camera import (
    CameraMotionEstimator,
    compute_motion_map,
    extract_motion_blobs,
    invert_affine,
    transform_point,
)
from .detector import BallDetector, Detection, PersonBox, annotate_detections, deduplicate
from .tracker import OnlineGuide, solve_trajectory
from .video import FastVideoWriter, render_frame

CACHE_VERSION = 1


@dataclass
class TrackerConfig:
    source: str
    output: str = "footage/output/tracked.mp4"
    model_path: str = "models/yolov8m.pt"
    device: str = "auto"
    backend: str = "auto"
    encoder: str = "auto"
    ball_class: Optional[int] = None
    conf: float = 0.05
    global_imgsz: int = 1920
    local_roi: int = 384
    local_imgsz: int = 640
    global_interval: float = 0.5
    scan_all_frames: bool = False
    keep_audio: bool = True
    csv_path: Optional[str] = None
    max_frames: Optional[int] = None
    cache_path: Optional[str] = None
    refresh_cache: bool = False
    enable_recovery: bool = True
    render_video: bool = True


def _save_pass1_cache(
    cache_path: str,
    cfg: TrackerConfig,
    width: int,
    height: int,
    fps: float,
    frame_detections: List[List[Detection]],
    frame_persons: List[List[PersonBox]],
    cam_transforms: List[Optional[np.ndarray]],
    cam_shifts: List[Tuple[float, float, float]],
) -> float:
    """Atomically save Pass 1 detections, person boxes, and camera transforms to disk."""
    cache_dir = os.path.dirname(os.path.abspath(cache_path))
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    payload = {
        "version": CACHE_VERSION,
        "source": cfg.source,
        "source_basename": os.path.basename(cfg.source),
        "width": width,
        "height": height,
        "fps": fps,
        "n_frames": len(frame_detections),
        "config": {
            "model_path": cfg.model_path,
            "conf": cfg.conf,
            "global_imgsz": cfg.global_imgsz,
            "local_roi": cfg.local_roi,
            "local_imgsz": cfg.local_imgsz,
            "global_interval": cfg.global_interval,
            "scan_all_frames": cfg.scan_all_frames,
            "max_frames": cfg.max_frames,
        },
        "frame_detections": [
            [
                (d.x, d.y, d.conf, d.bw, d.bh, d.source, d.motion_energy, d.in_person)
                for d in dets
            ]
            for dets in frame_detections
        ],
        "frame_persons": frame_persons,
        "cam_transforms": cam_transforms,
        "cam_shifts": cam_shifts,
    }
    tmp_path = f"{cache_path}.tmp"
    with open(tmp_path, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, cache_path)
    return os.path.getsize(cache_path) / (1024.0 * 1024.0)


def _load_pass1_cache(
    cache_path: str,
    cfg: TrackerConfig,
    width: int,
    height: int,
    fps: float,
) -> Tuple[
    List[List[Detection]],
    List[List[PersonBox]],
    List[Optional[np.ndarray]],
    List[Tuple[float, float, float]],
]:
    """Load and validate a Pass 1 cache file."""
    with open(cache_path, "rb") as fh:
        payload = pickle.load(fh)

    if not isinstance(payload, dict) or payload.get("version") != CACHE_VERSION:
        raise ValueError(
            f"Unsupported cache format/version in {cache_path}; rerun with --refresh-cache"
        )
    if payload.get("width") != width or payload.get("height") != height:
        raise ValueError(
            f"Cache dimensions {payload.get('width')}x{payload.get('height')} do not match "
            f"{cfg.source} ({width}x{height}); rerun with --refresh-cache"
        )
    cached_base = payload.get("source_basename")
    curr_base = os.path.basename(cfg.source)
    if cached_base and cached_base != curr_base:
        print(f"[WARN] Cache was built for '{cached_base}', loading for '{curr_base}'")
    cached_fps = float(payload.get("fps", fps))
    if abs(cached_fps - fps) > 0.5:
        print(f"[WARN] Cache FPS ({cached_fps:.2f}) differs from video FPS ({fps:.2f})")

    frame_detections = [
        [Detection(*row) for row in det_rows]
        for det_rows in payload["frame_detections"]
    ]
    frame_persons = payload["frame_persons"]
    cam_transforms = payload["cam_transforms"]
    cam_shifts = payload["cam_shifts"]

    if cfg.max_frames is not None:
        if cfg.max_frames < len(frame_detections):
            frame_detections = frame_detections[: cfg.max_frames]
            frame_persons = frame_persons[: cfg.max_frames]
            cam_transforms = cam_transforms[: cfg.max_frames]
            cam_shifts = cam_shifts[: cfg.max_frames]
        elif cfg.max_frames > len(frame_detections):
            print(
                f"[WARN] Requested max_frames={cfg.max_frames} exceeds cached frames "
                f"({len(frame_detections)})"
            )

    return frame_detections, frame_persons, cam_transforms, cam_shifts


def _process_pass1_frame(
    idx: int,
    f_prev: Optional[np.ndarray],
    f_curr: np.ndarray,
    f_next: Optional[np.ndarray],
    m_prev: Optional[np.ndarray],
    m_next_fwd: Optional[np.ndarray],
    detector: BallDetector,
    guide: OnlineGuide,
    global_interval_frames: int,
    last_global_frame: int,
    scan_all_frames: bool,
) -> Tuple[List[Detection], List[PersonBox], int]:
    """Run motion-map computation + hybrid local/global YOLO + motion-blob extraction."""
    m_next_to_curr = invert_affine(m_next_fwd)
    motion_map = compute_motion_map(f_prev, f_curr, f_next, m_prev, m_next_to_curr)

    guide.apply_camera(m_prev)
    pred = guide.predict()

    balls: List[Detection] = []
    persons: List[PersonBox] = []
    ran_global = False

    if scan_all_frames:
        balls, persons = detector.detect_global(f_curr)
        ran_global = True
        last_global_frame = idx
    else:
        local_hit = False
        if pred is not None:
            roi_side = detector.local_roi_size + min(guide.lost, 4) * 32
            l_balls, l_persons = detector.detect_local(f_curr, pred[0], pred[1], roi_size=roi_side)
            annotate_detections(l_balls, motion_map, l_persons)
            balls.extend(l_balls)
            persons.extend(l_persons)
            fps_scale = min(1.0, 30.0 / guide.fps)
            local_hit = any(
                d.in_person != "upper"
                and (
                    (d.in_person == "none" and d.conf >= 0.22 and d.motion_energy >= 10.0 * fps_scale)
                    or (d.in_person == "none" and d.conf >= 0.12 and d.motion_energy >= 16.0 * fps_scale)
                    or (d.in_person == "feet" and d.conf >= 0.45 and d.motion_energy >= 10.0 * fps_scale)
                    or d.conf >= 0.65
                )
                for d in l_balls
            )

        need_global = (
            (not guide.active)
            or (not local_hit)
            or (idx - last_global_frame >= global_interval_frames)
        )
        if need_global:
            g_balls, g_persons = detector.detect_global(f_curr)
            balls.extend(g_balls)
            persons = g_persons  # Global person boxes cover the whole frame
            ran_global = True
            last_global_frame = idx

    annotate_detections(balls, motion_map, persons)

    # Extract motion blobs globally on global scans or around guide prediction otherwise
    if ran_global or pred is None:
        m_blobs = extract_motion_blobs(motion_map, f_curr, persons, roi=None)
    else:
        r = 260
        roi = (int(pred[0] - r), int(pred[1] - r), int(pred[0] + r), int(pred[1] + r))
        m_blobs = extract_motion_blobs(motion_map, f_curr, persons, roi=roi)

    combined = deduplicate(balls + m_blobs, radius=14.0)
    guide.update(combined)
    return combined, persons, last_global_frame


_EOF = object()


class _Pass1Prefetcher:
    """Background reader that overlaps video decode + CMC optical flow with YOLO."""

    def __init__(
        self,
        source: str,
        cam_est: CameraMotionEstimator,
        max_frames: Optional[int] = None,
        queue_size: int = 6,
    ):
        self.source = source
        self.cam_est = cam_est
        self.max_frames = max_frames
        self._queue: queue.Queue = queue.Queue(maxsize=max(2, queue_size))
        self._stop = threading.Event()
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _put(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _run(self) -> None:
        cap = cv2.VideoCapture(self.source)
        try:
            if not cap.isOpened():
                raise FileNotFoundError(f"Cannot open input video: {self.source}")
            ok, prev_frame = cap.read()
            if not ok:
                return
            if not self._put((prev_frame, None, (0.0, 0.0, 0.0))):
                return
            count = 1
            while not self._stop.is_set():
                if self.max_frames is not None and count >= self.max_frames:
                    break
                ok, curr_frame = cap.read()
                if not ok:
                    break
                m_prev, dx, dy, inl = self.cam_est.estimate_pair(prev_frame, curr_frame)
                if not self._put((curr_frame, m_prev, (dx, dy, inl))):
                    return
                prev_frame = curr_frame
                count += 1
        except BaseException as exc:
            self._error = exc
        finally:
            cap.release()
            while True:
                try:
                    self._queue.put(_EOF, timeout=0.1)
                    break
                except queue.Full:
                    if self._stop.is_set():
                        break

    def next_item(
        self,
    ) -> Optional[Tuple[np.ndarray, Optional[np.ndarray], Tuple[float, float, float]]]:
        item = self._queue.get()
        if item is _EOF:
            if self._error is not None:
                raise self._error
            return None
        return item

    def close(self) -> None:
        self._stop.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=5.0)


class _FrameReader:
    """Background video decoder that overlaps disk decode with rendering/encoding."""

    def __init__(self, source: str, max_frames: Optional[int] = None, queue_size: int = 8):
        self.source = source
        self.max_frames = max_frames
        self._queue: queue.Queue = queue.Queue(maxsize=max(2, queue_size))
        self._stop = threading.Event()
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _put(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _run(self) -> None:
        cap = cv2.VideoCapture(self.source)
        try:
            if not cap.isOpened():
                raise FileNotFoundError(f"Cannot open input video: {self.source}")
            count = 0
            while not self._stop.is_set():
                if self.max_frames is not None and count >= self.max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                if not self._put(frame):
                    return
                count += 1
        except BaseException as exc:
            self._error = exc
        finally:
            cap.release()
            while True:
                try:
                    self._queue.put(_EOF, timeout=0.1)
                    break
                except queue.Full:
                    if self._stop.is_set():
                        break

    def next_frame(self) -> Optional[np.ndarray]:
        item = self._queue.get()
        if item is _EOF:
            if self._error is not None:
                raise self._error
            return None
        return item

    def close(self) -> None:
        self._stop.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=5.0)


def run_pipeline(cfg: TrackerConfig) -> dict:
    """Execute the full ball detection, global trajectory optimization, and rendering pipeline."""
    t_start = time.time()
    cap = cv2.VideoCapture(cfg.source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open input video: {cfg.source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_raw = float(cap.get(cv2.CAP_PROP_FPS))
    fps = fps_raw if math.isfinite(fps_raw) and fps_raw > 0 else 30.0
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid video dimensions: {width}x{height}")

    detector: Optional[BallDetector] = None

    def _get_detector() -> BallDetector:
        nonlocal detector
        if detector is None:
            detector = BallDetector(
                model_path=cfg.model_path,
                device=cfg.device,
                backend=cfg.backend,
                frame_size=(width, height),
                ball_class=cfg.ball_class,
                local_roi_size=cfg.local_roi,
                local_imgsz=cfg.local_imgsz,
                global_imgsz=cfg.global_imgsz,
                conf=cfg.conf,
            )
        return detector

    use_cache = bool(cfg.cache_path and os.path.isfile(cfg.cache_path) and not cfg.refresh_cache)
    if use_cache:
        assert cfg.cache_path is not None
        print(
            f"[INIT] {cfg.source} ({width}x{height} @ {fps:.2f}fps, ~{reported_frames} frames) | "
            f"loaded Pass 1 cache: {cfg.cache_path}"
        )
        frame_detections, frame_persons, cam_transforms, cam_shifts = _load_pass1_cache(
            cfg.cache_path, cfg, width, height, fps
        )
        n_frames = len(frame_detections)
    else:
        det = _get_detector()
        print(
            f"[INIT] {cfg.source} ({width}x{height} @ {fps:.2f}fps, ~{reported_frames} frames) | "
            f"model={cfg.model_path} | backend={det.backend_label} | ball_cls={det.ball_class}"
        )

        cam_est = CameraMotionEstimator(target_width=640)
        guide = OnlineGuide(width, height, fps)
        global_interval_frames = max(1, min(15, int(round(cfg.global_interval * fps))))

        frame_detections = []
        frame_persons = []
        cam_transforms = []
        cam_shifts = []

        # --- PASS 1: Streaming 3-frame buffer with async decode + CMC prefetch ---
        prefetcher = _Pass1Prefetcher(cfg.source, cam_est, max_frames=cfg.max_frames)
        try:
            first = prefetcher.next_item()
            if first is None:
                raise RuntimeError("Failed to read first frame from input video")
            f0, m0, s0 = first

            buf: List[Optional[np.ndarray]] = [None, f0, None]
            m_curr: Optional[np.ndarray] = m0
            cam_transforms.append(m0)
            cam_shifts.append(s0)

            second = prefetcher.next_item() if (cfg.max_frames is None or cfg.max_frames > 1) else None
            if second is not None:
                f_next, m_next, s_next = second
                buf[2] = f_next
                cam_transforms.append(m_next)
                cam_shifts.append(s_next)
            else:
                m_next = None

            idx = 0
            last_global = -10**9
            while buf[1] is not None:
                if cfg.max_frames is not None and idx >= cfg.max_frames:
                    break

                dets, persons, last_global = _process_pass1_frame(
                    idx=idx,
                    f_prev=buf[0],
                    f_curr=buf[1],
                    f_next=buf[2],
                    m_prev=m_curr,
                    m_next_fwd=m_next,
                    detector=det,
                    guide=guide,
                    global_interval_frames=global_interval_frames,
                    last_global_frame=last_global,
                    scan_all_frames=cfg.scan_all_frames,
                )
                frame_detections.append(dets)
                frame_persons.append(persons)

                idx += 1
                if idx % 50 == 0:
                    print(f"  [Pass 1] Processed {idx}/{reported_frames} frames...")

                if buf[2] is None or (cfg.max_frames is not None and idx >= cfg.max_frames):
                    break

                # Advance sliding window
                buf[0] = buf[1]
                buf[1] = buf[2]
                m_curr = m_next

                if cfg.max_frames is not None and idx + 1 >= cfg.max_frames:
                    buf[2] = None
                    m_next = None
                else:
                    more = prefetcher.next_item()
                    if more is not None:
                        f_more, m_n, s_n = more
                        buf[2] = f_more
                        m_next = m_n
                        cam_transforms.append(m_n)
                        cam_shifts.append(s_n)
                    else:
                        buf[2] = None
                        m_next = None
        finally:
            prefetcher.close()
        n_frames = len(frame_detections)
        cam_transforms = cam_transforms[:n_frames]
        cam_shifts = cam_shifts[:n_frames]

        if cfg.cache_path:
            size_mb = _save_pass1_cache(
                cfg.cache_path,
                cfg,
                width,
                height,
                fps,
                frame_detections,
                frame_persons,
                cam_transforms,
                cam_shifts,
            )
            print(f"  [CACHE] Saved Pass 1 detections -> {cfg.cache_path} ({size_mb:.2f} MB)")

    # --- PASS 1.5: Solve trajectory + targeted zoomed recovery on short gaps ---
    positions, statuses, confidences, recovery_targets = solve_trajectory(
        frame_detections, frame_persons, cam_transforms, width, height, fps
    )

    if cfg.enable_recovery and recovery_targets:
        # Cap recovery reads to <= 60 frames so Pass 1.5 remains snappy
        if len(recovery_targets) > 60:
            step = max(1, len(recovery_targets) // 60)
            recovery_targets = recovery_targets[::step][:60]

        det = _get_detector()
        target_map = {t: (px, py) for t, px, py in recovery_targets}
        cap = cv2.VideoCapture(cfg.source)
        recovered_hits = 0
        for t in sorted(target_map):
            cap.set(cv2.CAP_PROP_POS_FRAMES, t)
            ok, frm = cap.read()
            if not ok:
                continue
            px, py = target_map[t]
            r_balls, r_persons = det.detect_local(
                frm, px, py, roi_size=288, conf=min(0.04, cfg.conf)
            )
            r_balls = [b for b in r_balls if math.hypot(b.x - px, b.y - py) <= 65.0]
            if r_balls:
                annotate_detections(r_balls, None, frame_persons[t] or r_persons)
                frame_detections[t] = deduplicate(frame_detections[t] + r_balls, radius=12.0)
                recovered_hits += len(r_balls)
        cap.release()
        if recovered_hits > 0:
            print(f"  [Pass 1.5] Recovered {recovered_hits} zoomed detections across {len(target_map)} gap frames")
            positions, statuses, confidences, _ = solve_trajectory(
                frame_detections, frame_persons, cam_transforms, width, height, fps
            )

    # --- PASS 2: Stream input video once more and render smooth output (optional) ---
    csv_rows = []
    if cfg.render_video:
        writer = FastVideoWriter(
            cfg.output,
            fps,
            width,
            height,
            cfg.source if cfg.keep_audio else None,
            encoder=cfg.encoder,
        )
        print(f"  [Pass 2] Rendering {n_frames} frames with {writer.encoder_name}...")
        trail: deque = deque(maxlen=max(12, int(round(1.2 * fps))))
        reader = _FrameReader(cfg.source, max_frames=n_frames)
        try:
            for t in range(n_frames):
                frm = reader.next_frame()
                if frm is None:
                    break
                m = cam_transforms[t] if t < len(cam_transforms) else None
                if m is not None and trail:
                    trail = deque(
                        [
                            (
                                int(round(transform_point(m, pt[0], pt[1])[0])),
                                int(round(transform_point(m, pt[0], pt[1])[1])),
                            )
                            for pt in trail
                        ],
                        maxlen=trail.maxlen,
                    )

                pos = positions[t]
                st = statuses[t]
                cf = confidences[t]
                if pos is not None:
                    pt = (int(round(pos[0])), int(round(pos[1])))
                    if trail and math.hypot(pt[0] - trail[-1][0], pt[1] - trail[-1][1]) > 180.0:
                        trail.clear()
                    trail.append(pt)
                else:
                    trail.clear()

                dx, dy, inl = cam_shifts[t] if t < len(cam_shifts) else (0.0, 0.0, 0.0)
                rendered = render_frame(frm, pos, st, cf, trail, t, n_frames, dx, dy)
                writer.write(rendered)

                csv_rows.append(
                    (
                        t,
                        f"{pos[0]:.2f}" if pos is not None else "",
                        f"{pos[1]:.2f}" if pos is not None else "",
                        st,
                        f"{cf:.3f}",
                        f"{dx:.2f}",
                        f"{dy:.2f}",
                        f"{inl:.3f}",
                    )
                )
        finally:
            reader.close()
            writer.release()
    else:
        for t in range(n_frames):
            pos = positions[t]
            st = statuses[t]
            cf = confidences[t]
            dx, dy, inl = cam_shifts[t] if t < len(cam_shifts) else (0.0, 0.0, 0.0)
            csv_rows.append(
                (
                    t,
                    f"{pos[0]:.2f}" if pos is not None else "",
                    f"{pos[1]:.2f}" if pos is not None else "",
                    st,
                    f"{cf:.3f}",
                    f"{dx:.2f}",
                    f"{dy:.2f}",
                    f"{inl:.3f}",
                )
            )

    if cfg.csv_path:
        csv_dir = os.path.dirname(os.path.abspath(cfg.csv_path))
        if csv_dir:
            os.makedirs(csv_dir, exist_ok=True)
        with open(cfg.csv_path, "w", newline="", encoding="utf-8") as fh:
            w_csv = csv.writer(fh)
            w_csv.writerow(("frame", "x", "y", "status", "conf", "cam_dx", "cam_dy", "cam_inlier"))
            w_csv.writerows(csv_rows)

    n_det = sum(1 for s in statuses if s == "detected")
    n_mot = sum(1 for s in statuses if s == "motion")
    n_int = sum(1 for s in statuses if s == "interpolated")
    n_none = sum(1 for s in statuses if s == "none")
    elapsed = time.time() - t_start

    stats = {
        "frames": n_frames,
        "detected": n_det,
        "motion": n_mot,
        "interpolated": n_int,
        "none": n_none,
        "tracked_pct": 100.0 * (n_frames - n_none) / max(1, n_frames),
        "elapsed_s": elapsed,
        "device": detector.device if detector is not None else "cache",
        "cache_used": use_cache,
        "output": cfg.output if cfg.render_video else None,
    }
    dest = f"-> {cfg.output}" if cfg.render_video else "(no video rendered)"
    print(
        f"[DONE] {n_frames} frames in {elapsed:.1f}s {dest}\n"
        f"       YOLO={n_det} ({100*n_det/max(1,n_frames):.1f}%) | "
        f"Motion={n_mot} ({100*n_mot/max(1,n_frames):.1f}%) | "
        f"Interp={n_int} ({100*n_int/max(1,n_frames):.1f}%) | "
        f"None={n_none} ({100*n_none/max(1,n_frames):.1f}%) | "
        f"Total tracked={stats['tracked_pct']:.1f}%"
    )
    return stats
