"""End-to-end two-pass soccer ball detection and tracking pipeline."""
from __future__ import annotations

import csv
import math
import os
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


@dataclass
class TrackerConfig:
    source: str
    output: str = "footage/output/tracked.mp4"
    model_path: str = "models/yolov8m.pt"
    device: str = "auto"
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

    detector = BallDetector(
        model_path=cfg.model_path,
        device=cfg.device,
        ball_class=cfg.ball_class,
        local_roi_size=cfg.local_roi,
        local_imgsz=cfg.local_imgsz,
        global_imgsz=cfg.global_imgsz,
        conf=cfg.conf,
    )
    print(
        f"[INIT] {cfg.source} ({width}x{height} @ {fps:.2f}fps, ~{reported_frames} frames) | "
        f"model={cfg.model_path} | device={detector.device} | ball_cls={detector.ball_class}"
    )

    cam_est = CameraMotionEstimator(target_width=640)
    guide = OnlineGuide(width, height, fps)
    global_interval_frames = max(1, min(15, int(round(cfg.global_interval * fps))))

    frame_detections: List[List[Detection]] = []
    frame_persons: List[List[PersonBox]] = []
    cam_transforms: List[Optional[np.ndarray]] = []
    cam_shifts: List[Tuple[float, float, float]] = []

    # --- PASS 1: Streaming 3-frame buffer detection & camera motion ---
    cap = cv2.VideoCapture(cfg.source)
    ok, f0 = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("Failed to read first frame from input video")

    buf: List[Optional[np.ndarray]] = [None, f0, None]
    m_curr: Optional[np.ndarray] = None
    cam_transforms.append(None)
    cam_shifts.append((0.0, 0.0, 0.0))

    ok_next, f_next = cap.read()
    if ok_next and (cfg.max_frames is None or cfg.max_frames > 1):
        buf[2] = f_next
        m_next, dx_n, dy_n, inl_n = cam_est.estimate_pair(f0, f_next)
        cam_transforms.append(m_next)
        cam_shifts.append((dx_n, dy_n, inl_n))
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
            detector=detector,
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
            ok_more, f_more = cap.read()
            if ok_more:
                buf[2] = f_more
                m_next, dx_n, dy_n, inl_n = cam_est.estimate_pair(buf[1], f_more)
                cam_transforms.append(m_next)
                cam_shifts.append((dx_n, dy_n, inl_n))
            else:
                buf[2] = None
                m_next = None

    cap.release()
    n_frames = len(frame_detections)
    cam_transforms = cam_transforms[:n_frames]
    cam_shifts = cam_shifts[:n_frames]

    # --- PASS 1.5: Solve trajectory + targeted zoomed recovery on short gaps ---
    positions, statuses, confidences, recovery_targets = solve_trajectory(
        frame_detections, frame_persons, cam_transforms, width, height, fps
    )

    if recovery_targets:
        # Cap recovery reads to <= 60 frames so Pass 1.5 remains snappy
        if len(recovery_targets) > 60:
            step = max(1, len(recovery_targets) // 60)
            recovery_targets = recovery_targets[::step][:60]

        target_map = {t: (px, py) for t, px, py in recovery_targets}
        cap = cv2.VideoCapture(cfg.source)
        recovered_hits = 0
        for t in sorted(target_map):
            cap.set(cv2.CAP_PROP_POS_FRAMES, t)
            ok, frm = cap.read()
            if not ok:
                continue
            px, py = target_map[t]
            r_balls, r_persons = detector.detect_local(
                frm, px, py, roi_size=288, conf=min(0.04, cfg.conf)
            )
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

    # --- PASS 2: Stream input video once more and render smooth output ---
    writer = FastVideoWriter(
        cfg.output, fps, width, height, cfg.source if cfg.keep_audio else None
    )
    trail: deque = deque(maxlen=max(12, int(round(1.2 * fps))))
    csv_rows = []
    cap = cv2.VideoCapture(cfg.source)
    try:
        for t in range(n_frames):
            ok, frm = cap.read()
            if not ok:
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
        cap.release()
        writer.release()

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
        "device": detector.device,
        "output": cfg.output,
    }
    print(
        f"[DONE] {n_frames} frames in {elapsed:.1f}s -> {cfg.output}\n"
        f"       YOLO={n_det} ({100*n_det/max(1,n_frames):.1f}%) | "
        f"Motion={n_mot} ({100*n_mot/max(1,n_frames):.1f}%) | "
        f"Interp={n_int} ({100*n_int/max(1,n_frames):.1f}%) | "
        f"None={n_none} ({100*n_none/max(1,n_frames):.1f}%) | "
        f"Total tracked={stats['tracked_pct']:.1f}%"
    )
    return stats
