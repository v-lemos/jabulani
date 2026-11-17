"""
Football ball tracker: YOLO detection + Kalman smoothing.

Install:  pip install ultralytics opencv-python numpy
Usage:    python track_ball.py match.mp4 -o tracked.mp4 --csv ball.csv
"""
import argparse
import csv
import os
from collections import deque

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")

import cv2
import numpy as np

BALL_CLASS = 32  # COCO "sports ball"


class BallTracker:
    """Kalman tracker over per-frame (x, y, conf) candidates."""

    def __init__(self, width, gate=0.05, gate_cap=3, start_conf=0.4, max_lost=15, min_hits=3):
        self.base_gate = gate * width
        self.gate_cap, self.start_conf, self.max_lost = gate_cap, start_conf, max_lost
        self.min_hits = min_hits
        self.kf, self.lost, self.hits = None, 0, 0

    @staticmethod
    def _make_kalman():
        kf = cv2.KalmanFilter(4, 2)  # state: x, y, vx, vy
        kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32
        )
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1
        kf.errorCovPost = np.eye(4, dtype=np.float32)
        return kf

    def update(self, cands):
        """cands: list of (x, y, conf). Returns ((x, y) or None, status)."""
        pred = self.kf.predict()[:2].ravel() if self.kf is not None else None

        pick = None
        if cands:
            if pred is None:  # no track: only start on a confident detection
                best = max(cands, key=lambda c: c[2])
                pick = best if best[2] >= self.start_conf else None
            else:  # have a track: pick best candidate near the prediction
                gate = self.base_gate * min(1 + self.lost, self.gate_cap)
                near = [c for c in cands if np.hypot(c[0] - pred[0], c[1] - pred[1]) < gate]
                pick = max(near, key=lambda c: c[2]) if near else None

        if pick is not None:
            x, y, _ = pick
            if self.kf is None:
                self.kf = self._make_kalman()
                self.kf.statePost = np.array([[x], [y], [0], [0]], np.float32)
                self.hits = 0
            else:
                self.kf.correct(np.array([[x], [y]], np.float32))
            self.lost, self.hits = 0, self.hits + 1
            return self.kf.statePost[:2].ravel().copy(), "detected"

        if self.kf is not None:
            self.lost += 1
            if self.lost > self.max_lost or self.hits < self.min_hits:  # unconfirmed tracks don't coast
                self.kf, self.lost, self.hits = None, 0, 0
                return None, "none"
            self.kf.statePost[2:] *= 0.85  # damp velocity while coasting
            return pred, "predicted"
        return None, "none"


def main():
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("-o", "--out", default="footage/tracked.mp4")
    ap.add_argument("--csv", default=None, help="optional per-frame positions")
    ap.add_argument("--model", default="yolov8m.pt", help="any YOLO weights")
    ap.add_argument("--imgsz", type=int, default=1280, help="bigger = better for small balls")
    ap.add_argument("--conf", type=float, default=0.15, help="min confidence to follow a track")
    ap.add_argument("--start-conf", type=float, default=0.4, help="min confidence to START a track")
    ap.add_argument("--gate", type=float, default=0.05, help="match radius, fraction of frame width")
    ap.add_argument("--max-lost", type=int, default=15, help="frames to coast before dropping track")
    args = ap.parse_args()

    model = YOLO(args.model)
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video source: {args.source}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    tracker = BallTracker(w, args.gate, 3, args.start_conf, args.max_lost)
    trail = deque(maxlen=40)
    rows, idx = [], 0

    print(f"Tracking {args.source} -> {args.out} ({w}x{h} @ {fps:.1f}fps, {total} frames)...")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = model.predict(
            frame, imgsz=args.imgsz, conf=args.conf, classes=[BALL_CLASS], verbose=False
        )[0]
        cands = [
            ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, float(c))
            for b, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy())
        ]
        pos, status = tracker.update(cands)

        if pos is not None:
            p = (int(pos[0]), int(pos[1]))
            trail.append(p)
            color = (0, 255, 0) if status == "detected" else (0, 200, 255)
            cv2.circle(frame, p, 12, color, 2)
            for a, b in zip(trail, list(trail)[1:]):
                cv2.line(frame, a, b, (0, 0, 255), 2)
        else:
            trail.clear()

        rows.append((idx, *(pos if pos is not None else ("", "")), status))
        writer.write(frame)
        idx += 1
        if idx % 50 == 0:
            pct = (idx / total * 100.0) if total > 0 else 0
            print(f"  Frame {idx}/{total} ({pct:.1f}%)...")

    cap.release()
    writer.release()
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            csv.writer(f).writerows([("frame", "x", "y", "status"), *rows])
    print(f"Done: {idx} frames -> {args.out}")


if __name__ == "__main__":
    main()
