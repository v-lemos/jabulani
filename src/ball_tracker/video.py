"""Video writer (FFmpeg faststart MP4) and trajectory overlay renderer."""
from __future__ import annotations

import math
import os
import shutil
import subprocess
from collections import deque
from typing import Optional, Tuple

import cv2
import numpy as np


class FastVideoWriter:
    """Write H.264 MP4 with +faststart (seekable) and optional audio preservation."""

    def __init__(
        self,
        output_path: str,
        fps: float,
        width: int,
        height: int,
        audio_source: Optional[str] = None,
    ):
        self.process: Optional[subprocess.Popen] = None
        self.writer: Optional[cv2.VideoWriter] = None
        self.output_path = output_path

        out_dir = os.path.dirname(os.path.abspath(output_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        if shutil.which("ffmpeg"):
            cmd = [
                "ffmpeg",
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x{height}",
                "-r",
                f"{fps:.6f}",
                "-i",
                "-",
            ]
            has_audio = bool(audio_source and os.path.isfile(audio_source))
            if has_audio:
                cmd += ["-i", audio_source, "-map", "0:v:0", "-map", "1:a:0?"]
            else:
                cmd += ["-map", "0:v:0"]
            cmd += [
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-g",
                str(max(1, int(round(fps)))),
            ]
            if has_audio:
                cmd += ["-c:a", "aac", "-b:a", "128k", "-shortest"]
            cmd += ["-movflags", "+faststart", output_path]

            try:
                self.process = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError as exc:
                print(f"[WARN] Could not launch FFmpeg ({exc}); falling back to OpenCV VideoWriter.")
                self.process = None

        if self.process is None:
            for codec in ("avc1", "mp4v", "XVID"):
                writer = cv2.VideoWriter(
                    output_path, cv2.VideoWriter_fourcc(*codec), fps, (width, height)
                )
                if writer.isOpened():
                    self.writer = writer
                    break
                writer.release()
            if self.writer is None:
                raise RuntimeError(f"Unable to open output video writer for {output_path}")

    def write(self, frame: np.ndarray) -> None:
        if self.process is not None:
            if self.process.poll() is not None:
                raise RuntimeError("FFmpeg exited prematurely while encoding video")
            assert self.process.stdin is not None
            self.process.stdin.write(frame.tobytes())
        elif self.writer is not None:
            self.writer.write(frame)

    def release(self) -> None:
        if self.process is not None:
            if self.process.stdin is not None:
                try:
                    self.process.stdin.close()
                except OSError:
                    pass
            code = self.process.wait()
            self.process = None
            if code != 0:
                print(f"[WARN] FFmpeg exited with status {code}; check output file.")
        if self.writer is not None:
            self.writer.release()
            self.writer = None


def render_frame(
    frame: np.ndarray,
    pos: Optional[Tuple[float, float]],
    status: str,
    conf: float,
    trail: deque,
    frame_idx: int,
    total_frames: int,
    cam_dx: float,
    cam_dy: float,
) -> np.ndarray:
    """Draw the ball marker, tapered trail, and compact HUD overlay."""
    out = frame.copy()

    # Tapered trajectory trail
    pts = list(trail)
    n_pts = len(pts)
    for i in range(1, n_pts):
        p1 = pts[i - 1]
        p2 = pts[i]
        if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) > 180.0:
            continue
        frac = i / float(max(1, n_pts - 1))
        color = (0, int(round(160 * (1.0 - frac))), int(round(120 + 135 * frac)))
        thickness = 1 if frac < 0.45 else (2 if frac < 0.85 else 3)
        cv2.line(out, p1, p2, color, thickness, cv2.LINE_AA)

    # Current ball marker
    if pos is not None:
        bx, by = int(round(pos[0])), int(round(pos[1]))
        if status == "detected":
            ring_color = (0, 230, 0)
        elif status == "motion":
            ring_color = (200, 230, 0)
        else:
            ring_color = (0, 180, 255)
        cv2.circle(out, (bx, by), 12, ring_color, 2, cv2.LINE_AA)
        cv2.circle(out, (bx, by), 3, ring_color, -1, cv2.LINE_AA)

    # Translucent compact HUD
    hud_w = 510
    hud_h = 34
    overlay = out[:hud_h, :hud_w].copy()
    cv2.rectangle(overlay, (0, 0), (hud_w, hud_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.55, out[:hud_h, :hud_w], 0.45, 0, out[:hud_h, :hud_w])

    hud_text = (
        f"f={frame_idx}/{max(0, total_frames - 1)} | {status.upper()} "
        f"conf={conf:.2f} | cam=({cam_dx:+.1f},{cam_dy:+.1f})"
    )
    cv2.putText(
        out, hud_text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA
    )
    return out
