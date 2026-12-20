"""Video writer (FFmpeg faststart MP4) and trajectory overlay renderer."""
from __future__ import annotations

import math
import os
import platform
import shutil
import subprocess
import sys
from collections import deque
from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


@lru_cache(maxsize=8)
def _probe_ffmpeg_encoder(codec: str, extra_args: Tuple[str, ...]) -> bool:
    """Test whether an FFmpeg H.264 encoder works on the current machine."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=64x64:d=0.04",
        "-frames:v",
        "1",
        "-c:v",
        codec,
        *extra_args,
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _encoder_args(name: str, fps: float) -> Tuple[str, List[str]]:
    gop = str(max(1, int(round(fps))))
    if name == "videotoolbox":
        if sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64"):
            return (
                "h264_videotoolbox",
                ["-q:v", "68", "-allow_sw", "1", "-pix_fmt", "yuv420p", "-g", gop],
            )
        return (
            "h264_videotoolbox",
            ["-b:v", "12M", "-allow_sw", "1", "-pix_fmt", "yuv420p", "-g", gop],
        )
    if name == "nvenc":
        return (
            "h264_nvenc",
            ["-preset", "p4", "-cq", "20", "-pix_fmt", "yuv420p", "-g", gop],
        )
    return (
        "libx264",
        ["-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-g", gop],
    )


def _select_h264_encoder(requested: str, fps: float) -> Tuple[str, List[str]]:
    """Choose the fastest working H.264 encoder for the current platform."""
    req = (requested or "auto").strip().lower()
    if req == "libx264":
        codec, extra = _encoder_args("libx264", fps)
        return codec, ["-c:v", codec, *extra]

    if req == "auto":
        candidates = ["videotoolbox", "libx264"] if sys.platform == "darwin" else ["nvenc", "libx264"]
        for cand in candidates:
            codec, extra = _encoder_args(cand, fps)
            if cand == "libx264" or _probe_ffmpeg_encoder(codec, tuple(extra)):
                return codec, ["-c:v", codec, *extra]
        codec, extra = _encoder_args("libx264", fps)
        return codec, ["-c:v", codec, *extra]

    codec, extra = _encoder_args(req, fps)
    if _probe_ffmpeg_encoder(codec, tuple(extra)):
        return codec, ["-c:v", codec, *extra]

    print(f"[WARN] Encoder '{codec}' unavailable; falling back to libx264.")
    codec, extra = _encoder_args("libx264", fps)
    return codec, ["-c:v", codec, *extra]


class FastVideoWriter:
    """Write H.264 MP4 with +faststart (seekable), hardware encoding when available."""

    def __init__(
        self,
        output_path: str,
        fps: float,
        width: int,
        height: int,
        audio_source: Optional[str] = None,
        encoder: str = "auto",
    ):
        self.process: Optional[subprocess.Popen] = None
        self.writer: Optional[cv2.VideoWriter] = None
        self.output_path = output_path
        self.encoder_name = "opencv"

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
            self.encoder_name, codec_args = _select_h264_encoder(encoder, fps)
            cmd += codec_args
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
