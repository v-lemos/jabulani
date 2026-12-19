"""CLI entrypoint for the soccer ball detection and tracking pipeline."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ball_tracker import TrackerConfig, run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Soccer ball tracker with CMC, 3-frame motion cues, hybrid YOLO, and DAG solving"
    )
    parser.add_argument("source", help="Input match video path")
    parser.add_argument("-o", "--out", default="footage/output/tracked.mp4", help="Output video path")
    parser.add_argument("--model", default="models/yolov8m.pt", help="YOLO weights path")
    parser.add_argument("--device", default="auto", help="Inference device: auto, mps, cuda, or cpu")
    parser.add_argument("--ball-class", type=int, default=None, help="Ball class index (auto-detected if omitted)")
    parser.add_argument("--conf", type=float, default=0.05, help="YOLO ball confidence threshold")
    parser.add_argument("--global-imgsz", type=int, default=1920, help="Full-frame YOLO inference size")
    parser.add_argument("--local-roi", type=int, default=384, help="Local pursuit crop size in pixels")
    parser.add_argument("--local-imgsz", type=int, default=640, help="Local pursuit YOLO inference size")
    parser.add_argument("--global-interval", type=float, default=0.5, help="Safety global scan interval (seconds)")
    parser.add_argument("--scan-all-frames", action="store_true", help="Run global 1920px scan on every frame")
    parser.add_argument("--no-audio", action="store_true", help="Do not copy source audio to output")
    parser.add_argument("--csv", default=None, help="Optional diagnostics CSV output path")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional max frame limit")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cfg = TrackerConfig(
        source=args.source,
        output=args.out,
        model_path=args.model,
        device=args.device,
        ball_class=args.ball_class,
        conf=args.conf,
        global_imgsz=args.global_imgsz,
        local_roi=args.local_roi,
        local_imgsz=args.local_imgsz,
        global_interval=args.global_interval,
        scan_all_frames=args.scan_all_frames,
        keep_audio=not args.no_audio,
        csv_path=args.csv,
        max_frames=args.max_frames,
    )
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
