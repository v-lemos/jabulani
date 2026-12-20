"""YOLO-based ball and person detector with motion & player-overlap annotation."""
from __future__ import annotations

import importlib.util
import math
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")

PersonBox = Tuple[float, float, float, float]  # x1, y1, x2, y2


@dataclass
class Detection:
    """Single ball candidate detection in full-frame coordinates."""

    x: float
    y: float
    conf: float
    bw: float
    bh: float
    source: str  # "yolo_local" | "yolo_global" | "motion"
    motion_energy: float = 0.0
    in_person: str = "none"  # "none" | "feet" | "upper"


def is_apple_silicon() -> bool:
    """Return True when running natively on Apple Silicon macOS."""
    return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


def coreml_available() -> bool:
    """Return True if coremltools is importable in the current environment."""
    return importlib.util.find_spec("coremltools") is not None


def compute_global_shape(
    frame_size: Optional[Tuple[int, int]], global_imgsz: int
) -> Tuple[int, int]:
    """Compute a 32-aligned (height, width) matching the video aspect ratio."""
    size = max(32, int(math.ceil(int(global_imgsz) / 32.0)) * 32)
    if frame_size is None:
        return (size, size)
    w, h = frame_size
    if w <= 0 or h <= 0:
        return (size, size)
    scale = float(global_imgsz) / float(max(w, h))
    gh = max(32, int(math.ceil((h * scale) / 32.0)) * 32)
    gw = max(32, int(math.ceil((w * scale) / 32.0)) * 32)
    return (gh, gw)


def _ensure_coreml_model(
    model_path: str,
    imgsz: Tuple[int, int],
    half: bool = True,
) -> Path:
    """Export and cache a CoreML .mlpackage for the given (h, w) input shape."""
    from ultralytics import YOLO

    src = Path(model_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"YOLO weights not found: {model_path}")

    h, w = int(imgsz[0]), int(imgsz[1])
    precision = "fp16" if half else "fp32"
    cache_dir = src.parent / ".coreml"
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{src.stem}_{h}x{w}_{precision}.mlpackage"

    if target.is_dir() and target.stat().st_mtime >= src.stat().st_mtime:
        return target

    print(
        f"[COREML] Exporting {model_path} ({h}x{w}, {precision.upper()}) -> "
        f"{target} (one-time)..."
    )
    tmp_pt = cache_dir / f".export_{src.stem}_{h}x{w}_{os.getpid()}.pt"
    exported_path: Optional[Path] = None
    try:
        if tmp_pt.exists() or tmp_pt.is_symlink():
            tmp_pt.unlink()
        tmp_pt.symlink_to(src)
        export_result = YOLO(str(tmp_pt)).export(
            format="coreml",
            imgsz=[h, w],
            half=half,
            nms=False,
            device="cpu",
        )
        exported_path = Path(export_result) if export_result else tmp_pt.with_suffix(".mlpackage")
        if not exported_path.exists():
            raise RuntimeError(f"CoreML export did not create expected package: {exported_path}")
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(exported_path), str(target))
        exported_path = None
    finally:
        if tmp_pt.exists() or tmp_pt.is_symlink():
            tmp_pt.unlink()
        default_pkg = tmp_pt.with_suffix(".mlpackage")
        if default_pkg.exists():
            shutil.rmtree(default_pkg, ignore_errors=True)
        if exported_path is not None and exported_path.exists() and exported_path != target:
            shutil.rmtree(exported_path, ignore_errors=True)

    return target


def select_device(requested: str = "auto") -> str:
    """Select the best available inference device."""
    req = (requested or "auto").strip().lower()
    if req in ("coreml", "ane"):
        return "coreml"
    if req != "auto":
        return req

    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _resolve_classes(model) -> Tuple[int, Optional[int]]:
    """Resolve (ball_class, person_class) from YOLO model class names."""
    names = getattr(model, "names", None)
    ball_cls: Optional[int] = None
    person_cls: Optional[int] = None

    items = []
    if isinstance(names, dict):
        items = [(int(k), str(v)) for k, v in names.items()]
    elif isinstance(names, (list, tuple)):
        items = [(i, str(v)) for i, v in enumerate(names)]

    for idx, name in items:
        low = name.lower()
        if ball_cls is None and "ball" in low:
            ball_cls = idx
        if person_cls is None and low == "person":
            person_cls = idx

    if ball_cls is None:
        if len(items) == 1:
            ball_cls = items[0][0]
        else:
            ball_cls = 32  # COCO sports ball
    return ball_cls, person_cls


def deduplicate(detections: Sequence[Detection], radius: float = 14.0) -> List[Detection]:
    """Merge overlapping detections, preferring YOLO over motion and higher confidence."""
    source_rank = {"yolo_global": 2, "yolo_local": 2, "motion": 1}
    ordered = sorted(
        detections,
        key=lambda d: (source_rank.get(d.source, 0), d.conf, d.motion_energy),
        reverse=True,
    )
    kept: List[Detection] = []
    for det in ordered:
        matched = False
        for prior in kept:
            if math.hypot(det.x - prior.x, det.y - prior.y) <= radius:
                if det.motion_energy > prior.motion_energy:
                    prior.motion_energy = det.motion_energy
                matched = True
                break
        if not matched:
            kept.append(
                Detection(
                    x=det.x,
                    y=det.y,
                    conf=det.conf,
                    bw=det.bw,
                    bh=det.bh,
                    source=det.source,
                    motion_energy=det.motion_energy,
                    in_person=det.in_person,
                )
            )
    return kept


def annotate_detections(
    detections: Sequence[Detection],
    motion_map: Optional[np.ndarray],
    person_boxes: Sequence[PersonBox],
) -> None:
    """Annotate detections with local motion energy and player overlap flags."""
    h, w = motion_map.shape[:2] if motion_map is not None else (0, 0)
    for det in detections:
        if motion_map is not None and h > 0 and w > 0:
            half_w = max(5.0, det.bw * 0.5 + 3.0)
            half_h = max(5.0, det.bh * 0.5 + 3.0)
            x1 = max(0, int(math.floor(det.x - half_w)))
            y1 = max(0, int(math.floor(det.y - half_h)))
            x2 = min(w, int(math.ceil(det.x + half_w)))
            y2 = min(h, int(math.ceil(det.y + half_h)))
            if x2 > x1 and y2 > y1:
                patch = motion_map[y1:y2, x1:x2]
                det.motion_energy = float(np.percentile(patch, 90))

        det.in_person = "none"
        for px1, py1, px2, py2 in person_boxes:
            ph = py2 - py1
            if ph <= 0 or (px2 - px1) <= 0:
                continue
            if (px1 - 4.0) <= det.x <= (px2 + 4.0) and (py1 - 2.0) <= det.y <= (py2 + 4.0):
                upper_cut = py1 + 0.72 * ph
                if det.y <= upper_cut:
                    det.in_person = "upper"
                    break
                det.in_person = "feet"


class BallDetector:
    """Hybrid local-crop and native-resolution global YOLO detector.

    Automatically uses CoreML (Apple Neural Engine, FP16) on Apple Silicon when
    coremltools is installed, and PyTorch (CUDA/MPS FP16 or CPU FP32) elsewhere.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        backend: str = "auto",
        frame_size: Optional[Tuple[int, int]] = None,
        ball_class: Optional[int] = None,
        local_roi_size: int = 384,
        local_imgsz: int = 640,
        global_imgsz: int = 1920,
        conf: float = 0.05,
        person_conf: float = 0.25,
    ):
        from ultralytics import YOLO

        self.local_roi_size = int(local_roi_size)
        self.local_imgsz = int(local_imgsz)
        self.global_imgsz = int(global_imgsz)
        self.conf = float(conf)
        self.person_conf = float(person_conf)

        req_backend = (backend or "auto").strip().lower()
        req_device = (device or "auto").strip().lower()
        is_mlpackage = model_path.lower().endswith(".mlpackage")

        explicit_coreml = is_mlpackage or req_backend == "coreml" or req_device in ("coreml", "ane")
        auto_coreml = (
            req_backend == "auto"
            and req_device == "auto"
            and is_apple_silicon()
            and model_path.lower().endswith(".pt")
            and coreml_available()
        )

        if explicit_coreml:
            if sys.platform != "darwin":
                raise RuntimeError("CoreML backend is only supported on macOS.")
            if not coreml_available():
                raise RuntimeError(
                    "CoreML backend requested, but coremltools is not installed. "
                    'Install with: pip install "coremltools>=9.0" "numpy>=1.26.0,<=2.3.5"'
                )
            use_coreml = True
        elif auto_coreml:
            use_coreml = True
        else:
            if req_backend == "auto" and req_device == "auto" and is_apple_silicon() and not coreml_available():
                print(
                    "[INFO] coremltools not installed; falling back to PyTorch. "
                    'Install with: pip install "coremltools>=9.0" "numpy>=1.26.0,<=2.3.5"'
                )
            use_coreml = False

        if use_coreml:
            self.backend = "coreml"
            self.device = "coreml"
            self.use_half = True
            self.local_shape = (self.local_imgsz, self.local_imgsz)
            self.global_shape = compute_global_shape(frame_size, self.global_imgsz)

            if is_mlpackage:
                self.local_model = YOLO(model_path, task="detect")
                self.global_model = self.local_model
                self.model = self.local_model
                self.backend_label = f"coreml({Path(model_path).name})"
            else:
                local_pkg = _ensure_coreml_model(model_path, self.local_shape, half=True)
                global_pkg = (
                    local_pkg
                    if self.global_shape == self.local_shape
                    else _ensure_coreml_model(model_path, self.global_shape, half=True)
                )
                self.local_model = YOLO(str(local_pkg), task="detect")
                self.global_model = (
                    self.local_model
                    if global_pkg == local_pkg
                    else YOLO(str(global_pkg), task="detect")
                )
                self.model = self.local_model
                self.backend_label = (
                    f"coreml(ANE FP16, local={self.local_shape[0]}x{self.local_shape[1]}, "
                    f"global={self.global_shape[0]}x{self.global_shape[1]})"
                )
            auto_ball, auto_person = _resolve_classes(self.local_model)
        else:
            self.backend = "pytorch"
            self.device = select_device(device)
            self.model = YOLO(model_path)
            self.local_model = self.model
            self.global_model = self.model
            self.local_shape = (self.local_imgsz, self.local_imgsz)
            self.global_shape = (self.global_imgsz, self.global_imgsz)
            self.use_half = self.device.startswith("cuda") or self.device == "mps"
            self.backend_label = f"pytorch({self.device}, {'FP16' if self.use_half else 'FP32'})"
            auto_ball, auto_person = _resolve_classes(self.model)

        self.ball_class = auto_ball if ball_class is None else int(ball_class)
        self.person_class = auto_person

        self._classes = [self.ball_class]
        if self.person_class is not None and self.person_class != self.ball_class:
            self._classes = [self.person_class, self.ball_class]

    def _run_predict(
        self,
        model,
        image: np.ndarray,
        imgsz: Union[int, Tuple[int, int]],
        conf: float,
        offset_x: float,
        offset_y: float,
        source: str,
    ) -> Tuple[List[Detection], List[PersonBox]]:
        if self.backend == "coreml":
            result = model.predict(
                image,
                imgsz=imgsz,
                conf=float(conf),
                classes=self._classes,
                device="cpu",
                verbose=False,
            )[0]
        else:
            result = model.predict(
                image,
                imgsz=int(imgsz),
                conf=float(conf),
                classes=self._classes,
                device=self.device,
                half=self.use_half,
                verbose=False,
            )[0]
        balls: List[Detection] = []
        persons: List[PersonBox] = []
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return balls, persons

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy().astype(int)

        for box, c, cls_id in zip(xyxy, confs, clss):
            x1 = offset_x + float(box[0])
            y1 = offset_y + float(box[1])
            x2 = offset_x + float(box[2])
            y2 = offset_y + float(box[3])
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            conf_val = float(c)

            if self.person_class is not None and cls_id == self.person_class:
                if conf_val >= self.person_conf and bw > 4 and bh > 8:
                    persons.append((x1, y1, x2, y2))
                continue

            if cls_id != self.ball_class:
                continue
            if bw <= 1.0 or bh <= 1.0 or max(bw, bh) > 75.0:
                continue
            aspect = max(bw, bh) / max(1e-3, min(bw, bh))
            if aspect > 3.2:
                continue
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5
            if math.isfinite(cx) and math.isfinite(cy):
                balls.append(Detection(x=cx, y=cy, conf=conf_val, bw=bw, bh=bh, source=source))

        return balls, persons

    def detect_local(
        self,
        frame: np.ndarray,
        center_x: float,
        center_y: float,
        roi_size: Optional[int] = None,
        conf: Optional[float] = None,
    ) -> Tuple[List[Detection], List[PersonBox]]:
        """Run high-resolution cropped inference around a predicted location."""
        h, w = frame.shape[:2]
        side = int(roi_size or self.local_roi_size)
        side = max(64, min(side, min(w, h)))
        x1 = max(0, min(int(round(center_x - side * 0.5)), w - side))
        y1 = max(0, min(int(round(center_y - side * 0.5)), h - side))
        crop = frame[y1:y1 + side, x1:x1 + side]
        if crop.size == 0:
            return [], []
        return self._run_predict(
            self.local_model,
            crop,
            imgsz=self.local_shape if self.backend == "coreml" else self.local_imgsz,
            conf=self.conf if conf is None else float(conf),
            offset_x=float(x1),
            offset_y=float(y1),
            source="yolo_local",
        )

    def detect_global(
        self,
        frame: np.ndarray,
        conf: Optional[float] = None,
    ) -> Tuple[List[Detection], List[PersonBox]]:
        """Run full-frame native-resolution inference covering pitch and sky."""
        return self._run_predict(
            self.global_model,
            frame,
            imgsz=self.global_shape if self.backend == "coreml" else self.global_imgsz,
            conf=self.conf if conf is None else float(conf),
            offset_x=0.0,
            offset_y=0.0,
            source="yolo_global",
        )
