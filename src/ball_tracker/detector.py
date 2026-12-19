"""YOLO-based ball and person detector with motion & player-overlap annotation."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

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


def select_device(requested: str = "auto") -> str:
    """Select the best available torch inference device."""
    import torch

    req = (requested or "auto").strip().lower()
    if req != "auto":
        return req
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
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
    """Hybrid local-crop and native-resolution global YOLO detector."""

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        ball_class: Optional[int] = None,
        local_roi_size: int = 384,
        local_imgsz: int = 640,
        global_imgsz: int = 1920,
        conf: float = 0.05,
        person_conf: float = 0.25,
    ):
        from ultralytics import YOLO

        self.device = select_device(device)
        self.model = YOLO(model_path)
        auto_ball, auto_person = _resolve_classes(self.model)
        self.ball_class = auto_ball if ball_class is None else int(ball_class)
        self.person_class = auto_person
        self.local_roi_size = int(local_roi_size)
        self.local_imgsz = int(local_imgsz)
        self.global_imgsz = int(global_imgsz)
        self.conf = float(conf)
        self.person_conf = float(person_conf)

        self._classes = [self.ball_class]
        if self.person_class is not None and self.person_class != self.ball_class:
            self._classes = [self.person_class, self.ball_class]

    def _run_predict(
        self,
        image: np.ndarray,
        imgsz: int,
        conf: float,
        offset_x: float,
        offset_y: float,
        source: str,
    ) -> Tuple[List[Detection], List[PersonBox]]:
        result = self.model.predict(
            image,
            imgsz=int(imgsz),
            conf=float(conf),
            classes=self._classes,
            device=self.device,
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
            crop,
            imgsz=self.local_imgsz,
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
            frame,
            imgsz=self.global_imgsz,
            conf=self.conf if conf is None else float(conf),
            offset_x=0.0,
            offset_y=0.0,
            source="yolo_global",
        )
