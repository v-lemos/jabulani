"""Online crop guide and offline global DAG ball trajectory solver."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .camera import compose_transforms, invert_affine, transform_point, transform_velocity
from .detector import Detection, PersonBox


class OnlineGuide:
    """Lightweight camera-compensated guide used only during Pass 1 to aim local crops."""

    def __init__(self, width: int, height: int, fps: float):
        self.width = int(width)
        self.height = int(height)
        self.fps = max(1.0, float(fps))
        self.fps_scale = min(1.0, 30.0 / self.fps)
        self.diag = math.hypot(width, height)
        self.max_speed = 1.05 * self.diag / self.fps
        self.max_lost = max(4, int(round(0.45 * self.fps)))
        self.gravity = 0.65 * (30.0 / self.fps) ** 2
        self._stat_limit = max(8, int(round(0.35 * self.fps)))

        self.active = False
        self.x = 0.0
        self.y = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.lost = 0
        self._cand_x: Optional[float] = None
        self._cand_y: Optional[float] = None
        self._cand_hits = 0
        self._stat_x = 0.0
        self._stat_y = 0.0
        self._stat_streak = 0
        self._blocked_spots: List[Tuple[float, float]] = []

    def _is_blocked(self, x: float, y: float) -> bool:
        return any(math.hypot(x - bx, y - by) <= 14.0 for bx, by in self._blocked_spots)

    def apply_camera(self, matrix: Optional[np.ndarray]) -> None:
        if matrix is None:
            return
        if self.active:
            self.x, self.y = transform_point(matrix, self.x, self.y)
            self.vx, self.vy = transform_velocity(matrix, self.vx, self.vy)
        if self._cand_x is not None and self._cand_y is not None:
            self._cand_x, self._cand_y = transform_point(matrix, self._cand_x, self._cand_y)
        if self._stat_streak > 0:
            self._stat_x, self._stat_y = transform_point(matrix, self._stat_x, self._stat_y)
        if self._blocked_spots:
            self._blocked_spots = [transform_point(matrix, bx, by) for bx, by in self._blocked_spots]

    def predict(self) -> Optional[Tuple[float, float]]:
        if not self.active:
            return None
        if self.y < self.height * 0.72 and (self.vy < -2.0 or self.vy > 2.0):
            self.vy += self.gravity
        self.x += self.vx
        self.y += self.vy
        return self.x, self.y

    def update(self, detections: Sequence[Detection]) -> bool:
        """Update guide from current frame detections; returns True if locked on a YOLO hit."""
        yolo = [d for d in detections if d.source != "motion" and not self._is_blocked(d.x, d.y)]

        mot_ok = 12.0 * self.fps_scale
        mot_strong = 16.0 * self.fps_scale
        mot_good = 14.0 * self.fps_scale
        mot_low = 10.0 * self.fps_scale

        if not self.active:
            credible = [
                d for d in yolo
                if d.in_person != "upper"
                and (d.motion_energy >= mot_ok or d.conf >= 0.70)
                and (d.conf >= 0.14 or d.motion_energy >= 22.0 * self.fps_scale)
            ]
            if not credible:
                self._cand_x = None
                self._cand_hits = 0
                return False

            if self._cand_x is not None and self._cand_y is not None:
                near = [
                    d for d in credible
                    if math.hypot(d.x - self._cand_x, d.y - self._cand_y) <= max(65.0, self.max_speed * 1.2)
                ]
                if near:
                    best = max(near, key=lambda d: d.conf + 0.004 * d.motion_energy)
                    self.active = True
                    self.vx = float(np.clip(best.x - self._cand_x, -self.max_speed, self.max_speed))
                    self.vy = float(np.clip(best.y - self._cand_y, -self.max_speed, self.max_speed))
                    self.x, self.y = best.x, best.y
                    self.lost = 0
                    self._stat_streak = 0
                    self._cand_x = None
                    self._cand_hits = 0
                    return True

            best = max(credible, key=lambda d: d.conf + 0.004 * d.motion_energy)
            if best.conf >= 0.55 and best.motion_energy >= mot_strong:
                self.active = True
                self.x, self.y = best.x, best.y
                self.vx, self.vy = 0.0, 0.0
                self.lost = 0
                self._stat_streak = 0
                self._cand_x = None
                self._cand_hits = 0
                return True

            self._cand_x, self._cand_y = best.x, best.y
            self._cand_hits = 1
            return False

        gate = max(65.0, self.max_speed * (self.lost + 1) * 1.15 + 30.0)
        best_det: Optional[Detection] = None
        best_score = -1e9
        for d in yolo:
            if d.in_person == "upper" and d.conf < 0.30:
                continue
            if not (d.conf >= 0.20 or (d.conf >= 0.10 and d.motion_energy >= mot_strong)):
                continue
            dist = math.hypot(d.x - self.x, d.y - self.y)
            if dist > gate:
                continue
            # Never jump across space onto a stationary background spot or weak player box
            if dist > 55.0 and (d.motion_energy < mot_low or (d.in_person != "none" and d.conf < 0.35)):
                continue
            score = (
                1.6 * d.conf
                + (0.85 if d.motion_energy >= mot_good else -1.10)
                - (0.8 if d.in_person == "upper" else (0.45 if d.in_person == "feet" and d.conf < 0.45 else 0.0))
                - 1.2 * (dist / max(1.0, gate))
            )
            if score > best_score:
                best_score = score
                best_det = d

        if best_det is not None:
            if best_det.motion_energy < mot_low and self._stat_streak > 0 and math.hypot(best_det.x - self._stat_x, best_det.y - self._stat_y) <= 8.0:
                self._stat_streak += 1
            elif best_det.motion_energy < mot_low:
                self._stat_x, self._stat_y = best_det.x, best_det.y
                self._stat_streak = 1
            else:
                self._stat_streak = 0

            if self._stat_streak >= self._stat_limit:
                self._blocked_spots.append((best_det.x, best_det.y))
                if len(self._blocked_spots) > 20:
                    self._blocked_spots.pop(0)
                self.active = False
                self.lost = 0
                self._stat_streak = 0
                return False

            dt = float(self.lost + 1)
            nvx = (best_det.x - self.x + self.vx * self.lost) / dt
            nvy = (best_det.y - self.y + self.vy * self.lost) / dt
            self.vx = float(np.clip(0.5 * self.vx + 0.5 * nvx, -self.max_speed, self.max_speed))
            self.vy = float(np.clip(0.5 * self.vy + 0.5 * nvy, -self.max_speed, self.max_speed))
            self.x, self.y = best_det.x, best_det.y
            self.lost = 0
            return True

        self.lost += 1
        self.vx *= 0.90
        self.vy *= 0.90
        if self.lost > self.max_lost or not (0 <= self.x < self.width and 0 <= self.y < self.height):
            self.active = False
            self.lost = 0
            self._stat_streak = 0
        return False


@dataclass
class _TrackletPoint:
    frame: int
    det: Detection


@dataclass
class _Tracklet:
    tid: int
    points: List[_TrackletPoint] = field(default_factory=list)
    score: float = 0.0
    is_moving: bool = False
    is_airborne_motion: bool = False
    net_disp: float = 0.0
    path_disp: float = 0.0
    yolo_count: int = 0
    max_yolo_conf: float = 0.0

    @property
    def start_frame(self) -> int:
        return self.points[0].frame

    @property
    def end_frame(self) -> int:
        return self.points[-1].frame


def _suppress_static_fps(
    frame_detections: Sequence[List[Detection]],
    cam_transforms: Sequence[Optional[np.ndarray]],
    fps: float,
) -> List[List[bool]]:
    """Flag detections forming long stationary world-coordinate clusters with low motion."""
    n = len(frame_detections)
    flagged: List[List[bool]] = [[False] * len(frame_detections[t]) for t in range(n)]
    min_cluster_len = max(10, int(round(0.45 * fps)))
    fps_scale = min(1.0, 30.0 / max(1.0, fps))
    mot_thresh = 14.0 * fps_scale
    mot_moving = 16.0 * fps_scale
    look_max = max(6, int(round(0.40 * fps)))

    # Fixed world-coordinate anchor per chain so slow-moving dribbles never get chained as static
    active_chains: List[dict] = []
    finished_chains: List[List[Tuple[int, int, float]]] = []

    for t in range(n):
        m = cam_transforms[t] if t < len(cam_transforms) else None
        for ch in active_chains:
            ch["ax"], ch["ay"] = transform_point(m, ch["ax"], ch["ay"])

        used_chains = set()
        for idx, det in enumerate(frame_detections[t]):
            if det.source == "motion":
                continue
            best_c = -1
            best_d = 8.0
            for ci, ch in enumerate(active_chains):
                if ci in used_chains:
                    continue
                d = math.hypot(det.x - ch["ax"], det.y - ch["ay"])
                if d <= best_d:
                    best_d = d
                    best_c = ci
            if best_c >= 0:
                ch = active_chains[best_c]
                ch["misses"] = 0
                ch["members"].append((t, idx, det.motion_energy))
                used_chains.add(best_c)
            else:
                active_chains.append(
                    {
                        "ax": det.x,
                        "ay": det.y,
                        "misses": 0,
                        "members": [(t, idx, det.motion_energy)],
                    }
                )
                used_chains.add(len(active_chains) - 1)

        kept_chains = []
        for ci, ch in enumerate(active_chains):
            if ci not in used_chains:
                ch["misses"] += 1
            if ch["misses"] <= 3:
                kept_chains.append(ch)
            else:
                finished_chains.append(ch["members"])
        active_chains = kept_chains

    for ch in active_chains:
        finished_chains.append(ch["members"])

    for members in finished_chains:
        if len(members) < min_cluster_len:
            continue
        med_motion = float(np.median([m[2] for m in members]))
        if med_motion >= mot_thresh:
            continue

        t0, i0, _ = members[0]
        t1, i1, _ = members[-1]
        d0 = frame_detections[t0][i0]
        d1 = frame_detections[t1][i1]

        # Confirm total displacement over the cluster is truly stationary in world space
        w_pts = []
        for mt, mi, _ in members:
            mdet = frame_detections[mt][mi]
            mc = compose_transforms(cam_transforms, mt, t1)
            w_pts.append(transform_point(mc, mdet.x, mdet.y))
        cx_mean = float(np.mean([p[0] for p in w_pts]))
        cy_mean = float(np.mean([p[1] for p in w_pts]))
        max_rad = max(math.hypot(p[0] - cx_mean, p[1] - cy_mean) for p in w_pts)
        if max_rad > 10.5:
            continue

        competing_frames = 0
        for mt, mi, _ in members:
            mdet = frame_detections[mt][mi]
            if any(
                d.source != "motion"
                and d.conf >= 0.35
                and d.in_person == "none"
                and d.motion_energy >= mot_moving
                and math.hypot(d.x - mdet.x, d.y - mdet.y) > 120.0
                for d in frame_detections[mt]
            ):
                competing_frames += 1
        has_competing_ball = competing_frames >= 3
        connected_moving = False
        if not has_competing_ball:
            for look in range(1, look_max + 1):
                if t0 - look >= 0:
                    m_inv = compose_transforms(cam_transforms, t0, t0 - look)
                    px, py = transform_point(m_inv, d0.x, d0.y)
                    if any(
                        d.source != "motion" and d.motion_energy >= mot_moving and math.hypot(d.x - px, d.y - py) <= 65.0
                        for d in frame_detections[t0 - look]
                    ):
                        connected_moving = True
                        break
                if t1 + look < n:
                    m_fwd = compose_transforms(cam_transforms, t1, t1 + look)
                    px, py = transform_point(m_fwd, d1.x, d1.y)
                    if any(
                        d.source != "motion" and d.motion_energy >= mot_moving and math.hypot(d.x - px, d.y - py) <= 65.0
                        for d in frame_detections[t1 + look]
                    ):
                        connected_moving = True
                        break

        if not connected_moving:
            for t, idx, _ in members:
                flagged[t][idx] = True

    return flagged


def _estimate_velocity(
    points: Sequence[_TrackletPoint],
    cam_transforms: Sequence[Optional[np.ndarray]],
    from_end: bool,
    window: int = 5,
) -> Tuple[float, float]:
    """Estimate (vx, vy) in the coordinate frame of the tracklet's endpoint (or start)."""
    if len(points) < 2:
        return 0.0, 0.0
    sub = list(points[-window:]) if from_end else list(points[:window])
    ref_frame = sub[-1].frame if from_end else sub[0].frame

    coords = []
    for pt in sub:
        m = compose_transforms(cam_transforms, pt.frame, ref_frame)
        wx, wy = transform_point(m, pt.det.x, pt.det.y)
        coords.append((float(pt.frame - ref_frame), wx, wy))

    ts = np.array([c[0] for c in coords], dtype=np.float64)
    xs = np.array([c[1] for c in coords], dtype=np.float64)
    ys = np.array([c[2] for c in coords], dtype=np.float64)
    if np.ptp(ts) < 1e-6:
        return 0.0, 0.0

    # Linear weighted fit giving higher weight near ref_frame
    weights = np.exp(-0.25 * np.abs(ts))
    t_mean = np.average(ts, weights=weights)
    denom = float(np.sum(weights * (ts - t_mean) ** 2))
    if denom < 1e-6:
        return 0.0, 0.0
    vx = float(np.sum(weights * (ts - t_mean) * (xs - np.average(xs, weights=weights))) / denom)
    vy = float(np.sum(weights * (ts - t_mean) * (ys - np.average(ys, weights=weights))) / denom)
    return vx, vy


def _build_tracklets(
    frame_detections: Sequence[List[Detection]],
    static_flags: Sequence[List[bool]],
    cam_transforms: Sequence[Optional[np.ndarray]],
    width: int,
    height: int,
    fps: float,
) -> List[_Tracklet]:
    """Form clean, kick-tolerant tracklets from filtered YOLO + confirming motion hits."""
    n = len(frame_detections)
    diag = math.hypot(width, height)
    max_speed = 1.05 * diag / fps
    max_gap = max(3, int(round(0.16 * fps)))
    mot_static = 10.0 * min(1.0, 30.0 / max(1.0, fps))
    max_motion_tail = max(12, int(round(1.2 * fps)))

    @dataclass
    class _OpenTrack:
        tid: int
        points: List[_TrackletPoint]
        wx: float
        wy: float
        vx: float
        vy: float
        last_box_diag: float

    open_tracks: List[_OpenTrack] = []
    finished: List[_Tracklet] = []
    next_id = 0

    for t in range(n):
        m = cam_transforms[t] if t < len(cam_transforms) else None
        for tr in open_tracks:
            tr.wx, tr.wy = transform_point(m, tr.wx, tr.wy)
            tr.vx, tr.vy = transform_velocity(m, tr.vx, tr.vy)

        yolo_cands: List[Detection] = []
        motion_cands: List[Detection] = []
        for idx, det in enumerate(frame_detections[t]):
            if det.source == "motion":
                motion_cands.append(det)
            elif not static_flags[t][idx]:
                yolo_cands.append(det)

        # Rank open tracks by length & recent confidence for greedy matching
        open_tracks.sort(key=lambda tr: (len(tr.points), tr.points[-1].det.conf), reverse=True)
        used_yolo = set()
        updated_tracks = set()

        for tr in open_tracks:
            dt = t - tr.points[-1].frame
            if dt <= 0 or dt > max_gap:
                continue
            dt_30 = dt * (30.0 / fps)
            pred_x = tr.wx + tr.vx * dt
            pred_y = tr.wy + tr.vy * dt
            speed = math.hypot(tr.vx, tr.vy)
            # Gate relative to last known position (kick-tolerant) AND prediction
            pos_gate = min(max_speed * dt + 22.0, max(44.0, speed * dt + 18.0 * dt_30 + 22.0))
            pred_gate = max(36.0, 18.0 * dt_30 + 0.35 * speed * dt)

            best_yi = -1
            best_score = -1e9
            trailing_weak_yolo = 0
            for p in reversed(tr.points):
                if p.det.source == "motion":
                    continue
                if p.det.conf < 0.14:
                    trailing_weak_yolo += 1
                else:
                    break
            for yi, det in enumerate(yolo_cands):
                if yi in used_yolo:
                    continue
                is_fast_open = (det.in_person == "none" and det.motion_energy >= 35.0)
                if dt >= 3 and det.conf < 0.15 and not is_fast_open:
                    continue
                if det.in_person == "upper" and det.conf < (0.45 if dt >= 4 else 0.20):
                    continue
                if trailing_weak_yolo >= 2 and det.conf < 0.14 and not is_fast_open:
                    continue
                d_pos = math.hypot(det.x - tr.wx, det.y - tr.wy)
                d_pred = math.hypot(det.x - pred_x, det.y - pred_y)
                if d_pos > pos_gate:
                    continue
                if det.motion_energy < mot_static and det.conf < 0.50 and (d_pos > 24.0 or d_pred > 30.0):
                    continue
                if det.in_person != "none" and det.conf < 0.22 and d_pred > max(24.0, 0.45 * speed * dt + 16.0):
                    continue
                if dt >= 3 and det.conf < 0.25 and d_pred > max(32.0, 0.45 * speed * dt + 18.0):
                    continue
                # Allow kicks (larger d_pred) if close to last position, otherwise stay near pred
                if d_pred > pred_gate and d_pos > max(40.0, 20.0 * dt_30):
                    continue

                score = 1.6 * det.conf - 1.1 * (d_pred / max(1.0, pred_gate))
                if det.motion_energy >= 16.0:
                    score += 0.45
                if det.in_person == "upper":
                    score -= 0.90
                bdiag = math.hypot(det.bw, det.bh)
                if tr.last_box_diag > 0 and bdiag > 0:
                    ratio = max(bdiag, tr.last_box_diag) / max(1.0, min(bdiag, tr.last_box_diag))
                    if ratio > 2.2:
                        score -= min(1.5, math.log(ratio / 2.2) * 1.2)
                if score > best_score:
                    best_score = score
                    best_yi = yi

            if best_yi >= 0:
                det = yolo_cands[best_yi]
                used_yolo.add(best_yi)
                updated_tracks.add(tr.tid)
                nvx = (det.x - tr.wx) / float(dt)
                nvy = (det.y - tr.wy) / float(dt)
                if len(tr.points) == 1:
                    tr.vx, tr.vy = nvx, nvy
                else:
                    tr.vx = 0.45 * tr.vx + 0.55 * nvx
                    tr.vy = 0.45 * tr.vy + 0.55 * nvy
                tr.vx = float(np.clip(tr.vx, -max_speed, max_speed))
                tr.vy = float(np.clip(tr.vy, -max_speed, max_speed))
                tr.wx, tr.wy = det.x, det.y
                tr.last_box_diag = math.hypot(det.bw, det.bh)
                tr.points.append(_TrackletPoint(frame=t, det=det))
            elif (
                dt <= 2
                and (
                    sum(1 for p in tr.points if p.det.source != "motion") >= 2
                    or any(
                        p.det.source != "motion"
                        and p.det.in_person == "none"
                        and p.det.motion_energy >= 40.0
                        for p in tr.points
                    )
                )
                and sum(1 for p in tr.points[-max_motion_tail:] if p.det.source == "motion") < max_motion_tail
            ):
                # Multi-step motion-blob extension for airborne/cluttered segments
                grav = 0.65 * (30.0 / fps) ** 2
                g_pred_y = pred_y + (0.5 * grav * dt * dt if tr.wy < height * 0.65 and abs(tr.vy) > 1.5 else 0.0)
                best_m: Optional[Detection] = None
                best_md = 20.0
                for md in motion_cands:
                    if md.in_person != "none" or md.motion_energy < 35.0:
                        continue
                    d_pred = math.hypot(md.x - pred_x, md.y - g_pred_y)
                    if d_pred <= best_md:
                        best_md = d_pred
                        best_m = md
                if best_m is not None:
                    updated_tracks.add(tr.tid)
                    nvx = (best_m.x - tr.wx) / float(dt)
                    nvy = (best_m.y - tr.wy) / float(dt)
                    tr.vx = float(np.clip(0.65 * tr.vx + 0.35 * nvx, -max_speed, max_speed))
                    tr.vy = float(np.clip(0.65 * tr.vy + 0.35 * nvy, -max_speed, max_speed))
                    tr.wx, tr.wy = best_m.x, best_m.y
                    tr.points.append(_TrackletPoint(frame=t, det=best_m))

        # Start new tracklets on unused YOLO detections
        for yi, det in enumerate(yolo_cands):
            if yi in used_yolo:
                continue
            if det.in_person == "upper" and det.conf < 0.35:
                continue
            open_tracks.append(
                _OpenTrack(
                    tid=next_id,
                    points=[_TrackletPoint(frame=t, det=det)],
                    wx=det.x,
                    wy=det.y,
                    vx=0.0,
                    vy=0.0,
                    last_box_diag=math.hypot(det.bw, det.bh),
                )
            )
            next_id += 1

        still_open = []
        for tr in open_tracks:
            if t - tr.points[-1].frame >= max_gap:
                finished.append(_Tracklet(tid=tr.tid, points=tr.points))
            else:
                still_open.append(tr)
        open_tracks = still_open

    for tr in open_tracks:
        finished.append(_Tracklet(tid=tr.tid, points=tr.points))

    # Score tracklets & compute motion statistics
    scored: List[_Tracklet] = []
    for tr in finished:
        strong_yolo_count = sum(
            1 for p in tr.points if p.det.source != "motion" and p.det.conf >= 0.30
        )
        if strong_yolo_count >= 3:
            while (
                len(tr.points) > 1
                and tr.points[-1].det.source != "motion"
                and tr.points[-1].det.conf < 0.14
                and not (tr.points[-1].det.in_person == "none" and tr.points[-1].det.motion_energy >= 35.0)
            ):
                tr.points.pop()

        yolo_pts = [p for p in tr.points if p.det.source != "motion"]
        if not yolo_pts:
            continue
        if len(yolo_pts) == 1 and yolo_pts[0].det.conf < 0.45:
            continue
        tr.yolo_count = len(yolo_pts)
        tr.max_yolo_conf = max(p.det.conf for p in yolo_pts)

        # Compute path & net displacement in end-frame stabilized coordinates
        end_f = tr.end_frame
        wpts = []
        for pt in tr.points:
            m = compose_transforms(cam_transforms, pt.frame, end_f)
            wpts.append(transform_point(m, pt.det.x, pt.det.y))
        net_disp = math.hypot(wpts[-1][0] - wpts[0][0], wpts[-1][1] - wpts[0][1])
        path_disp = sum(
            math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(wpts, wpts[1:])
        )
        tr.net_disp = net_disp
        tr.path_disp = path_disp
        tr.is_moving = (len(tr.points) >= 3 and (net_disp >= 25.0 or path_disp >= 28.0))

        ev_score = 0.0
        mot_good_t = 16.0 * min(1.0, 30.0 / fps)
        for pt in tr.points:
            d = pt.det
            if d.source == "motion":
                ev_score += 0.25
            else:
                ev_score += -0.15 + 2.4 * d.conf
                if d.motion_energy >= mot_good_t:
                    ev_score += 0.55
                else:
                    ev_score -= 0.25
                if d.in_person == "upper":
                    ev_score -= 0.9
                elif d.in_person == "feet" and d.conf < 0.45:
                    ev_score -= 0.25

        if tr.is_moving:
            ev_score += 2.0
        if len(yolo_pts) <= 2 and tr.max_yolo_conf < 0.30 and all(p.det.in_person != "none" for p in yolo_pts):
            ev_score -= 1.5
        med_motion = float(np.median([p.det.motion_energy for p in yolo_pts]))
        if len(yolo_pts) >= 6 and net_disp < 10.0 and path_disp < 14.0 and med_motion < 12.0 * min(1.0, 30.0 / fps):
            ev_score -= 5.0

        tr.score = ev_score
        if tr.score > 0.25:
            scored.append(tr)

    scored.sort(key=lambda tr: (tr.start_frame, tr.end_frame))
    return scored


def _extract_airborne_motion_tracklets(
    frame_detections: Sequence[List[Detection]],
    existing_tracklets: Sequence[_Tracklet],
    cam_transforms: Sequence[Optional[np.ndarray]],
    width: int,
    height: int,
    fps: float,
    next_tid: int,
) -> List[_Tracklet]:
    """Recover smooth parabolic pure-motion airborne ball arcs missed by YOLO."""
    n = len(frame_detections)
    fps = max(1.0, float(fps))
    diag = math.hypot(width, height)
    max_speed = 1.05 * diag / fps
    max_gap = max(5, int(round(0.20 * fps)))
    min_pts = max(7, int(round(0.23 * fps)))
    min_span = max(7, int(round(0.23 * fps)))
    grav_pred = 0.65 * (30.0 / fps) ** 2
    g_min = 0.05 * (30.0 / fps) ** 2
    g_max = 2.40 * (30.0 / fps) ** 2

    # Index strong YOLO tracklet positions per frame to avoid duplicating real YOLO tracks
    strong_yolo_pos: Dict[int, List[Tuple[float, float]]] = {}
    for tr in existing_tracklets:
        if tr.yolo_count >= 4:
            for pt in tr.points:
                strong_yolo_pos.setdefault(pt.frame, []).append((pt.det.x, pt.det.y))

    @dataclass
    class _MotTrack:
        points: List[_TrackletPoint]
        wx: float
        wy: float
        vx: float
        vy: float

    open_tracks: List[_MotTrack] = []
    finished: List[List[_TrackletPoint]] = []

    for t in range(n):
        m = cam_transforms[t] if t < len(cam_transforms) else None
        for tr in open_tracks:
            tr.wx, tr.wy = transform_point(m, tr.wx, tr.wy)
            tr.vx, tr.vy = transform_velocity(m, tr.vx, tr.vy)

        cands = [
            d for d in frame_detections[t]
            if d.source == "motion"
            and d.in_person == "none"
            and d.motion_energy >= 42.0
            and d.y < height * 0.68
        ]
        open_tracks.sort(key=lambda tr: len(tr.points), reverse=True)
        used = set()

        for tr in open_tracks:
            dt = t - tr.points[-1].frame
            if dt <= 0 or dt > max_gap:
                continue
            dt_30 = dt * (30.0 / fps)
            speed = math.hypot(tr.vx, tr.vy)
            pred_x = tr.wx + tr.vx * dt
            pred_y = tr.wy + tr.vy * dt + (0.5 * grav_pred * dt * dt if len(tr.points) >= 2 else 0.0)
            gate = (
                min(26.0, max(14.0, 6.0 * dt_30 + 0.20 * speed * dt))
                if len(tr.points) >= 2
                else max(20.0, 16.0 * dt_30)
            )

            best_i = -1
            best_d = gate
            for i, d in enumerate(cands):
                if i in used:
                    continue
                if len(tr.points) >= 2:
                    nvy_cand = (d.y - tr.wy) / float(dt)
                    if tr.vy > 0.5 * (30.0 / fps) and nvy_cand < -0.5 * (30.0 / fps):
                        continue
                dd = math.hypot(d.x - pred_x, d.y - pred_y)
                if dd <= best_d:
                    best_d = dd
                    best_i = i
            if best_i >= 0:
                d = cands[best_i]
                used.add(best_i)
                nvx = (d.x - tr.wx) / float(dt)
                nvy = (d.y - tr.wy) / float(dt)
                if len(tr.points) == 1:
                    tr.vx, tr.vy = nvx, nvy
                else:
                    tr.vx = 0.50 * tr.vx + 0.50 * nvx
                    tr.vy = 0.50 * tr.vy + 0.50 * nvy
                tr.vx = float(np.clip(tr.vx, -max_speed, max_speed))
                tr.vy = float(np.clip(tr.vy, -max_speed, max_speed))
                tr.wx, tr.wy = d.x, d.y
                tr.points.append(_TrackletPoint(frame=t, det=d))

        for i, d in enumerate(cands):
            if i not in used:
                open_tracks.append(
                    _MotTrack(
                        points=[_TrackletPoint(frame=t, det=d)],
                        wx=d.x,
                        wy=d.y,
                        vx=0.0,
                        vy=0.0,
                    )
                )

        still_open = []
        for tr in open_tracks:
            if t - tr.points[-1].frame >= max_gap:
                finished.append(tr.points)
            else:
                still_open.append(tr)
        open_tracks = still_open

    for tr in open_tracks:
        finished.append(tr.points)

    recovered: List[_Tracklet] = []
    tid = next_tid
    for pts in finished:
        if len(pts) < min_pts:
            continue
        span = pts[-1].frame - pts[0].frame
        if span < min_span:
            continue

        # Reject if overlapping a strong YOLO tracklet on > 50% of frames
        overlap = 0
        for pt in pts:
            refs = strong_yolo_pos.get(pt.frame)
            if refs and any(math.hypot(pt.det.x - rx, pt.det.y - ry) <= 40.0 for rx, ry in refs):
                overlap += 1
        if overlap > 0.5 * len(pts):
            continue

        end_f = pts[-1].frame
        ts = np.array([float(pt.frame - end_f) for pt in pts], dtype=np.float64)
        wpts = []
        for pt in pts:
            mc = compose_transforms(cam_transforms, pt.frame, end_f)
            wpts.append(transform_point(mc, pt.det.x, pt.det.y))
        xs = np.array([p[0] for p in wpts], dtype=np.float64)
        ys = np.array([p[1] for p in wpts], dtype=np.float64)

        net_disp = math.hypot(xs[-1] - xs[0], ys[-1] - ys[0])
        path_disp = float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))
        vert_span = float(np.ptp(ys))
        if path_disp < 45.0 or (net_disp < 35.0 and vert_span < 35.0):
            continue

        # Fit x(t) linear and y(t) quadratic (ballistic arc)
        cx = np.polyfit(ts, xs, 1)
        rx = xs - np.polyval(cx, ts)
        cy = np.polyfit(ts, ys, 2)
        g_fit = 2.0 * float(cy[0])
        if not (g_min <= g_fit <= g_max):
            continue
        ry = ys - np.polyval(cy, ts)
        rms = float(np.sqrt(np.mean(rx ** 2 + ry ** 2)))
        if rms > 5.0:
            continue

        tr = _Tracklet(
            tid=tid,
            points=pts,
            score=min(10.0, 0.55 * len(pts) + (3.0 if rms <= 2.0 else 1.0)),
            is_moving=True,
            is_airborne_motion=True,
            net_disp=net_disp,
            path_disp=path_disp,
            yolo_count=0,
            max_yolo_conf=0.0,
        )
        recovered.append(tr)
        tid += 1

    return recovered


def _sample_bridge_curve(
    x0: float,
    y0: float,
    vx0: float,
    vy0: float,
    x1: float,
    y1: float,
    vx1: float,
    vy1: float,
    dt: int,
    height: int,
    fps: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Fit a physically plausible parabolic or Hermite bridge in stabilized coordinates.

    Returns (xs[0..dt], ys[0..dt], velocity_mismatch_cost).
    """
    ts = np.arange(dt + 1, dtype=np.float64)
    tau = ts / float(dt)

    # Linear velocity estimate across the gap
    v_bar_x = (x1 - x0) / float(dt)
    v_bar_y = (y1 - y0) / float(dt)
    err_lin = (
        math.hypot(vx0 - v_bar_x, vy0 - v_bar_y)
        + math.hypot(vx1 - v_bar_x, vy1 - v_bar_y)
    ) * 0.5

    # Check if parabolic (gravity) arc fits well
    g_min = 0.12 * (30.0 / fps) ** 2
    g_max = 2.20 * (30.0 / fps) ** 2
    g_est = (vy1 - vy0) / float(dt)
    is_elevated = min(y0, y1) < height * 0.75 or (vy0 < -1.5 and vy1 > 1.5)

    use_parabola = False
    if is_elevated and dt >= 3 and g_min <= g_est <= g_max:
        vy_start_p = v_bar_y - 0.5 * g_est * dt
        vy_end_p = v_bar_y + 0.5 * g_est * dt
        err_para = (
            math.hypot(vx0 - v_bar_x, vy0 - vy_start_p)
            + math.hypot(vx1 - v_bar_x, vy1 - vy_end_p)
        ) * 0.5
        if err_para < err_lin * 0.90:
            use_parabola = True
            xs = x0 + v_bar_x * ts
            ys = y0 + vy_start_p * ts + 0.5 * g_est * (ts ** 2)
            return xs, ys, err_para

    # Hermite cubic clamped to avoid overshoot when endpoints have reliable velocity
    m0x = float(np.clip(vx0, -abs(v_bar_x) * 2.0 - 8.0, abs(v_bar_x) * 2.0 + 8.0))
    m0y = float(np.clip(vy0, -abs(v_bar_y) * 2.0 - 8.0, abs(v_bar_y) * 2.0 + 8.0))
    m1x = float(np.clip(vx1, -abs(v_bar_x) * 2.0 - 8.0, abs(v_bar_x) * 2.0 + 8.0))
    m1y = float(np.clip(vy1, -abs(v_bar_y) * 2.0 - 8.0, abs(v_bar_y) * 2.0 + 8.0))

    h00 = 2 * tau ** 3 - 3 * tau ** 2 + 1
    h10 = tau ** 3 - 2 * tau ** 2 + tau
    h01 = -2 * tau ** 3 + 3 * tau ** 2
    h11 = tau ** 3 - tau ** 2

    xs = h00 * x0 + h10 * (dt * m0x) + h01 * x1 + h11 * (dt * m1x)
    ys = h00 * y0 + h10 * (dt * m0y) + h01 * y1 + h11 * (dt * m1y)
    return xs, ys, err_lin


def _near_person_or_ground(
    x: float,
    y: float,
    persons: Sequence[PersonBox],
    height: int,
) -> bool:
    if y >= height * 0.52:
        return True
    for px1, py1, px2, py2 in persons:
        if (px1 - 28.0) <= x <= (px2 + 28.0) and (py1 - 20.0) <= y <= (py2 + 20.0):
            return True
    return False


def solve_trajectory(
    frame_detections: Sequence[List[Detection]],
    frame_persons: Sequence[List[PersonBox]],
    cam_transforms: Sequence[Optional[np.ndarray]],
    width: int,
    height: int,
    fps: float,
) -> Tuple[List[Optional[Tuple[float, float]]], List[str], List[float], List[Tuple[int, float, float]]]:
    """Solve the global optimal ball trajectory via static-FP filtering, DAG DP, and bridging.

    Returns (positions, statuses, confidences, unresolved_gap_frames) where
    unresolved_gap_frames is a list of (frame_idx, estimated_x, estimated_y) or
    tuples (frame_idx, x, y) for targeted Pass 1.5 zoomed recovery.
    """
    n = len(frame_detections)
    if n == 0:
        return [], [], [], []

    fps = max(1.0, float(fps))
    diag = math.hypot(width, height)
    max_speed = 1.05 * diag / fps

    static_flags = _suppress_static_fps(frame_detections, cam_transforms, fps)
    tracklets = _build_tracklets(frame_detections, static_flags, cam_transforms, width, height, fps)
    next_tid = (max(tr.tid for tr in tracklets) + 1) if tracklets else 0
    air_tracklets = _extract_airborne_motion_tracklets(
        frame_detections, tracklets, cam_transforms, width, height, fps, next_tid
    )
    if air_tracklets:
        tracklets.extend(air_tracklets)
        tracklets.sort(key=lambda tr: (tr.start_frame, tr.end_frame))

    positions: List[Optional[Tuple[float, float]]] = [None] * n
    statuses: List[str] = ["none"] * n
    confidences: List[float] = [0.0] * n

    if not tracklets:
        return positions, statuses, confidences, []

    # Precompute endpoint coordinates, velocities, and tracklet quality metadata
    end_vels = [_estimate_velocity(tr.points, cam_transforms, from_end=True) for tr in tracklets]
    start_vels = [_estimate_velocity(tr.points, cam_transforms, from_end=False) for tr in tracklets]
    trk_med_conf = [
        float(np.median([p.det.conf for p in tr.points if p.det.source != "motion"]))
        if tr.yolo_count > 0
        else 0.0
        for tr in tracklets
    ]
    trk_person_frac = [
        sum(1 for p in tr.points if p.det.in_person != "none") / float(max(1, len(tr.points)))
        for tr in tracklets
    ]

    max_link_frames = max(10, int(round(2.5 * fps)))
    short_gap_thresh = max(6, int(round(0.25 * fps)))
    bridge_min_strong = max(12, int(round(0.50 * fps)))
    long_gap_thresh = max(24, int(round(1.0 * fps)))
    m_count = len(tracklets)

    # DAG DP: dp[j] = best cumulative score ending at tracklet j
    dp = [tr.score for tr in tracklets]
    prev_idx = [-1] * m_count
    edge_bridge_cache: Dict[Tuple[int, int], Tuple[int, float]] = {}

    for i in range(m_count):
        ti = tracklets[i]
        t_a = ti.end_frame
        pa = ti.points[-1].det
        vxa, vya = end_vels[i]
        near_kick = _near_person_or_ground(pa.x, pa.y, frame_persons[t_a], height)

        for j in range(i + 1, m_count):
            tj = tracklets[j]
            t_b = tj.start_frame
            dt = t_b - t_a
            if dt <= 0:
                continue
            if dt > max_link_frames:
                break
            if dt > short_gap_thresh and (
                ti.score < 2.0
                or tj.score < 2.0
                or (not ti.is_airborne_motion and ti.max_yolo_conf < 0.28 and not (ti.is_moving and len(ti.points) >= 8))
                or (not tj.is_airborne_motion and tj.max_yolo_conf < 0.28 and not (tj.is_moving and len(tj.points) >= 8))
            ):
                continue
            if dt > bridge_min_strong and (ti.score < 3.5 or tj.score < 3.5):
                continue
            if dt > long_gap_thresh and (
                (not ti.is_airborne_motion and ti.yolo_count < 3 and not (ti.is_moving and len(ti.points) >= 8))
                or (not tj.is_airborne_motion and tj.yolo_count < 3 and not (tj.is_moving and len(tj.points) >= 8))
                or ti.score < 3.5
                or tj.score < 3.5
            ):
                continue

            m_ab = compose_transforms(cam_transforms, t_a, t_b)
            x0, y0 = transform_point(m_ab, pa.x, pa.y)
            vx0, vy0 = transform_velocity(m_ab, vxa, vya)
            pb = tj.points[0].det
            x1, y1 = pb.x, pb.y
            vx1, vy1 = start_vels[j]

            dist = math.hypot(x1 - x0, y1 - y0)
            if (
                dt > short_gap_thresh
                and dist > 45.0
                and not tj.is_airborne_motion
                and trk_med_conf[j] < 0.25
                and trk_person_frac[j] >= 0.65
            ):
                continue
            if dist > max_speed * dt + 30.0:
                continue
            if dt <= 4 and dist > max_speed * dt * 0.85 + 25.0 and not near_kick:
                continue
            speed0 = math.hypot(vx0, vy0)
            if (
                dt >= 4
                and pb.source != "motion"
                and pb.conf < 0.25
                and not (pb.in_person == "none" and pb.motion_energy >= 35.0 and trk_person_frac[j] < 0.35)
                and dist > max(45.0, 1.8 * speed0 * dt + 24.0)
            ):
                continue

            xs, ys, vel_err = _sample_bridge_curve(
                x0, y0, vx0, vy0, x1, y1, vx1, vy1, dt, height, fps
            )

            # Count supporting motion blobs or unused YOLO hits inside the gap
            support = 0
            for k in range(1, dt):
                tk = t_a + k
                m_bk = compose_transforms(cam_transforms, t_b, tk)
                px, py = transform_point(m_bk, float(xs[k]), float(ys[k]))
                cands_k = frame_detections[tk]
                if any(
                    (d.source == "motion" or not static_flags[tk][idx])
                    and math.hypot(d.x - px, d.y - py) <= 28.0
                    for idx, d in enumerate(cands_k)
                ):
                    support += 1

            if (
                dt > short_gap_thresh
                and dist > 100.0
                and support <= 1
                and trk_person_frac[j] >= 0.65
                and (tj.yolo_count <= 4 or tj.score < 5.5)
            ):
                continue

            dt_s = dt / fps
            gap_pen = 1.4 + 3.2 * dt_s
            vel_err_30 = vel_err * (fps / 30.0)
            vel_scale = 0.12 if near_kick else 0.22
            vel_pen = min(14.0, vel_scale * vel_err_30)
            support_s = support * (30.0 / fps)
            support_bonus = min(gap_pen * 0.65, 0.45 * support_s)
            edge_score = -gap_pen - vel_pen + support_bonus

            cand_total = dp[i] + edge_score + tj.score
            if cand_total > dp[j]:
                dp[j] = cand_total
                prev_idx[j] = i
                edge_bridge_cache[(i, j)] = (support, vel_err)

    best_end = int(np.argmax(dp))
    chain_indices: List[int] = []
    cur = best_end
    while cur >= 0:
        chain_indices.append(cur)
        cur = prev_idx[cur]
    chain_indices.reverse()

    # Fill tracklet frames
    for idx_in_chain in chain_indices:
        tr = tracklets[idx_in_chain]
        # Interpolate any small internal micro-gaps (<= max_gap) within the tracklet
        for p_idx, pt in enumerate(tr.points):
            t = pt.frame
            positions[t] = (pt.det.x, pt.det.y)
            if pt.det.source == "motion":
                statuses[t] = "motion"
                confidences[t] = pt.det.conf
            else:
                statuses[t] = "detected"
                confidences[t] = pt.det.conf

            if p_idx > 0:
                prev_pt = tr.points[p_idx - 1]
                dt = t - prev_pt.frame
                if dt > 1:
                    m_ab = compose_transforms(cam_transforms, prev_pt.frame, t)
                    sx, sy = transform_point(m_ab, prev_pt.det.x, prev_pt.det.y)
                    for k in range(1, dt):
                        tk = prev_pt.frame + k
                        frac = k / float(dt)
                        bx = sx + frac * (pt.det.x - sx)
                        by = sy + frac * (pt.det.y - sy)
                        m_bk = compose_transforms(cam_transforms, t, tk)
                        fx, fy = transform_point(m_bk, bx, by)
                        positions[tk] = (fx, fy)
                        statuses[tk] = "interpolated"
                        confidences[tk] = 0.0

    # Bridge gaps between consecutive selected tracklets
    max_bridge_base = max(6, int(round(0.75 * fps)))
    max_bridge_supported = max(10, int(round(2.0 * fps)))
    recovery_targets: List[Tuple[int, float, float]] = []

    for c_idx in range(len(chain_indices) - 1):
        i = chain_indices[c_idx]
        j = chain_indices[c_idx + 1]
        ti = tracklets[i]
        tj = tracklets[j]
        t_a = ti.end_frame
        t_b = tj.start_frame
        dt = t_b - t_a
        if dt <= 1:
            continue
        if dt > bridge_min_strong and min(ti.score, tj.score) < 3.5:
            continue

        support, _ = edge_bridge_cache.get((i, j), (0, 0.0))
        strong_ends = min(ti.score, tj.score) >= 3.5 and (
            (ti.yolo_count >= 3 or ti.is_airborne_motion or (ti.is_moving and len(ti.points) >= 8))
            and (tj.yolo_count >= 3 or tj.is_airborne_motion or (tj.is_moving and len(tj.points) >= 8))
        )
        allowed_gap = max_bridge_supported if (support >= 4 and strong_ends) else max_bridge_base

        # Check for genuine off-screen excursion (exited & re-entered near same frame border)
        pa_det = ti.points[-1].det
        pb_det = tj.points[0].det
        vxa, vya = end_vels[i]
        vxb, vyb = start_vels[j]
        exited_right = pa_det.x > width * 0.94 and pb_det.x > width * 0.94 and vxa > 3.0 and vxb < -3.0
        exited_left = pa_det.x < width * 0.06 and pb_det.x < width * 0.06 and vxa < -3.0 and vxb > 3.0
        exited_top = pa_det.y < height * 0.06 and pb_det.y < height * 0.06 and vya < -3.0 and vyb > 3.0
        if (exited_right or exited_left or exited_top) and dt >= 5 and support < 2:
            continue

        m_ab = compose_transforms(cam_transforms, t_a, t_b)
        x0, y0 = transform_point(m_ab, ti.points[-1].det.x, ti.points[-1].det.y)
        vx0, vy0 = transform_velocity(m_ab, *end_vels[i])
        x1, y1 = tj.points[0].det.x, tj.points[0].det.y
        vx1, vy1 = start_vels[j]

        xs, ys, _ = _sample_bridge_curve(x0, y0, vx0, vy0, x1, y1, vx1, vy1, dt, height, fps)

        if dt > allowed_gap:
            # Record middle/edge targets for Pass 1.5 zoomed scan if moderately sized
            if dt <= int(round(2.5 * fps)):
                for k in range(1, dt, max(1, dt // 8)):
                    tk = t_a + k
                    m_bk = compose_transforms(cam_transforms, t_b, tk)
                    px, py = transform_point(m_bk, float(xs[k]), float(ys[k]))
                    recovery_targets.append((tk, px, py))
            continue

        # Snap to supporting YOLO or motion-blob detections along the curve
        snapped: List[Tuple[int, float, float, str, float]] = [(0, x0, y0, "anchor", 1.0)]
        for k in range(1, dt):
            tk = t_a + k
            m_bk = compose_transforms(cam_transforms, t_b, tk)
            pred_fx, pred_fy = transform_point(m_bk, float(xs[k]), float(ys[k]))

            best_det: Optional[Detection] = None
            best_score = -1e9
            for idx, d in enumerate(frame_detections[tk]):
                if d.source != "motion" and static_flags[tk][idx]:
                    continue
                dist = math.hypot(d.x - pred_fx, d.y - pred_fy)
                if dist > 26.0:
                    continue
                sc = (2.0 + d.conf if d.source != "motion" else 0.6 + 0.004 * d.motion_energy) - dist / 26.0
                if sc > best_score:
                    best_score = sc
                    best_det = d

            if best_det is not None:
                m_kb = invert_affine(m_bk)
                sx, sy = transform_point(m_kb, best_det.x, best_det.y)
                # Monotonicity/smoothness guard vs previous snapped point
                _, prev_x, prev_y, _, _ = snapped[-1]
                prev_k = snapped[-1][0]
                step_dt = k - prev_k
                if math.hypot(sx - prev_x, sy - prev_y) <= max_speed * step_dt * 1.2 + 22.0:
                    st = "detected" if best_det.source != "motion" else "motion"
                    snapped.append((k, sx, sy, st, best_det.conf))

        snapped.append((dt, x1, y1, "anchor", 1.0))

        # Populate gap frames cleanly between snapped points
        for s_idx in range(len(snapped) - 1):
            k0, ax, ay, _, _ = snapped[s_idx]
            k1, bx, by, st1, conf1 = snapped[s_idx + 1]
            if k1 < dt:
                tk1 = t_a + k1
                m_bk1 = compose_transforms(cam_transforms, t_b, tk1)
                fx, fy = transform_point(m_bk1, bx, by)
                positions[tk1] = (fx, fy)
                statuses[tk1] = st1
                confidences[tk1] = conf1
            span = k1 - k0
            for k in range(k0 + 1, k1):
                tk = t_a + k
                frac = (k - k0) / float(span)
                # Blend linear between snapped points with curved reference
                lx = ax + frac * (bx - ax)
                ly = ay + frac * (by - ay)
                ix = 0.65 * lx + 0.35 * float(xs[k])
                iy = 0.65 * ly + 0.35 * float(ys[k])
                m_bk = compose_transforms(cam_transforms, t_b, tk)
                fx, fy = transform_point(m_bk, ix, iy)
                positions[tk] = (fx, fy)
                statuses[tk] = "interpolated"
                confidences[tk] = 0.0
                if dt >= 4:
                    recovery_targets.append((tk, fx, fy))

    # Add lead-in frames before first tracklet & lead-out frames after last tracklet as recovery targets
    first_t = tracklets[chain_indices[0]].start_frame
    if 0 < first_t <= int(round(0.6 * fps)):
        vx_s, vy_s = start_vels[chain_indices[0]]
        sx, sy = tracklets[chain_indices[0]].points[0].det.x, tracklets[chain_indices[0]].points[0].det.y
        for tk in range(first_t - 1, -1, -1):
            dt_back = tk - first_t
            m_sb = compose_transforms(cam_transforms, first_t, tk)
            px, py = transform_point(m_sb, sx + vx_s * dt_back, sy + vy_s * dt_back)
            if 0 <= px < width and 0 <= py < height:
                recovery_targets.append((tk, px, py))

    last_t = tracklets[chain_indices[-1]].end_frame
    if last_t < n - 1 and (n - 1 - last_t) <= int(round(0.6 * fps)):
        vx_e, vy_e = end_vels[chain_indices[-1]]
        ex, ey = tracklets[chain_indices[-1]].points[-1].det.x, tracklets[chain_indices[-1]].points[-1].det.y
        for tk in range(last_t + 1, n):
            dt_fwd = tk - last_t
            m_ef = compose_transforms(cam_transforms, last_t, tk)
            px, py = transform_point(m_ef, ex + vx_e * dt_fwd, ey + vy_e * dt_fwd)
            if 0 <= px < width and 0 <= py < height:
                recovery_targets.append((tk, px, py))

    # Light bounce-preserving smoothing in camera-compensated coordinates
    smoothed = list(positions)
    for t in range(1, n - 1):
        if positions[t - 1] is None or positions[t] is None or positions[t + 1] is None:
            continue
        m_prev = cam_transforms[t]
        m_next = invert_affine(cam_transforms[t + 1]) if t + 1 < n else None
        p_prev = transform_point(m_prev, positions[t - 1][0], positions[t - 1][1])
        p_curr = positions[t]
        p_next = transform_point(m_next, positions[t + 1][0], positions[t + 1][1])

        v1x, v1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        s1, s2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
        if s1 > 1.5 and s2 > 1.5:
            cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (s1 * s2)))
            angle_deg = math.degrees(math.acos(cos_a))
            if angle_deg > 35.0 or abs(s2 - s1) > 12.0:
                continue  # Preserve crisp bounce/kick V-shapes

        nx = 0.2 * p_prev[0] + 0.6 * p_curr[0] + 0.2 * p_next[0]
        ny = 0.2 * p_prev[1] + 0.6 * p_curr[1] + 0.2 * p_next[1]
        smoothed[t] = (nx, ny)

    return smoothed, statuses, confidences, recovery_targets
