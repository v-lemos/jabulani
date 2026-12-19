"""Camera motion compensation, affine transforms, and 3-frame motion cues."""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .detector import Detection, PersonBox


class CameraMotionEstimator:
    """Estimate prev -> curr 2D similarity/affine camera motion via LK + RANSAC."""

    def __init__(self, target_width: int = 640):
        self.target_width = max(160, int(target_width))

    def estimate_pair(
        self,
        prev_bgr: np.ndarray,
        curr_bgr: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], float, float, float]:
        """Return (full_res_2x3_affine, dx, dy, inlier_ratio)."""
        h, w = curr_bgr.shape[:2]
        th = max(1, int(round(h * self.target_width / float(w))))
        g_prev = cv2.cvtColor(
            cv2.resize(prev_bgr, (self.target_width, th), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )
        g_curr = cv2.cvtColor(
            cv2.resize(curr_bgr, (self.target_width, th), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )

        mask = np.zeros_like(g_prev)
        mask[int(th * 0.12):, :] = 255
        pts_prev = cv2.goodFeaturesToTrack(
            g_prev, maxCorners=400, qualityLevel=0.01, minDistance=8, mask=mask
        )
        if pts_prev is None or len(pts_prev) < 12:
            return None, 0.0, 0.0, 0.0

        lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        pts_curr, st_fwd, _ = cv2.calcOpticalFlowPyrLK(g_prev, g_curr, pts_prev, None, **lk_params)
        if pts_curr is None or st_fwd is None:
            return None, 0.0, 0.0, 0.0
        pts_back, st_back, _ = cv2.calcOpticalFlowPyrLK(g_curr, g_prev, pts_curr, None, **lk_params)
        if pts_back is None or st_back is None:
            return None, 0.0, 0.0, 0.0

        fb_err = np.linalg.norm(pts_back.reshape(-1, 2) - pts_prev.reshape(-1, 2), axis=1)
        valid = st_fwd.reshape(-1).astype(bool) & st_back.reshape(-1).astype(bool) & (fb_err < 1.5)
        src = pts_prev.reshape(-1, 2)[valid]
        dst = pts_curr.reshape(-1, 2)[valid]
        if len(src) < 12:
            return None, 0.0, 0.0, 0.0

        m_small, inliers = cv2.estimateAffinePartial2D(
            src,
            dst,
            method=cv2.RANSAC,
            ransacReprojThreshold=2.0,
            maxIters=1000,
            confidence=0.99,
            refineIters=10,
        )
        if m_small is None or inliers is None:
            return None, 0.0, 0.0, 0.0

        inlier_count = int(inliers.reshape(-1).astype(bool).sum())
        inlier_ratio = inlier_count / float(len(src))
        if inlier_count < 12 or inlier_ratio < 0.30:
            return None, 0.0, 0.0, inlier_ratio

        a, b = float(m_small[0, 0]), float(m_small[0, 1])
        c, d = float(m_small[1, 0]), float(m_small[1, 1])
        scale = math.hypot(a, c)
        angle = math.atan2(c, a)
        factor = w / float(self.target_width)
        dx = float(m_small[0, 2]) * factor
        dy = float(m_small[1, 2]) * factor

        if not (
            0.90 <= scale <= 1.10
            and abs(angle) <= math.radians(10.0)
            and abs(dx) <= w * 0.15
            and abs(dy) <= h * 0.12
        ):
            return None, 0.0, 0.0, inlier_ratio

        m_full = np.array([[a, b, dx], [c, d, dy]], dtype=np.float32)
        return m_full, dx, dy, inlier_ratio


def affine_to_h(matrix: np.ndarray) -> np.ndarray:
    """Convert a 2x3 affine matrix to a 3x3 float64 homogeneous matrix."""
    h = np.eye(3, dtype=np.float64)
    h[:2, :] = np.asarray(matrix, dtype=np.float64)
    return h


def invert_affine(matrix: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Invert a 2x3 affine matrix safely."""
    if matrix is None:
        return None
    inv = cv2.invertAffineTransform(np.asarray(matrix, dtype=np.float32))
    return inv.astype(np.float32)


def transform_point(matrix: Optional[np.ndarray], x: float, y: float) -> Tuple[float, float]:
    """Apply a 2x3 affine transform to point (x, y)."""
    if matrix is None:
        return float(x), float(y)
    nx = float(matrix[0, 0]) * x + float(matrix[0, 1]) * y + float(matrix[0, 2])
    ny = float(matrix[1, 0]) * x + float(matrix[1, 1]) * y + float(matrix[1, 2])
    return nx, ny


def transform_velocity(matrix: Optional[np.ndarray], vx: float, vy: float) -> Tuple[float, float]:
    """Apply the linear part of a 2x3 affine transform to velocity (vx, vy)."""
    if matrix is None:
        return float(vx), float(vy)
    nvx = float(matrix[0, 0]) * vx + float(matrix[0, 1]) * vy
    nvy = float(matrix[1, 0]) * vx + float(matrix[1, 1]) * vy
    return nvx, nvy


def compose_transforms(
    matrices: Sequence[Optional[np.ndarray]],
    start_idx: int,
    end_idx: int,
) -> np.ndarray:
    """Compose frame-to-frame transforms so points in start_idx map into end_idx.

    matrices[t] maps coordinates from frame t-1 to frame t.
    """
    h = np.eye(3, dtype=np.float64)
    if start_idx == end_idx:
        return h[:2, :].astype(np.float32)
    if start_idx < end_idx:
        for t in range(start_idx + 1, end_idx + 1):
            m = matrices[t]
            if m is not None:
                h = affine_to_h(m) @ h
    else:
        for t in range(start_idx, end_idx, -1):
            m = matrices[t]
            if m is not None:
                inv = invert_affine(m)
                if inv is not None:
                    h = affine_to_h(inv) @ h
    return h[:2, :].astype(np.float32)


def _warped_color_diff(
    curr_blur: np.ndarray,
    other_bgr: np.ndarray,
    matrix: np.ndarray,
    valid_src: np.ndarray,
) -> np.ndarray:
    h, w = curr_blur.shape[:2]
    warped = cv2.warpAffine(other_bgr, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    warped_blur = cv2.GaussianBlur(warped, (3, 3), 0)
    diff = np.max(cv2.absdiff(curr_blur, warped_blur), axis=2)
    mask = cv2.warpAffine(valid_src, matrix, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    diff[mask == 0] = 0
    return diff


def compute_motion_map(
    frame_prev: Optional[np.ndarray],
    frame_curr: np.ndarray,
    frame_next: Optional[np.ndarray],
    m_prev_to_curr: Optional[np.ndarray],
    m_next_to_curr: Optional[np.ndarray],
) -> np.ndarray:
    """Compute 3-frame camera-compensated color difference map (uint8 HxW)."""
    h, w = frame_curr.shape[:2]
    curr_blur = cv2.GaussianBlur(frame_curr, (3, 3), 0)

    valid_src = np.full((h, w), 255, dtype=np.uint8)
    valid_src[:10, :] = 0
    valid_src[-10:, :] = 0
    valid_src[:, :10] = 0
    valid_src[:, -10:] = 0

    d_prev = (
        _warped_color_diff(curr_blur, frame_prev, m_prev_to_curr, valid_src)
        if frame_prev is not None and m_prev_to_curr is not None
        else None
    )
    d_next = (
        _warped_color_diff(curr_blur, frame_next, m_next_to_curr, valid_src)
        if frame_next is not None and m_next_to_curr is not None
        else None
    )

    if d_prev is not None and d_next is not None:
        motion = np.minimum(d_prev, d_next)
    elif d_prev is not None:
        motion = d_prev
    elif d_next is not None:
        motion = d_next
    else:
        motion = np.zeros((h, w), dtype=np.uint8)

    motion[:10, :] = 0
    motion[-10:, :] = 0
    motion[:, :10] = 0
    motion[:, -10:] = 0
    return motion


def extract_motion_blobs(
    motion_map: np.ndarray,
    frame_curr: np.ndarray,
    person_boxes: Sequence[PersonBox],
    roi: Optional[Tuple[int, int, int, int]] = None,
    min_peak: int = 22,
    max_blobs: int = 25,
) -> List[Detection]:
    """Extract compact moving ball-like blobs from the 3-frame motion map."""
    h, w = motion_map.shape[:2]
    if roi is not None:
        rx1, ry1, rx2, ry2 = (
            max(0, int(roi[0])),
            max(0, int(roi[1])),
            min(w, int(roi[2])),
            min(h, int(roi[3])),
        )
    else:
        rx1, ry1, rx2, ry2 = 0, 0, w, h

    if rx2 <= rx1 or ry2 <= ry1:
        return []

    sub_motion = motion_map[ry1:ry2, rx1:rx2]
    _, bw_img = cv2.threshold(sub_motion, 18, 255, cv2.THRESH_BINARY)
    kernel = np.ones((3, 3), dtype=np.uint8)
    bw_img = cv2.morphologyEx(bw_img, cv2.MORPH_OPEN, kernel)
    bw_img = cv2.dilate(bw_img, kernel)

    contours, _ = cv2.findContours(bw_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    gray_curr = cv2.cvtColor(frame_curr, cv2.COLOR_BGR2GRAY)

    blobs: List[Detection] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if not (14.0 <= area <= 650.0):
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if min(bw, bh) < 4 or max(bw, bh) > 36:
            continue
        aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
        if aspect > 3.0:
            continue

        gx1, gy1 = rx1 + bx, ry1 + by
        gx2, gy2 = gx1 + bw, gy1 + bh
        cx = gx1 + bw * 0.5
        cy = gy1 + bh * 0.5

        peak = int(motion_map[gy1:gy2, gx1:gx2].max())
        if peak < min_peak:
            continue

        # Reject blobs inside the upper 72% of detected players
        in_person = "none"
        skip_upper = False
        for px1, py1, px2, py2 in person_boxes:
            ph = py2 - py1
            if ph <= 0 or (px2 - px1) <= 0:
                continue
            if (px1 - 4.0) <= cx <= (px2 + 4.0) and (py1 - 2.0) <= cy <= (py2 + 4.0):
                if cy <= py1 + 0.72 * ph:
                    skip_upper = True
                    break
                in_person = "feet"
        if skip_upper:
            continue

        # Local ring contrast check to reject faint pan shimmer
        pad = max(6, int(round(max(bw, bh) * 0.7)))
        ox1, oy1 = max(0, gx1 - pad), max(0, gy1 - pad)
        ox2, oy2 = min(w, gx2 + pad), min(h, gy2 + pad)
        outer_patch = gray_curr[oy1:oy2, ox1:ox2]
        inner_patch = gray_curr[gy1:gy2, gx1:gx2]
        n_outer = outer_patch.size - inner_patch.size
        if n_outer > 0:
            mean_in = float(inner_patch.mean())
            mean_ring = (float(outer_patch.sum()) - float(inner_patch.sum())) / float(n_outer)
            if abs(mean_in - mean_ring) < 10.0:
                continue

        pseudo_conf = min(0.45, 0.08 + (peak - min_peak) / 220.0)
        blobs.append(
            Detection(
                x=float(cx),
                y=float(cy),
                conf=float(pseudo_conf),
                bw=float(bw),
                bh=float(bh),
                source="motion",
                motion_energy=float(peak),
                in_person=in_person,
            )
        )

    blobs.sort(key=lambda d: d.motion_energy, reverse=True)
    return blobs[:max_blobs]
