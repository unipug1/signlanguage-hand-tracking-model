from collections import deque
from dataclasses import dataclass, field
import numpy as np

def angle(a, b, c):
    # create 2 vectors 
    u, v = a - b, c - b
    # compute dot prod & angle
    norm = np.linalg.norm(u) * np.linalg.norm(v)
    if norm < 1e-6:
        # avoid dividing by 0 if either vector has almost 0 length
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / norm, -1, 1))))

@dataclass
class HandFeatures:
    p: np.ndarray
    scale: float
    bends: list[float] # [index, middle, ring, pinky] angles
    reaches: list[float] # [index, middle, ring, pinky] tip/pip angles
    extended: list[bool] # [index, middle, ring, pinky]
    curled: list[bool] # [index, middle, ring, pinky]
    thumb_angle: float
    palm_axis: np.ndarray

    def dist(self, i: int, j: int) -> float:
        return float(np.linalg.norm(self.p[i] - self.p[j]) / self.scale)

def extract_features(image_points) -> HandFeatures | None:
    if image_points is None:
        return None
    p = np.asarray(image_points, dtype=float)
    if p.shape != (21, 2) or not np.isfinite(p).all():
        return None
    scale = float(np.linalg.norm(p[9] - p[0]))
    if scale < 1e-6:
        return None

    bends, reaches, extended, curled = [], [], [], []
    for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
        b = angle(p[mcp], p[pip], p[tip])
        r = float(np.linalg.norm(p[tip] - p[0]) / max(np.linalg.norm(p[pip] - p[0]), 1e-6))
        bends.append(b)
        reaches.append(r)
        extended.append(b > 155 and r > 1.12)
        curled.append(b < 120 and r < 1.10)

    return HandFeatures(
        p=p,
        scale=scale,
        bends=bends,
        reaches=reaches,
        extended=extended,
        curled=curled,
        thumb_angle=angle(p[2], p[3], p[4]),
        palm_axis=(p[9] - p[0]) / scale,
    )

def alphabet_a(f: HandFeatures) -> bool:
    return (all(f.curled) and f.thumb_angle > 150 and
            f.dist(4, 6) < 0.35 and f.dist(4, 10) > 0.35 and
            np.dot(f.p[4] - f.p[5], f.palm_axis) > 0.0)

def alphabet_b(f: HandFeatures) -> bool:
    together = f.dist(8, 12) < 0.35 and f.dist(12, 16) < 0.35 and f.dist(16, 20) < 0.35
    thumb_in = f.dist(4, 9) < 0.55 or f.dist(4, 13) < 0.55
    return all(f.extended) and together and thumb_in

def alphabet_c(f: HandFeatures) -> bool:
    curved = all(95 <= b <= 155 for b in f.bends)
    together = f.dist(8, 12) < 0.35 and f.dist(12, 16) < 0.35 and f.dist(16, 20) < 0.35
    return (curved and together and 110 <= f.thumb_angle <= 165 and
            0.35 <= f.dist(4, 8) <= 1.15 and f.dist(4, 9) > 0.55)

def alphabet_d(f: HandFeatures) -> bool:
    return (f.extended[0] and all(f.curled[1:]) and
            f.dist(4, 12) < 0.35 and f.dist(4, 8) > 0.55)

def alphabet_e(f: HandFeatures) -> bool:
    # thumb curls under the 4 curled fingertips
    thumb_below_tips = all(
        np.dot(f.p[tip] - f.p[4], f.palm_axis) > 0.02
        for tip in (8, 12, 16, 20)
    )
    return (all(f.curled) and f.thumb_angle < 150 and 
            f.dist(4, 10) < 0.55 and thumb_below_tips)

def alphabet_f(f: HandFeatures) -> bool:
    three_up = all(f.extended[1:])
    three_together = f.dist(12, 16) < 0.35 and f.dist(16, 20) < 0.35
    return three_up and three_together and not f.extended[0] and f.dist(4, 8) < 0.35

def alphabet_g(f: HandFeatures) -> bool:
    idx_vec, thb_vec = f.p[8] - f.p[5], f.p[4] - f.p[2]
    norm = np.linalg.norm(idx_vec) * np.linalg.norm(thb_vec)
    parallel = norm > 1e-6 and (np.dot(idx_vec, thb_vec) / norm) > 0.75
    horizontal = abs(idx_vec[0]) > abs(idx_vec[1])
    return (f.bends[0] > 150 and all(f.curled[1:]) and f.thumb_angle > 150 and
            parallel and horizontal and 0.25 <= f.dist(4, 8) <= 0.85)

def alphabet_h(f: HandFeatures) -> bool:
    idx_vec, mid_vec = f.p[8] - f.p[5], f.p[12] - f.p[9]
    norm = np.linalg.norm(idx_vec) * np.linalg.norm(mid_vec)
    parallel = norm > 1e-6 and (np.dot(idx_vec, mid_vec) / norm) > 0.75
    horizontal = abs(idx_vec[0]) > abs(idx_vec[1])
    return (f.bends[0] > 150 and f.bends[1] > 150 and all(f.curled[2:]) and
            parallel and horizontal and f.dist(8, 12) < 0.35)

def alphabet_i(f: HandFeatures) -> bool:
    thumb_in = f.dist(4, 9) < 0.55 or f.dist(4, 13) < 0.55
    return f.extended[3] and all(f.curled[:3]) and thumb_in

def alphabet_k(f: HandFeatures) -> bool:
    v_sep = f.dist(8, 12) > 0.25
    thumb_mid = f.dist(4, 10) < 0.35 and f.dist(4, 6) < 0.45
    thumb_up = np.dot(f.p[4] - f.p[9], f.palm_axis) > 0.15
    return f.extended[0] and f.extended[1] and all(f.curled[2:]) and v_sep and thumb_mid and thumb_up

def alphabet_l(f: HandFeatures) -> bool:
    idx_vec, thb_vec = f.p[8] - f.p[5], f.p[4] - f.p[2]
    norm = np.linalg.norm(idx_vec) * np.linalg.norm(thb_vec)
    perpendicular = norm > 1e-6 and abs(np.dot(idx_vec, thb_vec) / norm) < 0.45
    return (f.extended[0] and all(f.curled[1:]) and
            f.thumb_angle > 150 and perpendicular and f.dist(4, 8) > 0.75)

def alphabet_m(f: HandFeatures) -> bool:
    # thumb tucked under the ring finger
    # sit near ring MCP knuckle (13)
    thumb_deep = f.dist(4, 13) < 0.30 and f.dist(4, 17) < 0.35
    thumb_low = np.dot(f.p[4] - f.p[13], f.palm_axis) < 0.05
    # index, middle, and ring fingers fold all the way down over thumb
    three_folded_deep = all(r < 0.95 for r in f.reaches[:3])
    return all(f.curled) and thumb_deep and thumb_low and three_folded_deep

# priority order - most specific/constrained shapes checked first
RULES = (
    ("F", alphabet_f),
    ("B", alphabet_b),
    ("K", alphabet_k),
    ("H", alphabet_h),
    ("G", alphabet_g),
    ("D", alphabet_d),
    ("L", alphabet_l),
    ("I", alphabet_i),
    ("E", alphabet_e),
    ("M", alphabet_m),
    ("A", alphabet_a),
    ("C", alphabet_c),
)
   
# main entry point - checks posture of each finger
# evaluate gesture in strict priority order
def classify_gesture(points, image_points=None):
    # fall back to 2d projection of points if image points not supplied
    pts2d = image_points if image_points is not None else (
        np.asarray(points, dtype=float)[:, :2] if points is not None else None
    )
    features = extract_features(pts2d)
    if features is None:
        return None

    for letter, check in RULES:
        if check(features):
            return letter
    return None

@dataclass
class GestureLatch:
    label: str | None = None
    candidate: str | None = None
    candidate_since: float = 0.0
    last_supported: float = 0.0
    confirm_seconds: float = 0.16
    release_seconds: float = 0.35

    def update(self, candidate, now):
        if candidate != self.candidate:
            self.candidate = candidate
            self.candidate_since = now
        if candidate is not None and candidate == self.label:
            self.last_supported = now
        if candidate is not None and now - self.candidate_since >= self.confirm_seconds:
            self.label = candidate
            self.last_supported = now
        if now - self.last_supported > self.release_seconds:
            self.label = None
        return self.label