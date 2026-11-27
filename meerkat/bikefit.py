"""Bike fit: map the rider's skeleton on the bike and measure joint angles from video.

Protocol: one clip per view (phone videos, or `meerkat bikefit record` with the laptop camera)
  front, back ... pedal steadily for ~20 s: knee tracking, hip rock, shoulder tilt
  left, right ... pedal ~20 s, then stop with THAT side's foot at 6 o'clock and hold still ~5 s:
                  per-stroke knee / hip / ankle angles while pedalling, plus the static knee and
                  hip angle at 6 o'clock
Camera: ~3 m away and LEVEL, with the lens at the height of the middle of the rider's leg (halfway
between hip and ankle). `record` finds that height for you with calm beeps. Side views square to the
bike (lens pointing straight at the bottom bracket); front/back views on the bike's centre line.

Angles are measured in the image plane, the standard for 2D video fits. They are only as good as
the camera's squareness, so the report checks it (pedal-path roundness, thigh length change).
Pose model: MediaPipe PoseLandmarker (Apache 2.0).
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import DATA_DIR, MODELS_DIR
from .hands import _quiet_stderr

POSE_MODELS = {"heavy": "pose_landmarker_heavy.task", "full": "pose_landmarker_full.task"}
VIEWS = ("front", "left", "back", "right")
SIDE_VIEWS = ("left", "right")
BIKEFIT_DIR = DATA_DIR / "bikefit"
CRANK_MM = 172.5
MIN_VIS = 0.3

# MediaPipe Pose landmark indexes, by the rider's own left / right
J = {"left": dict(shoulder=11, elbow=13, wrist=15, hip=23, knee=25, ankle=27, heel=29, toe=31),
     "right": dict(shoulder=12, elbow=14, wrist=16, hip=24, knee=26, ankle=28, heel=30, toe=32)}
LEG = ("hip", "knee", "ankle", "heel", "toe")
OTHER = {"left": "right", "right": "left"}
BODY = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25),
        (25, 27), (27, 29), (29, 31), (27, 31), (24, 26), (26, 28), (28, 30), (30, 32), (28, 32)]

# guide ranges: commonly cited starting points, not prescriptions
GUIDE = {
    "static_knee_flexion": (25.0, 35.0, "knee flexion with the foot at 6 o'clock (Holmes method)"),
    "dynamic_knee_extension": (140.0, 150.0, "largest knee angle while pedalling"),
}


# ---------------------------------------------------------------- pose extraction
class PoseModel:
    """MediaPipe PoseLandmarker in VIDEO mode (one per clip: timestamps must increase)."""

    def __init__(self, variant: str = "heavy"):
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        path = MODELS_DIR / POSE_MODELS[variant]
        if not path.exists():
            raise FileNotFoundError(f"{path} missing. Run: meerkat fetch-models")
        self._mp = mp
        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)), running_mode=vision.RunningMode.VIDEO,
            num_poses=1, min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        with _quiet_stderr():
            self.lm = vision.PoseLandmarker.create_from_options(opts)
        self._first = True

    def __call__(self, frame_bgr: np.ndarray, ts_ms: int) -> np.ndarray | None:
        """-> 33x3 (x, y normalised to 0..1, visibility), or None if nobody was found."""
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if self._first:
            with _quiet_stderr():
                res = self.lm.detect_for_video(img, ts_ms)
            self._first = False
        else:
            res = self.lm.detect_for_video(img, ts_ms)
        if not res.pose_landmarks:
            return None
        return np.array([[p.x, p.y, p.visibility] for p in res.pose_landmarks[0]], np.float64)

    def close(self) -> None:
        with _quiet_stderr():
            self.lm.close()


@dataclass
class PoseTrack:
    pts: np.ndarray            # (T, 33, 2) pixels, NaN where undetected or barely visible (raw)
    vis: np.ndarray            # (T, 33)
    fps: float
    size: tuple[int, int]      # (w, h) of the source video
    path: str = ""


def video_fps(cap) -> float:
    fps = cap.get(cv2.CAP_PROP_FPS)
    return float(fps) if 1 < fps < 400 else 30.0


def extract(path, variant: str = "heavy", max_side: int = 1280, log=None) -> PoseTrack:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {path}")
    fps = video_fps(cap)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    model = PoseModel(variant)
    pts, vis, size, i, t0 = [], [], (0, 0), 0, time.time()
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            h, w = f.shape[:2]
            size = (w, h)
            s = min(1.0, max_side / max(h, w))
            small = cv2.resize(f, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else f
            r = model(small, int(round(i * 1000 / fps)))
            if r is None:
                pts.append(np.full((33, 2), np.nan))
                vis.append(np.zeros(33))
            else:
                pts.append(r[:, :2] * (w, h))
                vis.append(r[:, 2])
            i += 1
            if log and i % 60 == 0:
                log(f"  {Path(path).name}: {i}/{total or '?'} frames ({i / max(time.time() - t0, 1e-6):.0f} fps)")
    finally:
        cap.release()
        model.close()
    if not pts:
        raise RuntimeError(f"No frames in {path}")
    pts, vis = np.array(pts), np.array(vis)
    pts[vis < MIN_VIS] = np.nan
    return PoseTrack(pts, vis, fps, size, str(path))


# ---------------------------------------------------------------- geometry helpers
def smooth(x: np.ndarray, fps: float, window_s: float = 0.15) -> np.ndarray:
    """Savitzky-Golay (quadratic) smoothing along time (axis 0): removes landmark jitter without
    flattening peaks, so the largest knee angle and the pedal circle keep their size. Zero-phase
    (offline). Frames whose window touches a gap are left as they are."""
    h = max(1, int(round(window_s * fps / 2)))
    if len(x) < 2 * h + 1:
        return x.copy()
    k = np.arange(-h, h + 1)
    coef = np.linalg.pinv(np.stack([np.ones_like(k), k, k ** 2], 1).astype(float))[0]
    flat = x.reshape(len(x), -1)
    out = flat.copy()
    for j in range(flat.shape[1]):
        col = flat[:, j]
        valid = ~np.isnan(col)
        sm = np.convolve(np.where(valid, col, 0.0), coef[::-1], "same")
        full = np.convolve(valid.astype(float), np.ones(2 * h + 1), "same") > 2 * h + 0.5
        full[:h] = full[len(col) - h:] = False
        out[:, j] = np.where(full, sm, col)
    return out.reshape(x.shape)


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Internal angle at b (degrees), vectorised over leading axes; NaN propagates."""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-12)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of each run of True."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _med(x) -> float | None:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(np.median(x)) if len(x) else None


def _r(x, nd=1):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), nd)


def near_leg(pts: np.ndarray, side: str) -> tuple[np.ndarray, int]:
    """The camera-side leg (T, 5, 2) in LEG order. MediaPipe sometimes swaps the left/right labels
    of the legs for a few frames in side views. A swap shows up as a jump far bigger than a frame's
    motion, landing where the other leg should be; undo those. Knees crossing in the image (twice a
    revolution) move smoothly, so constant-velocity prediction keeps them apart."""
    own = pts[:, [J[side][k] for k in LEG]]
    other = pts[:, [J[OTHER[side]][k] for k in LEG]]
    thigh = np.nanmedian(np.linalg.norm(own[:, 1] - own[:, 0], axis=1)) if np.isfinite(own[:, :2]).any() else np.nan
    jump = 0.5 * (thigh if np.isfinite(thigh) else 100.0)  # summed over knee + ankle
    out, swaps, hist = own.copy(), 0, []
    for t in range(len(pts)):
        a, b = own[t, 1:3], other[t, 1:3]  # knee, ankle
        if hist and not np.isnan(a).any() and not np.isnan(b).any():
            pred = hist[-1] + (hist[-1] - hist[-2]) if len(hist) > 1 else hist[-1]
            da = np.linalg.norm(a - pred, axis=1).sum()
            db = np.linalg.norm(b - pred, axis=1).sum()
            if da > jump and db < 0.5 * da:
                out[t], swaps = other[t], swaps + 1
        if np.isnan(out[t, 1:3]).any():
            hist = []
        else:
            hist = (hist + [out[t, 1:3]])[-2:]
    return out, swaps


def find_hold(speed: np.ndarray, fps: float, still: float = 0.3, min_s: float = 1.0) -> tuple[int, int] | None:
    """Longest stretch where the foot is still (speed in thigh lengths / s), trimmed for settling."""
    best = None
    for a, b in runs(np.nan_to_num(speed, nan=np.inf) < still):
        if b - a >= min_s * fps and (best is None or b - a > best[1] - best[0]):
            best = (a, b)
    if best is None:
        return None
    trim = int(0.25 * fps)
    a, b = best
    return (a + trim, b - trim) if b - a > 2 * trim + 2 else best


# ---------------------------------------------------------------- side views
def analyse_side(track: PoseTrack, view: str, crank_mm: float = CRANK_MM) -> dict:
    """Knee / hip / ankle / trunk angles per pedal stroke and at the 6 o'clock hold."""
    fps, side = track.fps, view
    leg, swaps = near_leg(track.pts, side)
    leg = smooth(leg, fps)
    upj = [J[side][k] for k in ("shoulder", "elbow", "wrist")]
    up = track.pts[:, upj].copy()
    alt = track.pts[:, [J[OTHER[side]][k] for k in ("shoulder", "elbow", "wrist")]]
    up = np.where(np.isnan(up), alt, up)  # the far arm stands in when the near one is hidden
    up = smooth(up, fps)
    hip, knee, ankle, heel, toe = (leg[:, i] for i in range(5))
    shoulder, elbow, wrist = up[:, 0], up[:, 1], up[:, 2]
    foot = heel + 0.7 * (toe - heel)  # ball of the foot, over the pedal spindle
    foot = np.where(np.isnan(foot), ankle, foot)

    knee_a = joint_angle(hip, knee, ankle)
    hip_a = joint_angle(shoulder, hip, knee)
    ankle_a = joint_angle(knee, ankle, toe)
    elbow_a = joint_angle(shoulder, elbow, wrist)
    trunk = np.degrees(np.arctan2(hip[:, 1] - shoulder[:, 1], np.abs(shoulder[:, 0] - hip[:, 0])))
    forward = 1.0 if (_med(shoulder[:, 0] - hip[:, 0]) or 1.0) >= 0 else -1.0
    thigh = np.linalg.norm(knee - hip, axis=1)
    thigh_med = _med(thigh) or 1.0
    vel = np.gradient(foot, axis=0) * fps if len(foot) > 1 else np.zeros_like(foot)
    speed = np.linalg.norm(vel, axis=1) / thigh_med

    checks: list[str] = []
    detected = float(np.mean(~np.isnan(knee_a)))
    if detected < 0.7:
        checks.append(f"The {side} leg was only found in {detected:.0%} of frames: check lighting and "
                      "that the whole rider is in frame.")
    if swaps:
        checks.append(f"Corrected {swaps} frame(s) where the pose model swapped the legs' labels.")

    hold = find_hold(speed, fps)
    in_hold = np.zeros(len(foot), bool)
    if hold:
        in_hold[hold[0]:hold[1]] = True
    spin = ~in_hold & ~np.isnan(speed) & (speed > 1.0)

    # crank geometry from the pedalling frames: the foot traces a circle around the bottom bracket
    crank = None
    theta = np.full(len(foot), np.nan)
    if spin.sum() >= fps:
        fx, fy = foot[spin, 0], foot[spin, 1]
        x2, x98, y2, y98 = *np.percentile(fx, [2, 98]), *np.percentile(fy, [2, 98])
        cx, cy, r = (x2 + x98) / 2, (y2 + y98) / 2, (y98 - y2) / 2
        aspect = (x98 - x2) / max(y98 - y2, 1e-6)
        crank = dict(centre=[cx, cy], radius_px=r, aspect=aspect, mm_per_px=crank_mm / max(r, 1e-6))
        for _ in range(2):  # crank angle: 0 = 12 o'clock, 90 = forward (3 o'clock), 180 = 6 o'clock
            theta = np.degrees(np.arctan2((foot[:, 0] - cx) * forward, -(foot[:, 1] - cy))) % 360
            d = np.diff(np.unwrap(np.radians(theta[spin])))
            if not len(d) or np.nanmedian(d) >= 0:
                break
            forward = -forward  # pedals turn the other way: rider faces the other direction
        if not 0.85 <= aspect <= 1.15:
            checks.append(f"The pedal path is an ellipse (width/height {aspect:.2f}), not a circle: the camera "
                          "isn't square to the bike, so angles are off. Point the lens straight at the bottom bracket.")
    else:
        checks.append("Not enough pedalling found to track the crank: pedal steadily for ~20 s.")

    cv_thigh = float(np.nanstd(thigh[spin]) / thigh_med) if spin.any() else 0.0
    if cv_thigh > 0.06:
        checks.append(f"The thigh's length changes {cv_thigh:.0%} over the stroke: the camera is too close "
                      "or not level/square. Move it back to ~3 m, level, at mid-leg height.")

    # pedal strokes: consecutive passes through 6 o'clock within one unbroken stretch of pedalling
    cycles = []
    mmpp = crank["mm_per_px"] if crank else None
    if crank:
        for a, b in runs(spin):
            th = np.degrees(np.unwrap(np.radians(theta[a:b])))
            k = np.floor((th - 180) / 360)
            bdc = [a + i + 1 for i in np.flatnonzero(np.diff(k) > 0)]
            for s, e in zip(bdc, bdc[1:]):
                seg = slice(s, e)
                if np.mean(np.isnan(knee_a[seg])) > 0.3:
                    continue
                front = (np.abs(theta[seg] - 90) < 12)
                kops = (knee[seg, 0] - foot[seg, 0])[front] * forward * mmpp if front.any() else []
                cycles.append(dict(
                    start=int(s), end=int(e), rpm=60 * fps / (e - s),
                    knee_max=float(np.nanmax(knee_a[seg])), knee_min=float(np.nanmin(knee_a[seg])),
                    knee_at_6=float(knee_a[s]), hip_min=float(np.nanmin(hip_a[seg])),
                    hip_max=float(np.nanmax(hip_a[seg])),
                    ankle_range=float(np.nanmax(ankle_a[seg]) - np.nanmin(ankle_a[seg])),
                    kops_mm=_med(kops)))
        if len(cycles) < 5:
            checks.append(f"Only {len(cycles)} full pedal stroke(s) found: pedal for longer for steadier numbers.")

    def stat(key):
        v = [c[key] for c in cycles if c[key] is not None]
        return (float(np.median(v)), float(np.std(v))) if v else (None, None)

    pedalling = None
    if cycles:
        pedalling = {k: _r(stat(k)[0]) for k in ("rpm", "knee_max", "knee_min", "knee_at_6", "hip_min",
                                                   "hip_max", "ankle_range", "kops_mm")}
        pedalling["knee_max_sd"] = _r(stat("knee_max")[1])
        pedalling["strokes"] = len(cycles)
        pedalling["trunk"] = _r(_med(trunk[spin]))
        pedalling["elbow"] = _r(_med(elbow_a[spin]))

    static = None
    if hold:
        sl = slice(*hold)
        static = dict(start=int(hold[0]), end=int(hold[1]), seconds=_r((hold[1] - hold[0]) / fps),
                      knee=_r(_med(knee_a[sl])), hip=_r(_med(hip_a[sl])), ankle=_r(_med(ankle_a[sl])),
                      trunk=_r(_med(trunk[sl])), elbow=_r(_med(elbow_a[sl])))
        static["knee_flexion"] = _r(180 - static["knee"]) if static["knee"] is not None else None
        if crank:
            th = _med(theta[sl])
            static["crank_deg"] = _r(th)
            if th is not None and abs(th - 180) > 15:
                where = "12 o'clock (the other foot was at 6)" if abs(th) < 40 or th > 320 else \
                    f"{(th / 30) % 12 or 12:.1f} o'clock"
                checks.append(f"During the hold the {side} foot was at {where}, not 6 o'clock: the static "
                              f"angles are off. Hold the {side} (camera-side) foot at the bottom.")
        elif (static["knee"] or 0) < 120:
            checks.append(f"The knee is bent {static['knee']}° during the hold: is the {side} foot at 6 o'clock?")
    else:
        checks.append(f"No 6 o'clock hold found: stop with the {side} foot at the bottom and hold still for ~5 s.")

    return dict(view=view, side=side, forward=int(forward), fps=fps, frames=len(foot), crank=_round_dict(crank),
                pedalling=pedalling, static=static, cycles=cycles, checks=checks,
                _series=dict(knee=knee_a, hip=hip_a, ankle=ankle_a, elbow=elbow_a, trunk=trunk, theta=theta,
                             foot=foot, leg=leg, up=up, in_hold=in_hold))


def _round_dict(d):
    return None if d is None else {k: ([round(v, 1) for v in x] if isinstance(x, list) else round(x, 3))
                                   for k, x in d.items()}


# ---------------------------------------------------------------- front / back views
def analyse_frontal(track: PoseTrack, view: str, crank_mm: float = CRANK_MM) -> dict:
    """Knee tracking (inside/outside the hip-ankle line, side-to-side travel), hip rock, shoulder tilt."""
    fps = track.fps
    pts = track.pts.copy()
    checks: list[str] = []
    # from behind the rider's left is on the image left; from the front, on the image right
    dx = pts[:, J["left"]["hip"], 0] - pts[:, J["right"]["hip"], 0]
    expect = -1 if view == "back" else 1
    if (_med(np.sign(dx)) or expect) * expect < 0:
        for k in J["left"]:
            a, b = J["left"][k], J["right"][k]
            pts[:, [a, b]] = pts[:, [b, a]]
        checks.append("The pose model had left and right the wrong way round (it thought you faced the other "
                      "way); corrected.")
    pts = smooth(pts, fps)
    mid = (pts[:, J["left"]["hip"], 0] + pts[:, J["right"]["hip"], 0]) / 2
    legs, scales, series = {}, [], {}
    for s in ("left", "right"):
        hip, knee, ankle = (pts[:, J[s][k]] for k in ("hip", "knee", "ankle"))
        t = (knee[:, 1] - hip[:, 1]) / (ankle[:, 1] - hip[:, 1] + 1e-9)
        xline = hip[:, 0] + t * (ankle[:, 0] - hip[:, 0])
        off = (knee[:, 0] - xline) * np.sign(mid - hip[:, 0])  # + = knee inside the hip-ankle line
        y = ankle[:, 1][~np.isnan(ankle[:, 1])]
        if len(y) > fps:
            rng = np.percentile(y, 98) - np.percentile(y, 2)  # the foot rises and falls 2 crank lengths
            if rng > 5:
                scales.append(2 * crank_mm / rng)
        series[s] = dict(off=off, xline=xline)
        legs[s] = off
    mmpp = float(np.median(scales)) if scales else None
    hip_w = _med(np.abs(pts[:, J["left"]["hip"], 0] - pts[:, J["right"]["hip"], 0])) or 1.0
    unit, k = ("mm", mmpp) if mmpp else ("% hip width", 100 / hip_w)
    if not mmpp:
        checks.append("Couldn't see the feet rise and fall, so knee numbers are in % of hip width, not mm.")
    knees = {}
    for s, off in legs.items():
        v = off[~np.isnan(off)]
        if len(v) < fps:
            checks.append(f"The {s} knee was barely visible.")
            continue
        knees[s] = dict(inside=_r(np.median(v) * k), travel=_r((np.percentile(v, 95) - np.percentile(v, 5)) * k))

    def tilt(a, b):  # degrees; + = the rider's left side is lower
        L, R = pts[:, a], pts[:, b]
        return np.degrees(np.arctan2(L[:, 1] - R[:, 1], np.abs(L[:, 0] - R[:, 0])))

    hips = tilt(J["left"]["hip"], J["right"]["hip"])
    shoulders = tilt(J["left"]["shoulder"], J["right"]["shoulder"])

    def spread(x):
        x = x[~np.isnan(x)]
        return _r(np.percentile(x, 95) - np.percentile(x, 5)) if len(x) else None

    pelvis = dict(tilt=_r(_med(hips)), rock=spread(hips))
    shoulder = dict(tilt=_r(_med(shoulders)), rock=spread(shoulders))
    if pelvis["rock"] is not None and pelvis["rock"] > 5:
        checks.append(f"The hips rock {pelvis['rock']}° side to side, often a sign the saddle is too high.")
    if pelvis["tilt"] is not None and abs(pelvis["tilt"]) > 3:
        low = "left" if pelvis["tilt"] > 0 else "right"
        checks.append(f"The {low} hip sits {abs(pelvis['tilt'])}° lower on average: check saddle position, "
                      "cleats and leg length.")
    return dict(view=view, fps=fps, frames=len(pts), unit=unit, mm_per_px=_r(mmpp, 3), knees=knees,
                pelvis=pelvis, shoulders=shoulder, checks=checks,
                _series=dict(pts=pts, hips=hips, shoulders=shoulders, scale=k, unit=unit, **series))


# ---------------------------------------------------------------- annotated video
WHITE, GREY, ACCENT, HOLD, WARN = (255, 255, 255), (170, 170, 170), (60, 200, 255), (80, 220, 80), (60, 60, 230)


def _label(img, text, org, scale=0.6, colour=WHITE, thick=1):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x - 4, y - th - 6), (x + tw + 4, y + base + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def _pt(p, s):
    return None if p is None or np.isnan(p).any() else (int(p[0] * s), int(p[1] * s))


def _line(img, a, b, col, w):
    if a and b:
        cv2.line(img, a, b, col, w, cv2.LINE_AA)


def _draw_skeleton(img, pts, s, col=GREY, w=2):
    for a, b in BODY:
        _line(img, _pt(pts[a], s), _pt(pts[b], s), col, w)
    for p in pts[11:33]:
        q = _pt(p, s)
        if q:
            cv2.circle(img, q, 3, WHITE, -1, cv2.LINE_AA)


def _draw_side(img, i, track, res, s):
    se = res["_series"]
    _draw_skeleton(img, track.pts[i], s)
    leg, up = se["leg"][i], se["up"][i]
    hip, knee, ankle, heel, toe = (_pt(p, s) for p in leg)
    shoulder, elbow, wrist = (_pt(p, s) for p in up)
    col = HOLD if se["in_hold"][i] else ACCENT
    for a, b in ((shoulder, hip), (hip, knee), (knee, ankle), (ankle, heel), (heel, toe), (ankle, toe),
                 (shoulder, elbow), (elbow, wrist)):
        _line(img, a, b, col, 4)
    if res["crank"]:
        (cx, cy), r = res["crank"]["centre"], res["crank"]["radius_px"]
        cv2.circle(img, (int(cx * s), int(cy * s)), int(r * s), GREY, 1, cv2.LINE_AA)
        f = _pt(se["foot"][i], s)
        if f:
            cv2.line(img, (int(cx * s), int(cy * s)), f, GREY, 1, cv2.LINE_AA)
            cv2.circle(img, f, 6, col, -1, cv2.LINE_AA)
    for name, p, off in (("knee", knee, (14, -10)), ("hip", hip, (14, -14)), ("ankle", ankle, (14, 24)),
                         ("elbow", elbow, (14, -10))):
        v = se[name][i]
        if p and not np.isnan(v):
            _label(img, f"{name} {v:.0f}", (p[0] + off[0], p[1] + off[1]), 0.6, col)
    th, tr = se["theta"][i], se["trunk"][i]
    lines = [f"{res['view'].upper()} view  ({res['side']} leg)"]
    if not np.isnan(th):
        lines.append(f"crank {((th / 30) % 12) or 12:.1f} o'clock")
    if not np.isnan(tr):
        lines.append(f"trunk {tr:.0f} deg")
    n = sum(1 for c in res["cycles"] if c["start"] <= i)
    if res["cycles"]:
        lines.append(f"stroke {n}/{len(res['cycles'])}")
    for j, t in enumerate(lines):
        _label(img, t, (16, 34 + 30 * j), 0.65)
    if se["in_hold"][i] and res["static"]:
        st = res["static"]
        _label(img, f"6 o'clock hold: knee {st['knee']} deg ({st['knee_flexion']} flexion)   hip {st['hip']} deg",
               (16, img.shape[0] - 24), 0.8, HOLD, 2)


def _draw_frontal(img, i, track, res, s):
    se = res["_series"]
    pts = se["pts"][i]
    _draw_skeleton(img, pts, s)
    for side in ("left", "right"):
        hip, knee, ankle = (_pt(pts[J[side][k]], s) for k in ("hip", "knee", "ankle"))
        _line(img, hip, ankle, GREY, 1)
        _line(img, hip, knee, ACCENT, 4)
        _line(img, knee, ankle, ACCENT, 4)
        off = se[side]["off"][i]
        if knee and not np.isnan(off):
            v = off * se["scale"]
            u = "mm" if se["unit"] == "mm" else "%"
            _label(img, f"{side} knee {'in' if v >= 0 else 'out'} {abs(v):.0f}{u}", (knee[0] + 12, knee[1]), 0.55, ACCENT)
    for key, a, b in (("hips", "hip", "hip"), ("shoulders", "shoulder", "shoulder")):
        L, R = _pt(pts[J["left"][a]], s), _pt(pts[J["right"][b]], s)
        _line(img, L, R, HOLD, 3)
        v = se[key][i]
        if L and R and not np.isnan(v):
            low = "L" if v > 0 else "R"
            _label(img, f"{key} {abs(v):.1f} deg {low} low", (max(L[0], R[0]) + 12, (L[1] + R[1]) // 2), 0.55, HOLD)
    _label(img, f"{res['view'].upper()} view", (16, 34), 0.65)


def render(track: PoseTrack, res: dict, out: Path, max_side: int = 1280) -> list[str]:
    """Annotated copy of the clip (+ still images). Returns the files written."""
    cap = cv2.VideoCapture(track.path)
    w, h = track.size
    s = min(1.0, max_side / max(w, h))
    size = (round(w * s), round(h * s))
    writer = None
    for fourcc in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*fourcc), track.fps, size)
        if writer.isOpened():
            break
    stills = {}
    if res.get("static"):
        stills[(res["static"]["start"] + res["static"]["end"]) // 2] = out.with_name(f"{res['view']}_hold.png")
    if res.get("cycles"):
        c = sorted(res["cycles"], key=lambda c: c["knee_max"])[len(res["cycles"]) // 2]  # a typical stroke
        stills[c["start"]] = out.with_name(f"{res['view']}_6oclock_pedalling.png")
    elif "knees" in res:
        stills[len(track.pts) // 2] = out.with_name(f"{res['view']}.png")
    draw = _draw_frontal if "knees" in res else _draw_side
    written, i = [], 0
    try:
        while i < len(track.pts):
            ok, f = cap.read()
            if not ok:
                break
            img = cv2.resize(f, size, interpolation=cv2.INTER_AREA) if s < 1 else f
            draw(img, i, track, res, s)
            writer.write(img)
            if i in stills:
                cv2.imwrite(str(stills[i]), img)
                written.append(str(stills[i]))
            i += 1
    finally:
        cap.release()
        writer.release()
    return [str(out)] + written


# ---------------------------------------------------------------- report
def _guide(key: str, v) -> str:
    if v is None:
        return ""
    lo, hi, _ = GUIDE[key]
    return "within guide" if lo <= v <= hi else ("below guide" if v < lo else "above guide")


def report_md(results: dict) -> str:
    out = ["# Bike fit report", "", time.strftime("%Y-%m-%d %H:%M"), ""]
    for view in VIEWS:
        r = results.get(view)
        if not r:
            continue
        out += [f"## {view.capitalize()} view", ""]
        if "error" in r:
            out += [f"Not analysed: {r['error']}", ""]
            continue
        if view in SIDE_VIEWS:
            st, pd = r["static"], r["pedalling"]
            if st:
                lo, hi, _ = GUIDE["static_knee_flexion"]
                out += [f"**6 o'clock hold ({r['side']} foot down, {st['seconds']} s):** "
                        f"knee {st['knee']}° = {st['knee_flexion']}° flexion "
                        f"(guide {lo:.0f}–{hi:.0f}°: {_guide('static_knee_flexion', st['knee_flexion'])}), "
                        f"hip {st['hip']}°, ankle {st['ankle']}°, trunk {st['trunk']}°", ""]
                f = st["knee_flexion"]
                if f is not None and f < lo:
                    out += ["Less knee bend than the guide: the saddle may be high.", ""]
                elif f is not None and f > hi:
                    out += ["More knee bend than the guide: the saddle may be low.", ""]
            if pd:
                lo, hi, _ = GUIDE["dynamic_knee_extension"]
                out += ["**Pedalling** "
                        f"({pd['strokes']} strokes, {pd['rpm']} rpm):", "",
                        "| measure | value |", "|---|---|",
                        f"| knee, most extended (around 6 o'clock) | {pd['knee_max']}° ± {pd['knee_max_sd']} "
                        f"(guide {lo:.0f}–{hi:.0f}°: {_guide('dynamic_knee_extension', pd['knee_max'])}) |",
                        f"| knee, most bent (around 12 o'clock) | {pd['knee_min']}° |",
                        f"| knee as the foot passes 6 o'clock | {pd['knee_at_6']}° |",
                        f"| hip, most closed / most open | {pd['hip_min']}° / {pd['hip_max']}° |",
                        f"| ankle range of motion | {pd['ankle_range']}° |",
                        f"| trunk angle above horizontal | {pd['trunk']}° |",
                        f"| elbow | {pd['elbow']}° |",
                        f"| knee ahead of pedal at 3 o'clock (KOPS, joint centre) | "
                        f"{'' if pd['kops_mm'] is None else f'{pd['kops_mm']:+.0f} mm'} |", ""]
        else:
            u = r["unit"]
            rows = ["| measure | left | right |", "|---|---|---|"]
            kn = r["knees"]
            rows.append(f"| knee inside (+) / outside (-) the hip–ankle line ({u}) | "
                        f"{kn.get('left', {}).get('inside', '')} | {kn.get('right', {}).get('inside', '')} |")
            rows.append(f"| knee side-to-side travel ({u}) | "
                        f"{kn.get('left', {}).get('travel', '')} | {kn.get('right', {}).get('travel', '')} |")
            def deg(v):
                return "n/a" if v is None else f"{v}°"
            out += rows + ["", f"Hips: tilt {deg(r['pelvis']['tilt'])} (+ = left lower), rock {deg(r['pelvis']['rock'])}. "
                               f"Shoulders: tilt {deg(r['shoulders']['tilt'])}, rock {deg(r['shoulders']['rock'])}.", ""]
        if r["checks"]:
            out += ["Checks:", ""] + [f"- {c}" for c in r["checks"]] + [""]
        if r.get("files"):
            out += ["Files: " + ", ".join(Path(f).name for f in r["files"]), ""]
    L, R = (results.get(v, {}).get("static") if results.get(v) else None for v in SIDE_VIEWS)
    if L and R and L["knee"] is not None and R["knee"] is not None:
        d = abs(L["knee"] - R["knee"])
        out += ["## Left vs right", "",
                f"Static knee angle differs by {d:.1f}° (left {L['knee']}°, right {R['knee']}°)."
                + (" Over ~5° is worth checking: cleat position, leg length, or the two camera set-ups." if d > 5 else ""),
                ""]
    out += ["---", "Angles are measured in the camera's image plane. Guide ranges are common starting points, "
                   "not prescriptions: comfort, injury history and flexibility come first.", ""]
    return "\n".join(out)


def _clean(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}


def analyse(clips: dict, holds: dict | None = None, out_dir: Path | None = None, crank_mm: float = CRANK_MM,
            variant: str = "heavy", video: bool = True, log=print) -> tuple[dict, Path]:
    """clips: view -> video path. holds: side view -> separate 6 o'clock hold clip (optional)."""
    holds = holds or {}
    out_dir = Path(out_dir or BIKEFIT_DIR / time.strftime("%Y%m%d-%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for view in VIEWS:
        if view not in clips:
            continue
        log(f"[bikefit] {view}: finding the skeleton in {clips[view]}")
        try:
            tr = extract(clips[view], variant, log=log)
            res = analyse_side(tr, view, crank_mm) if view in SIDE_VIEWS else analyse_frontal(tr, view, crank_mm)
            if view in holds:
                log(f"[bikefit] {view}: 6 o'clock hold clip {holds[view]}")
                htr = extract(holds[view], variant, log=log)
                hres = analyse_side(htr, view, crank_mm)
                res["static"] = hres["static"]
                res["checks"] = [c for c in res["checks"] if not c.startswith("No 6 o'clock hold")]
                res["checks"] += [c for c in hres["checks"] if "hold" in c or "6 o'clock" in c]
                if video:
                    res["files"] = render(htr, hres, out_dir / f"{view}_hold_annotated.mp4")
            if video:
                res["files"] = render(tr, res, out_dir / f"{view}_annotated.mp4") + res.get("files", [])
            results[view] = res
        except Exception as e:  # noqa: BLE001  one bad clip shouldn't lose the others
            log(f"[bikefit] {view}: {e}")
            results[view] = {"error": str(e)}
    (out_dir / "report.json").write_text(json.dumps({v: _clean(r) for v, r in results.items()}, indent=1))
    md = report_md(results)
    (out_dir / "report.md").write_text(md)
    return results, out_dir


# ---------------------------------------------------------------- camera height guidance
ALIGN_TOL = 0.03  # fraction of frame height: the leg's middle within +/- 3% of the centre line


def height_error(pts: np.ndarray, frame_h: int) -> float | None:
    """Where the middle of the rider's leg sits relative to the frame's horizontal centre line, as a
    fraction of frame height: + = below the centre (camera too HIGH), - = above it (camera too LOW).
    With a level camera, the centre line is exactly the lens's height."""
    ys = []
    for s in ("left", "right"):
        hip, ankle = pts[J[s]["hip"]], pts[J[s]["ankle"]]
        if not (np.isnan(hip).any() or np.isnan(ankle).any()):
            ys.append((hip[1] + ankle[1]) / 2)
    if not ys:
        return None
    return float(np.mean(ys) / frame_h - 0.5)


def framing_hint(pts: np.ndarray, size: tuple[int, int]) -> str | None:
    """On-screen hint when the rider isn't fully, comfortably in frame."""
    w, h = size
    body = pts[[0, 11, 12, 23, 24, 27, 28, 29, 30, 31, 32]]
    body = body[~np.isnan(body).any(1)]
    if len(body) < 5:
        return "Get on the bike so your whole body is in view"
    x0, y0 = body.min(0)
    x1, y1 = body.max(0)
    if y0 < 0.03 * h or y1 > 0.97 * h or x0 < 0.02 * w or x1 > 0.98 * w:
        return "Move the camera further back: you're cut off at the edge"
    if (y1 - y0) < 0.45 * h:
        return "Move the camera closer: you're small in the frame"
    return None


_TONES: dict[str, str] = {}


def _tone_file(name: str, freqs: tuple[float, ...], dur: float = 0.14) -> str:
    """A soft sine beep (gentle fade in/out) written once to a temp WAV for afplay."""
    if name in _TONES:
        return _TONES[name]
    import tempfile
    import wave
    rate = 44100
    t = np.arange(int(rate * dur)) / rate
    y = sum(np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs)
    env = np.minimum(1, np.minimum(t, dur - t) / 0.03)  # 30 ms fades: no clicks
    y = (0.22 * env * y * 32767).astype(np.int16)
    path = Path(tempfile.gettempdir()) / f"meerkat_{name}.wav"
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(y.tobytes())
    _TONES[name] = str(path)
    return str(path)


def play_tone(kind: str) -> None:
    """'up' (high: raise the camera), 'down' (low: lower it), 'ok' (soft two-note: aligned)."""
    if sys.platform != "darwin" or "unittest" in sys.modules:
        if "unittest" not in sys.modules:
            print("\a", end="", file=sys.stderr, flush=True)
        return
    import subprocess
    spec = {"up": ((880.0,), 0.12), "down": ((392.0,), 0.16), "ok": ((523.25, 784.0), 0.35)}[kind]
    try:
        subprocess.Popen(["afplay", _tone_file(kind, *spec)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


class HeightGuide:
    """Parking-sensor style cue for the camera height. High beeps = raise the camera, low beeps =
    lower it; the closer you get, the faster they come. In the band, a soft two-note tone every
    1.5 s; held there for `hold` seconds -> aligned (once)."""

    def __init__(self, tol: float = ALIGN_TOL, hold: float = 2.0, player=play_tone, smooth_s: float = 0.4):
        self.tol, self.hold, self.player, self.smooth_s = tol, hold, player, smooth_s
        self.err: float | None = None
        self.next_beep = 0.0
        self.in_band_since: float | None = None
        self.last_t: float | None = None
        self.aligned = False

    def interval(self, err: float) -> float:
        far = min(1.0, (abs(err) - self.tol) / 0.25)
        return 0.18 + 0.9 * far  # 0.18 s right next to the band ... ~1.1 s when far off

    def update(self, err: float | None, t: float) -> str | None:
        """Feed the latest height error; returns the cue played this call ('up'/'down'/'ok') or None."""
        if err is None:  # nobody in view: stay quiet, start over
            self.err, self.in_band_since, self.last_t = None, None, t
            return None
        dt = 0.0 if self.last_t is None else t - self.last_t
        a = 1.0 if self.err is None or self.smooth_s <= 0 else min(1.0, dt / self.smooth_s)
        self.err = err if self.err is None else self.err + a * (err - self.err)
        self.last_t = t
        inside = abs(self.err) <= self.tol
        if inside:
            self.in_band_since = self.in_band_since if self.in_band_since is not None else t
            if not self.aligned and t - self.in_band_since >= self.hold:
                self.aligned = True
        else:
            self.in_band_since = None
        if t < self.next_beep:
            return None
        kind = "ok" if inside else ("down" if self.err > 0 else "up")
        self.next_beep = t + (1.5 if inside else self.interval(self.err))
        self.player(kind)
        return kind

    def advice(self) -> str:
        if self.err is None:
            return "Height: waiting for you to be in view"
        if abs(self.err) <= self.tol:
            return "Height: good - hold it there" if not self.aligned else "Height: aligned"
        return f"{'LOWER' if self.err > 0 else 'RAISE'} the camera (high beeps = raise, low = lower)"


def draw_height_guide(img: np.ndarray, guide: HeightGuide, target_y: float | None) -> None:
    h, w = img.shape[:2]
    band = int(ALIGN_TOL * h)
    ok = guide.err is not None and abs(guide.err) <= guide.tol
    col = HOLD if ok else ACCENT
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h // 2 - band), (w, h // 2 + band), col, -1)
    cv2.addWeighted(overlay, 0.15, img, 0.85, 0, img)
    cv2.line(img, (0, h // 2), (w, h // 2), col, 1, cv2.LINE_AA)
    if target_y is not None:
        y = int(target_y)
        cv2.line(img, (w // 2 - 60, y), (w // 2 + 60, y), WHITE, 3, cv2.LINE_AA)
        cv2.circle(img, (w // 2, y), 8, WHITE, -1, cv2.LINE_AA)
        if not ok:
            cv2.arrowedLine(img, (w // 2, y), (w // 2, h // 2), col, 3, cv2.LINE_AA, tipLength=0.2)
    _label(img, guide.advice(), (16, h - 24), 0.8, col, 2)


# ---------------------------------------------------------------- guided recording
STEPS = {
    "front": "Camera IN FRONT of the bike, on its centre line, ~3 m away, level",
    "left": "Camera on your LEFT, square to the bike (pointing at the bottom bracket), ~3 m away",
    "back": "Camera BEHIND the bike, on its centre line, ~3 m away, level",
    "right": "Camera on your RIGHT, square to the bike (pointing at the bottom bracket), ~3 m away",
}


def record(a, open_capture, show, draw_banner, draw_big, chime, QUIT) -> int:
    """Hands-free capture of each view: SPACE -> countdown -> pedal -> (side views) hold at 6 o'clock."""
    views = [v.strip() for v in a.views.split(",") if v.strip()]
    bad = [v for v in views if v not in VIEWS]
    if bad:
        print(f"Unknown view(s): {', '.join(bad)}. Use: {', '.join(VIEWS)}")
        return 1
    session = BIKEFIT_DIR / (a.session or time.strftime("%Y%m%d-%H%M%S"))
    session.mkdir(parents=True, exist_ok=True)
    a.no_mirror = True  # left and right must stay the rider's left and right
    cap = open_capture(a)
    win = "meerkat bikefit"
    clips = {}
    pose = PoseModel("full") if a.align else None  # live preview: the faster model is plenty
    t_start = time.time()
    try:
        for n, view in enumerate(views, 1):
            hold_s = a.hold if view in SIDE_VIEWS else 0.0
            phase, t_phase, writer, frames, t_fps = "place", time.time(), None, 0, time.time()
            fps_est = 30.0
            last_tick = None
            guide = HeightGuide(hold=a.align_hold) if pose else None
            while True:
                frame = cap.read()
                if frame is None:
                    if cap.is_file:
                        break
                    continue
                now = time.time()
                el = now - t_phase
                view_img = frame.copy()
                if phase == "place":
                    frames += 1
                    if now - t_fps > 1:
                        fps_est, frames, t_fps = frames / (now - t_fps), 0, now
                    lines = [f"Step {n}/{len(views)}: {view.upper()} view", STEPS[view]]
                    if guide:
                        fh, fw = frame.shape[:2]
                        sc = min(1.0, 640 / max(fh, fw))
                        small = cv2.resize(frame, (round(fw * sc), round(fh * sc)), interpolation=cv2.INTER_AREA)
                        r = pose(small, int((now - t_start) * 1000))
                        pts = np.full((33, 2), np.nan)
                        if r is not None:
                            pts = r[:, :2] * (fw, fh)
                            pts[r[:, 2] < 0.5] = np.nan
                        err = height_error(pts, fh)
                        was = guide.aligned
                        guide.update(err, now)
                        draw_height_guide(view_img, guide, None if err is None else (err + 0.5) * fh)
                        hint = framing_hint(pts, (fw, fh))
                        lines.append(hint or "Keep the camera LEVEL; beeps set its height. Starts by itself when aligned.")
                        if guide.aligned and not was and a.auto_start:
                            chime("Hero")
                            phase, t_phase, last_tick = "countdown", now, None
                    else:
                        lines.append("Whole rider and bike in frame. Press SPACE, then get on and pedal.")
                    draw_banner(view_img, lines)
                elif phase == "countdown":
                    left = max(0, math.ceil(a.countdown - el))
                    if left != last_tick and left > 0:
                        chime("Tink")
                        last_tick = left
                    draw_big(view_img, [str(left)])
                    draw_banner(view_img, [f"{view.upper()}: get on and start pedalling steadily"])
                    if el >= a.countdown:
                        chime("Glass")
                        path = session / f"{view}.mp4"
                        h, w = frame.shape[:2]
                        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), round(fps_est), (w, h))
                        if not writer.isOpened():
                            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), round(fps_est), (w, h))
                        clips[view] = path
                        phase, t_phase = "spin", now
                elif phase == "spin":
                    writer.write(frame)
                    draw_banner(view_img, [f"REC {view.upper()}: pedal steadily  {max(0, a.spin - el):.0f} s"])
                    if el >= a.spin:
                        if hold_s:
                            chime("Ping")
                            phase, t_phase = "hold", now
                        else:
                            phase = "done"
                elif phase == "hold":
                    writer.write(frame)
                    draw_banner(view_img, [f"REC {view.upper()}: stop with your {view.upper()} foot at 6 o'clock "
                                           f"and hold still  {max(0, hold_s - el):.0f} s"])
                    if el >= hold_s:
                        phase = "done"
                if phase == "done":
                    writer.release()
                    chime("Hero")
                    print(f"[bikefit] saved {clips[view]}", file=sys.stderr)
                    break
                k = show(win, view_img)
                if k in (QUIT, ord("q"), 27):
                    if writer is not None:
                        writer.release()
                    print("[bikefit] stopped", file=sys.stderr)
                    return 1
                if k == ord(" ") and phase == "place":
                    phase, t_phase, last_tick = "countdown", time.time(), None
                if k == ord("s") and phase == "place":  # skip this view
                    break
    finally:
        cap.release()
        if pose:
            pose.close()
        cv2.destroyAllWindows()
    if not clips:
        return 1
    if a.no_analyse:
        print(f"Recorded to {session}. Analyse with: meerkat bikefit analyse --session {session}")
        return 0
    return _analyse_and_print(clips, {}, session, a)


def session_clips(session: Path) -> tuple[dict, dict]:
    clips = {v: session / f"{v}.mp4" for v in VIEWS if (session / f"{v}.mp4").exists()}
    holds = {v: session / f"{v}_hold.mp4" for v in SIDE_VIEWS if (session / f"{v}_hold.mp4").exists()}
    return clips, holds


def _analyse_and_print(clips, holds, out, a) -> int:
    results, out_dir = analyse(clips, holds, out, a.crank, a.model, video=not a.no_video,
                               log=lambda s: print(s, file=sys.stderr))
    print(report_md(results))
    print(f"Report, annotated videos and stills: {out_dir}", file=sys.stderr)
    return 0 if any("error" not in r for r in results.values()) else 1


def cmd_analyse(a) -> int:
    clips = {v: Path(getattr(a, v)) for v in VIEWS if getattr(a, v)}
    holds = {v: Path(getattr(a, f"{v}_hold")) for v in SIDE_VIEWS if getattr(a, f"{v}_hold")}
    out = Path(a.out) if a.out else None
    if a.session:
        sdir = Path(a.session)
        if not sdir.is_dir():
            sdir = BIKEFIT_DIR / a.session
        sc, sh = session_clips(sdir)
        clips, holds, out = sc | clips, sh | holds, out or sdir
    if not clips:
        print("No clips given. Use --session DIR, or any of --front --left --back --right (video files).")
        return 1
    for p in list(clips.values()) + list(holds.values()):
        if not p.exists():
            print(f"No such file: {p}")
            return 1
    return _analyse_and_print(clips, holds, out, a)
