"""The window between your hands: where its corners are, when it opens, and how many times you have pinched it shut."""
from dataclasses import dataclass

import cv2
import numpy as np

THUMB, INDEX, WRIST, KNUCKLE = 4, 8, 0, 9
PINCH, RELEASE = 0.30, 0.50      # thumb to index gap, in palm lengths
PINCH_HOLD = 0.08                # seconds both hands must be shut
BRIDGE = 0.25                    # seconds of lost tracking to fill in
STEADY, EASE = 0.035, 0.045      # seconds of smoothing: corners, opening
SUBPIXEL = 4                     # bits


def lens_corners(hands) -> np.ndarray | None:
    """Raw (4, 2) corners from both hands' index + thumb tips, or None without two hands."""
    if len(hands) < 2:
        return None
    a, b = sorted(hands[:2], key=lambda h: h.px[0][0])
    return np.array([a.px[INDEX], b.px[INDEX], b.px[THUMB], a.px[THUMB]], np.float32)


@dataclass(frozen=True)
class Plan:
    corners: np.ndarray          # (frames, 4, 2)
    open: np.ndarray             # (frames,) 0..1
    scene: np.ndarray            # (frames,) number of pinches so far


# ---------------------------------------------------------------- hands

def measure(hands):
    """(corners, gap of the more open hand), or None without two hands."""
    corners = lens_corners(hands)
    if corners is None:
        return None
    gaps = [np.linalg.norm(h.px[INDEX] - h.px[THUMB]) / max(np.linalg.norm(h.px[KNUCKLE] - h.px[WRIST]), 1e-6) for h in hands[:2]]
    return corners, float(max(gaps))


class Pinch:
    """Counts pinches frame by frame. Lost hands keep their last state."""

    def __init__(self, fps):
        self.need, self.held, self.shut, self.count = max(2, round(PINCH_HOLD * fps)), 0, False, 0

    def __call__(self, gap):
        if gap is not None:
            self.held = self.held + 1 if gap < PINCH else 0
            if not self.shut and self.held >= self.need:
                self.shut, self.count = True, self.count + 1
            elif self.shut and gap > RELEASE:
                self.shut = False
        return self.shut, self.count


def pinches(gaps, fps):
    """Per frame: are both hands shut, and how many pinches so far."""
    step = Pinch(fps)
    states = [step(gap) for gap in gaps]
    return [s for s, _ in states], [n for _, n in states]


def smooth(values, sigma):
    radius = max(1, int(np.ceil(sigma * 3)))
    kernel = np.exp(-.5 * (np.arange(-radius, radius + 1) / max(sigma, 1e-3)) ** 2)
    padded = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
    return np.stack([np.convolve(c, kernel / kernel.sum(), "valid") for c in padded.T], axis=1)


def _near(seen, reach):
    """True where hands were seen both shortly before and shortly after."""
    at = np.flatnonzero(seen)
    i = np.arange(len(seen))
    after = np.searchsorted(at, i)
    before = np.searchsorted(at, i, side="right") - 1
    inside = (before >= 0) & (after < len(at))
    gap = at[np.clip(after, 0, len(at) - 1)] - at[np.clip(before, 0, len(at) - 1)]
    return seen | (inside & (gap <= reach + 1))


def plan(seen, fps):
    """The whole clip is known, so smoothing looks both ways and adds no lag."""
    n = len(seen)
    tracked = np.array([s is not None for s in seen], bool)
    if not tracked.any():
        return Plan(np.zeros((n, 4, 2)), np.zeros(n), np.zeros(n, int))
    shut, scene = pinches([s and s[1] for s in seen], fps)
    at = np.flatnonzero(tracked)
    known = np.array([seen[i][0].ravel() for i in at])
    filled = np.stack([np.interp(np.arange(n), at, c) for c in known.T], axis=1)
    wanted = (_near(tracked, BRIDGE * fps) & ~np.array(shut)).astype(float)
    opened = smooth(wanted[:, None], EASE * fps)[:, 0]
    opened = np.where(shut, 0, opened)                          # nothing left over when the scene changes
    return Plan(smooth(filled, STEADY * fps).reshape(n, 4, 2), opened, np.array(scene))


# ---------------------------------------------------------------- picture

def mask(corners, opened, shape):
    """Soft-edged window, 0..1. A ribbon held at the fingertips: it closes to a line between the hands, and can twist."""
    out = np.zeros(shape, np.uint8)
    if opened > .01:
        middle = (corners + corners[::-1]) / 2                  # each index finger's partner is its own thumb
        quad = middle + (corners - middle) * opened
        cv2.fillPoly(out, [np.round(quad * (1 << SUBPIXEL)).astype(np.int32)], 255, cv2.LINE_AA, SUBPIXEL)
    return out.astype(np.float32) / 255


# ---------------------------------------------------------------- files

def info(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise SystemExit(f"Couldn't open {path}")
        w, h, fps, count = (cap.get(p) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if not (w and h and fps):
        raise SystemExit(f"Couldn't open {path}: no video in it")
    return int(w), int(h), fps, count / fps


def frames(path, fps):
    """The clip's frames at another (same or slower) rate, picked by time."""
    cap = cv2.VideoCapture(str(path))
    step = cap.get(cv2.CAP_PROP_FPS) / fps
    try:
        index, wanted = 0, 0
        while cap.grab():
            if index == round(wanted * step):
                ok, frame = cap.retrieve()
                if not ok:
                    return
                yield frame
                wanted += 1
            index += 1
    finally:
        cap.release()
