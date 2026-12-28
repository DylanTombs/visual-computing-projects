"""Follow your head through the take, so the mask moves, tilts and grows with it."""
import cv2
import numpy as np

from .window import smooth

LK = dict(winSize=(31, 31), maxLevel=4)
RETURN_ERROR = 1.5               # px a point may miss by when it is followed there and back
MIN_POINTS, SOLID = 25, 60       # points needed to try a fit, points needed to trust it
STEADY = 1.8                     # frames of smoothing
STILL = np.float64([[1, 0, 0], [0, 1, 0]])


def _points(grey, face, moved):
    x, y, half_w, half_h = np.round(face).astype(int).tolist()
    outline = cv2.ellipse2Poly((x, y), (half_w, half_h), 0, 0, 360, 10).astype(np.float32)
    area = cv2.fillPoly(np.zeros_like(grey), [np.int32(cv2.transform(outline[:, None], moved))], 255)
    points = cv2.goodFeaturesToTrack(grey, 250, .01, 5, mask=area)
    return np.zeros((0, 1, 2), np.float32) if points is None else points


def _match(a, b, points, guess):
    """The move, turn and zoom from picture a to picture b, or None if too few points agree."""
    if len(points) < MIN_POINTS:
        return None
    there, found, _ = cv2.calcOpticalFlowPyrLK(a, b, points, guess.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
    back, _, _ = cv2.calcOpticalFlowPyrLK(b, a, there, None, **LK)
    ok = (found[:, 0] > 0) & (np.linalg.norm((back - points)[:, 0], axis=1) < RETURN_ERROR)
    if ok.sum() <= MIN_POINTS:
        return None
    move, agree = cv2.estimateAffinePartial2D(points[ok], there[ok], ransacReprojThreshold=3)
    return move if move is not None and agree.sum() > SOLID else None


def _chain(first, then):
    return (np.vstack([then, [0, 0, 1]]) @ np.vstack([first, [0, 0, 1]]))[:2]


def _follow(greys, order, face):
    """(frame, move since the first frame of `order`) for each frame where the head was found.

    Always measured straight from that first clear frame if possible, so errors can't add up. When the head has turned
    too far for that, it is measured from a more recent frame until the clear one works again.
    """
    clear = key = last = order[0]
    base = last_move = STILL
    first = recent = _points(greys[clear], face, STILL)

    def since(start, points, start_move, i):
        expected = _chain(cv2.invertAffineTransform(start_move), last_move)
        move = _match(greys[start], greys[i], points, cv2.transform(points, expected).astype(np.float32))
        return None if move is None else _chain(start_move, move)

    for i in order:
        move = since(clear, first, STILL, i)
        if move is not None:
            key = clear
        else:
            if key != clear:
                move = since(key, recent, base, i)
            if move is None and last != key and abs(i - last) <= 2:
                key, base = last, last_move
                recent = _points(greys[key], face, base)
                move = since(key, recent, base, i)
        if move is not None:
            last, last_move = i, move
            yield i, move


def follow(greys, clear, face, centre):
    """Per frame: centre's move in x and y, zoom, turn (radians). Also which frames were really tracked."""
    n, centre = len(greys), np.asarray(centre, float)
    out = np.full((n, 4), np.nan)
    for order in (range(clear, n), range(clear, -1, -1)):
        for i, move in _follow(greys, order, face):
            out[i] = [*(move @ [*centre, 1] - centre), np.hypot(move[0, 0], move[1, 0]), np.arctan2(move[1, 0], move[0, 0])]
    seen = ~np.isnan(out[:, 0])
    if not seen.any():
        raise SystemExit("Couldn't follow your head: check clear_face_at and your_face in the settings.")
    filled = np.stack([np.interp(np.arange(n), np.flatnonzero(seen), c[seen]) for c in out.T], axis=1)
    return smooth(filled, STEADY), seen
