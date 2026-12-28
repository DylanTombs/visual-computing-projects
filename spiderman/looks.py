"""What the window shows: the colour lens, then the character in front of their own background."""
import cv2
import numpy as np

COLOURS = np.array([(184, 26, 255), (20, 102, 255), (26, 224, 255), (89, 242, 51), (255, 209, 20), (255, 51, 71)], np.float32)
BREATH_SECONDS, BREATH = 3.8, 2          # shoulders rise and fall by this many character pixels
FOLLOW_BODY, FOLLOW_FAR = .6, .15        # how much of your head's sway the shoulders and the background take
GRAIN = 2


def _ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def lens(frame, seconds, box):
    """Bands of flat colour by brightness, black lines where it changes sharply, a little grain."""
    h, w = frame.shape[:2]
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    near = cv2.GaussianBlur(grey, (0, 0), 2.4)
    around = cv2.resize(cv2.GaussianBlur(cv2.resize(grey, (480, 270), interpolation=cv2.INTER_AREA), (0, 0), 15), (w, h))
    level = np.clip(.5 + (near - around) * 1.7 + (around - .42) * .7, 0, 1) * 5.5
    slope = cv2.magnitude(cv2.Sobel(level, cv2.CV_32F, 1, 0), cv2.Sobel(level, cv2.CV_32F, 0, 1))[box] / 12 * 2.25
    level = (level + .18 * np.sin(np.arange(w, dtype=np.float32) / w * 7 + seconds) - seconds * .8 + 600)[box]
    band = level.astype(int)
    soft = np.clip(slope, .03, .5)
    mix = _ease((level - band - 1 + soft) / soft)[..., None]
    line = _ease((slope - .28) / .27)
    grain = np.random.default_rng(int(seconds * 24)).uniform(.92, 1.08, (h // 3 + 1, w // 3 + 1))
    grain = np.repeat(np.repeat(grain, 3, 0), 3, 1)[:h, :w][box]
    return (COLOURS[band % 6] * (1 - mix) + COLOURS[(band + 1) % 6] * mix) * (grain * (1 - .94 * line))[..., None]


class Character:
    """A still cut-out brought to life: the head follows yours, the shoulders follow less and breathe, the background barely moves."""

    def __init__(self, cutout, background, settings, size):
        if cutout is None or cutout.ndim != 3 or cutout.shape[2] != 4:
            raise SystemExit("The character has to be a PNG with a transparent background.")
        if background is None:
            raise SystemExit("Couldn't read the background picture.")
        alpha = cutout[..., 3:].astype(np.float32)
        self.cutout = np.dstack([cutout[..., :3] * (alpha / 255), alpha]).astype(np.float32)
        self.background = cv2.resize(background, size, interpolation=cv2.INTER_CUBIC).astype(np.float32)
        self.s = settings

    def _where(self, x, y, head, seconds):
        """Which character pixel lands on each window pixel."""
        dx, dy, zoom, turn = head
        (ax, ay), (tx, ty) = self.s.your_head, self.s.their_head
        c, s = np.cos(-turn) / (zoom * self.s.size), np.sin(-turn) / (zoom * self.s.size)
        u, v = x - ax - dx, y - ay - dy
        head_x, head_y = c * u - s * v + tx, s * u + c * v + ty
        scale = self.s.size * (1 + (zoom - 1) * FOLLOW_BODY)
        breath = BREATH * np.sin(seconds * 2 * np.pi / BREATH_SECONDS)
        body_x, body_y = (x - ax - dx * FOLLOW_BODY) / scale + tx, (y - ay - dy * FOLLOW_BODY - breath) / scale + ty
        top, bottom = self.s.their_neck
        w = _ease((bottom - head_y) / (bottom - top))                    # 1 on the head, 0 on the shoulders
        return (head_x * w + body_x * (1 - w)).astype(np.float32), (head_y * w + body_y * (1 - w)).astype(np.float32)

    def draw(self, index, seconds, head, box):
        (y0, y1), (x0, x1) = ((b.start, b.stop) for b in box)
        h, w = self.background.shape[:2]
        shift = np.float32([[1.03, 0, -round(w * .015) + head[0] * FOLLOW_FAR - x0], [0, 1.03, -round(h * .015) + head[1] * FOLLOW_FAR - y0]])
        far = cv2.warpAffine(self.background, shift, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        y, x = (g.astype(np.float32) for g in np.mgrid[y0:y1, x0:x1])
        person = cv2.remap(self.cutout, *self._where(x, y, head, seconds), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        alpha = np.clip(person[..., 3:] / 255, 0, 1)
        return far * (1 - alpha) + person[..., :3] + np.random.default_rng(index).normal(0, GRAIN, (y1 - y0, x1 - x0, 1))
