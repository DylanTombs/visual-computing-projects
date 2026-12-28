"""Usage:
  python -m spiderman look              every half second of the take, and when you pinched  (to fill in the settings)
  python -m spiderman stills 2 5.2 8    finished frames at those seconds of the take  (to check the line-up)
  python -m spiderman video             the finished video
"""
import argparse
import itertools
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import looks
from . import window
from .head import follow
from .settings import load

HERE = Path(__file__).resolve().parent
FOLDER, OUT = HERE / "data", HERE / "out"
FPS, WORKERS = 30, 5
HAND_WIDTH, HEAD_WIDTH = 1280, 960       # smaller copies used for finding hands and following the head
MARGIN, SUBPIXEL = 5, 4


def _narrow(frame, width):
    return cv2.resize(frame, (width, round(frame.shape[0] * width / frame.shape[1])), interpolation=cv2.INTER_AREA)


def hands(take):
    """Per frame (window corners, finger gap) or None. Remembered until the take changes."""
    stat = take.stat()
    stamp, saved = f"{take.resolve()} {stat.st_size} {stat.st_mtime_ns}", OUT / f"{take.stem}_hands.npz"
    if saved.exists():
        old = np.load(saved)
        if str(old["stamp"]) == stamp:
            return [None if np.isnan(g) else (c, float(g)) for c, g in zip(old["corners"], old["gaps"])]
    print("Finding your hands…")
    from .hands import HandTracker
    tracker, seen = HandTracker(), []
    try:
        for i, f in enumerate(window.frames(take, FPS)):
            found = window.measure(tracker.detect(np.ascontiguousarray(_narrow(f, HAND_WIDTH)[..., ::-1]), round(i * 1000 / FPS)))
            seen.append(found and (found[0] * f.shape[1] / HAND_WIDTH, found[1]))
    finally:
        tracker.close()
    saved.parent.mkdir(parents=True, exist_ok=True)
    np.savez(saved, stamp=stamp, corners=[s[0] if s else np.zeros((4, 2)) for s in seen], gaps=[s[1] if s else np.nan for s in seen])
    return seen


class Edit:
    def __init__(self, settings):
        self.s = settings
        self.size = window.info(settings.take)[:2]
        self.plan = window.plan(hands(settings.take), FPS)
        greys = [cv2.cvtColor(_narrow(f, HEAD_WIDTH), cv2.COLOR_BGR2GRAY) for f in window.frames(settings.take, FPS)]
        small, clear = HEAD_WIDTH / self.size[0], round(settings.clear_face_at * FPS)
        if clear >= len(greys):
            raise SystemExit("settings: clear_face_at is after the end of the take")
        moves, self.tracked = follow(greys, clear, np.array(settings.your_face) * small, np.array(settings.your_head) * small)
        self.head = moves / [small, small, 1, 1]
        self.character = looks.Character(cv2.imread(str(settings.character), cv2.IMREAD_UNCHANGED), cv2.imread(str(settings.background)), settings, self.size)

    def frame(self, i, real):
        """One finished frame."""
        opened = self.plan.open[i]
        if opened <= .01:
            return real
        corners = self.plan.corners[i]
        middle = (corners + corners[::-1]) / 2
        quad = middle + (corners - middle) * opened
        x0, y0 = np.maximum(quad.min(0).astype(int) - MARGIN + 1, 0)
        x1, y1 = np.minimum(quad.max(0).astype(int) + MARGIN, self.size)
        if min(x1 - x0, y1 - y0) < 3:
            return real
        box, local, shape = np.s_[y0:y1, x0:x1], quad - (x0, y0), (y1 - y0, x1 - x0)
        inside = self.character.draw(i, i / FPS, self.head[i], box) if self.plan.scene[i] >= self.s.reveal_pinch else looks.lens(real, i / FPS, box)
        inner = window.mask(local, 1., shape)[..., None]
        picture = real[box] * (1 - inner) + inside * inner
        if self.s.outline:
            line = cv2.polylines(np.zeros(shape, np.uint8), [np.int32(np.round(local * (1 << SUBPIXEL)))], True, 255, 3, cv2.LINE_AA, SUBPIXEL)
            line = line[..., None] / 255 * .9
            picture = picture * (1 - line) + 255 * line
        out = real.copy()
        out[box] = np.uint8(np.clip(picture, 0, 255))
        return out

    def frames(self):
        """Finished frames in order, a few at a time so a long take doesn't fill the memory."""
        first, last = round(self.s.start * FPS), round(self.s.end * FPS)
        clip = itertools.islice(enumerate(window.frames(self.s.take, FPS)), first, last)
        with ThreadPoolExecutor(WORKERS) as pool:
            while batch := list(itertools.islice(clip, WORKERS * 2)):
                yield from pool.map(lambda pair: self.frame(*pair), batch)


def video(edit, out):
    w, h = edit.size
    encoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
         "-ss", str(edit.s.start), "-i", str(edit.s.take), "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-preset", "fast", "-crf", "15",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    try:
        for frame in edit.frames():
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
    except BrokenPipeError:
        pass                                                    # ffmpeg has printed why; the exit code below reports it
    if encoder.wait():
        raise SystemExit("ffmpeg couldn't write the video (see its message above).")


def sheet(pictures, columns, width):
    small = [_narrow(p, width) for p in pictures]
    small += [np.zeros_like(small[0])] * (-len(small) % columns)
    return np.vstack([np.hstack(small[i:i + columns]) for i in range(0, len(small), columns)])


def look(take, out):
    scene = window.plan(hands(take), FPS).scene
    print("pinches:", ", ".join(f"{n}: {i / FPS:.2f} s" for n, i in enumerate(np.flatnonzero(np.diff(scene)) + 1, 1)) or "none found")
    every = [cv2.putText(f.copy(), f"{i / FPS:.1f}", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 8) for i, f in enumerate(window.frames(take, FPS)) if i % 15 == 0]
    cv2.imwrite(str(out), sheet(every, 5, 480))


def main(args):
    parser = argparse.ArgumentParser(prog="python -m spiderman", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["look", "stills", "video"])
    parser.add_argument("seconds", nargs="*", type=float, help="for stills")
    parser.add_argument("--settings", type=Path, default=HERE / "settings.json")
    parser.add_argument("--folder", type=Path, default=FOLDER, help="where the take and pictures are")
    parser.add_argument("-o", "--out", type=Path)
    a = parser.parse_args(args)
    out = a.out or OUT / {"look": "look.png", "stills": "stills.png", "video": "video.mp4"}[a.step]
    settings = load(a.settings, a.folder, ("take",)) if a.step == "look" else load(a.settings, a.folder)
    if out.resolve() in {p.resolve() for p in (settings.take, settings.character, settings.background)}:
        raise SystemExit("The output would overwrite one of your files; choose another name with -o.")
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.step == "look":
        look(settings.take, out)
    else:
        edit = Edit(settings)
        kept = edit.tracked[round(settings.start * FPS):round(settings.end * FPS)]
        print(f"head followed in {kept.mean():.0%} of frames")
        if a.step == "video":
            video(edit, out)
        else:
            wanted = {round(s * FPS) for s in a.seconds or [settings.clear_face_at]}
            done = [edit.frame(i, f) for i, f in enumerate(window.frames(settings.take, FPS)) if i in wanted]
            if not done:
                raise SystemExit("Those seconds are after the end of the take.")
            cv2.imwrite(str(out), sheet(done, min(2, len(done)), 960))
    print("saved", out)
