"""`python -m spiderman film`: film with an iPhone (or any camera) while the Mac shows the lens live.

The saved clip is the clean camera picture; the lens is only on screen. Click Record / End recording or press space,
as many takes as you like. C switches camera, R goes back to the first effect, Q or closing the window turns the camera off.
"""
import argparse
import re
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .camera import HELP, FrameGrabber
from .looks import COLOURS
from .smooth import OneEuro
from .text import put
from .window import Pinch, mask, measure

WINDOW = "Film"
VIEW_W, VIEW_H, BAR = 1280, 720, 84
CAMERA_SIZE, FPS = (1920, 1080), 30
BITRATE = "40M"
SHRINK = 2                           # hands are found on a smaller copy, which is much faster
BUTTON = (VIEW_W // 2 - 160, VIEW_H + 12, 320, BAR - 24)            # x, y, width, height
RED, GREY, BACK = (40, 40, 215), (62, 62, 62), (22, 22, 22)
QUIT = {ord("q"), 27}


def cameras():
    """Camera names in OpenCV's order (sorted by unique ID on macOS)."""
    found = subprocess.run(["system_profiler", "SPCameraDataType"], capture_output=True, text=True).stdout
    names = re.findall(r"^    (\S.*):$", found, re.M)
    ids = re.findall(r"Unique ID: (\S+)", found)
    return [name for _, name in sorted(zip(ids, names))]


def choose(names):
    return next((i for i, name in enumerate(names) if "iphone" in name.lower() and "desk" not in name.lower()), 0)


def acid(frame, seconds):
    """The lens's climbing colour bands."""
    h, w = frame.shape[:2]
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    near = cv2.GaussianBlur(grey, (0, 0), 1.6)
    around = cv2.resize(cv2.GaussianBlur(cv2.resize(grey, (w // 4, h // 4)), (0, 0), 10), (w, h))
    level = np.clip(.5 + (near - around) * 1.7 + (around - .42) * .7, 0, 1) * 5.5
    steep = cv2.magnitude(cv2.Sobel(level, cv2.CV_32F, 1, 0), cv2.Sobel(level, cv2.CV_32F, 0, 1)) / 8
    out = COLOURS[(level - seconds * .8 + 600).astype(int) % len(COLOURS)]
    return out * (1 - .94 * np.clip((steep - .28) / .27, 0, 1))[..., None]


class Recorder:
    """Writes the newest camera frame at a steady rate on its own thread, so a slow preview never drops frames."""

    def __init__(self, grabber, path, flip=True):
        self.path, self.started = path, time.perf_counter()
        self._grabber, self._flip, self._on, self.failed = grabber, flip, True, None
        self._thread = threading.Thread(target=self._write, daemon=True)
        self._thread.start()

    def _write(self):
        encoder, count, seq, frame = None, 0, 0, None
        try:
            while self._on:
                seq, frame = self._grabber.next(0)
                if encoder is None:
                    h, w = frame.shape[:2]
                    encoder = subprocess.Popen(
                        ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                         "-c:v", "h264_videotoolbox", "-b:v", BITRATE, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)],
                        stdin=subprocess.PIPE)
                    self.started = time.perf_counter()
                encoder.stdin.write((cv2.flip(frame, 1) if self._flip else frame).tobytes())
                count += 1
                time.sleep(max(0, self.started + count / FPS - time.perf_counter()))
        except (RuntimeError, OSError) as err:
            self.failed = str(err)
        finally:
            if encoder is not None:
                encoder.stdin.close()
                if encoder.wait():
                    self.failed = self.failed or "ffmpeg couldn't write the video"

    def seconds(self):
        return time.perf_counter() - self.started

    def stop(self):
        self._on = False
        self._thread.join()


class Lens:
    """Live preview: colour bands in the window, then the picture after a pinch."""

    def __init__(self, picture):
        from .hands import HandTracker
        self._hands, self.picture = HandTracker(), picture
        self._began = time.perf_counter()
        self.reset()

    def reset(self):
        self._pinch, self._smooth, self._corners, self._lost = Pinch(FPS), OneEuro(2.0, .02), None, 99

    def __call__(self, view, dt):
        now = time.perf_counter() - self._began
        small = cv2.resize(view, None, fx=1 / SHRINK, fy=1 / SHRINK, interpolation=cv2.INTER_AREA)
        seen = measure(self._hands.detect(np.ascontiguousarray(small[..., ::-1]), int(now * 1000)))
        shut, count = self._pinch(seen and seen[1])
        self._lost = 0 if seen else self._lost + 1
        if seen:
            self._corners = self._smooth(seen[0] * SHRINK, dt)
        if self._corners is None or shut or self._lost > 6:
            return view
        x0, y0 = np.maximum(self._corners.min(axis=0).astype(int) - 2, 0)
        x1, y1 = np.minimum(self._corners.max(axis=0).astype(int) + 3, view.shape[1::-1])
        if x1 <= x0 or y1 <= y0:
            return view
        box = np.s_[y0:y1, x0:x1]                               # only the part around the window needs any work
        if count and self.picture is not None:
            inside = self.picture[box]
        else:
            half = acid(cv2.resize(small, None, fx=SHRINK / 2, fy=SHRINK / 2), now).astype(np.uint8)
            inside = cv2.resize(half, view.shape[1::-1], interpolation=cv2.INTER_LINEAR)[box]
        m = mask(self._corners - (x0, y0), 1.0, (y1 - y0, x1 - x0))
        out = view.copy()
        out[box] = cv2.blendLinear(inside, view[box], m, 1 - m)
        cv2.polylines(out, [np.round(self._corners * 16).astype(np.int32)], True, (255, 255, 255), 2, cv2.LINE_AA, 4)
        return out

    def close(self):
        self._hands.close()


def screen(view, seconds, note):
    """The picture with the button under it."""
    out = np.full((VIEW_H + BAR, VIEW_W, 3), BACK, np.uint8)
    out[:VIEW_H] = view
    x, y, w, h = BUTTON
    cv2.rectangle(out, (x, y), (x + w, y + h), GREY if seconds is None else RED, -1)
    put(out, "Record" if seconds is None else f"End recording  {int(seconds // 60)}:{int(seconds % 60):02d}", VIEW_W // 2, y + 17, 24, centred=True)
    put(out, note, 24, VIEW_H + 34, 15)
    return out


def on_button(x, y):
    left, top, w, h = BUTTON
    return left <= x <= left + w and top <= y <= top + h


def fit(frame):
    """Fill the 16:9 preview, cropping if the camera has another shape."""
    h, w = frame.shape[:2]
    k = max(VIEW_W / w, VIEW_H / h)
    big = cv2.resize(frame, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    y, x = (big.shape[0] - VIEW_H) // 2, (big.shape[1] - VIEW_W) // 2
    return big[y:y + VIEW_H, x:x + VIEW_W]


def open_source(index):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(HELP)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
    cap.set(cv2.CAP_PROP_FPS, FPS)
    return cap, FrameGrabber(cap)


def next_path(folder):
    n = 1
    while (folder / f"take_{n}.mp4").exists():
        n += 1
    return folder / f"take_{n}.mp4"


def film(folder, picture, index, names):
    clicks, take, note = [], None, names[index] if index < len(names) else "camera"
    cap, grabber = open_source(index)
    lens = Lens(picture)
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WINDOW, VIEW_W, VIEW_H + BAR)
        cv2.setMouseCallback(WINDOW, lambda e, x, y, *_: clicks.append(1) if e == cv2.EVENT_LBUTTONDOWN and on_button(x, y) else None)
        seq, last = 0, time.perf_counter()
        while True:
            seq, frame = grabber.next(seq, timeout=10)
            now = time.perf_counter()
            view = lens(fit(cv2.flip(frame, 1)), now - last)
            last = now
            cv2.imshow(WINDOW, screen(view, take and take.seconds(), f"{note}   {frame.shape[1]}x{frame.shape[0]}"))
            key = cv2.waitKey(1) & 0xFF
            if key in QUIT or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return
            if key == ord("r"):
                lens.reset()
            if clicks or key == ord(" "):
                clicks.clear()
                if take is None:
                    lens.reset()
                    take = Recorder(grabber, next_path(folder))
                else:
                    take.stop()
                    note = f"Problem: {take.failed}" if take.failed else f"Saved {take.path.name}"
                    print(note, flush=True)
                    take = None
            elif key == ord("c") and take is None and len(names) > 1:
                grabber.stop()
                cap.release()
                index = (index + 1) % len(names)
                cap, grabber = open_source(index)
                note, seq = names[index], 0
    except RuntimeError as err:
        raise SystemExit(f"{HELP} ({err})")
    finally:
        if take is not None:
            take.stop()
            print(f"Problem: {take.failed}" if take.failed else f"Saved {take.path.name}", flush=True)
        grabber.stop()
        cap.release()
        lens.close()
        cv2.destroyAllWindows()


def main(args):
    parser = argparse.ArgumentParser(prog="python -m spiderman film", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--picture", type=Path, help="what the window shows after a pinch")
    parser.add_argument("--folder", type=Path, default=Path.home() / "Downloads")
    a = parser.parse_args(args)
    picture = None
    if a.picture:
        picture = cv2.imread(str(a.picture))
        if picture is None:
            raise SystemExit(f"Couldn't open {a.picture}")
        picture = fit(picture)
    names = cameras()
    film(a.folder, picture, choose(names), names)
