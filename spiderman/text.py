"""Crisp text on a frame, drawn with Pillow."""
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Helvetica.ttc", "arial.ttf", "DejaVuSans.ttf"]


@lru_cache(maxsize=8)
def _font(size):
    for path in FONTS:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def put(frame, words, x, y, size, centred=False):
    """Draw white text with its top at y, starting at x or centred on it."""
    left, top, right, bottom = _font(size).getbbox(words)
    x = x - (right - left) // 2 if centred else x
    box = np.s_[max(y, 0):y + bottom - top + 2, max(x, 0):x + right - left + 2]
    if frame[box].size == 0:
        return
    picture = Image.fromarray(cv2.cvtColor(frame[box], cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(picture).text((-left, -top), words, font=_font(size), fill="white")
    frame[box] = cv2.cvtColor(np.array(picture), cv2.COLOR_RGB2BGR)
