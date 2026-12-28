"""python -m spiderman cutout: picture.png -> character.png (transparent) + background.png (nobody in it).

The outlines and repairs below were drawn by hand for ONE picture: Spider-Man, hands up, in front of the skyline.
For another picture, make those two files any way you like (see README.md); nothing else needs this script.
"""
import cv2
import numpy as np

from .edit import FOLDER

W, H = 1280, 720
DRAWN_AT = 1100                          # the outlines were drawn on a copy this wide
MAYBE = [(415, 160), (610, 160), (615, 400), (700, 430), (800, 445), (890, 440), (885, 330), (790, 330), (760, 170), (870, 145), (985, 200),
         (1000, 320), (1030, 460), (1025, 540), (960, 590), (760, 600), (740, 619), (160, 619), (50, 619), (55, 480), (65, 380), (195, 295),
         (240, 295), (262, 430), (275, 470), (175, 500), (170, 600), (330, 470), (450, 430)]
SURELY = [[(515, 180), (575, 220), (585, 320), (550, 410), (580, 440), (700, 470), (690, 610), (260, 610), (330, 510), (460, 440), (480, 410),
           (445, 320), (455, 220)],
          [(740, 480), (900, 450), (1000, 450), (1000, 520), (930, 560), (760, 560)],
          [(920, 330), (970, 320), (995, 430), (920, 410)]]
HEAD = (600, 345), (92, 140)
BORROW = [s * d for d in (235, 330, 430, 560, 700, 850) for s in (1, -1)]


def _between(x, a, b):
    return np.clip((x - a) / (b - a), 0, 1)


def person(picture):
    """1 where the character is, 0 elsewhere."""
    marks = np.full((H, W), cv2.GC_BGD, np.uint8)
    for outline, kind in [(MAYBE, cv2.GC_PR_FGD), *((s, cv2.GC_FGD) for s in SURELY)]:
        cv2.fillPoly(marks, [np.int32(np.array(outline) * W / DRAWN_AT)], kind)
    cv2.grabCut(picture, marks, None, np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK)
    found = np.isin(marks, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(found)
    found = np.isin(labels, [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] > 1500]).astype(np.uint8)
    outside = 1 - found
    cv2.floodFill(outside, np.zeros((H + 2, W + 2), np.uint8), (0, 0), 2)            # what is left at 1 is a hole, such as the eyes
    head = cv2.ellipse(np.zeros((H, W), np.uint8), *HEAD, 0, 0, 360, 1, -1)
    return cv2.morphologyEx(((found > 0) | (outside == 1) | (head > 0)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5)))


def empty_city(picture, who):
    """Fill the space behind the character with skyline from the same height elsewhere, then tidy the sky and the tower."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    hole = cv2.dilate(who, np.ones((21, 21)))
    left, city = hole.copy(), picture.copy()
    for dx in BORROW:
        move = np.float32([[1, 0, dx], [0, 1, 0]])
        use = (left > 0) & (cv2.warpAffine(1 - hole, move, (W, H)) > 0)
        city[use] = cv2.warpAffine(picture, move, (W, H))[use]
        left[use] = 0
    city = cv2.inpaint(city, left, 5, cv2.INPAINT_TELEA)
    sky = cv2.GaussianBlur(city, (0, 0), 45, sigmaY=6).astype(np.float32)
    near = cv2.GaussianBlur(cv2.dilate(hole, np.ones((1, 121))).astype(np.float32), (0, 0), 25) * _between(330 - y, 0, 50) * _between(800 - x, 0, 20)
    # right of the tower: rebuild the sky from the clean sky either side of it, down to the rooftops
    city = city.astype(np.float32)
    a, b = (cv2.blur(city[:, p:q].mean(1, keepdims=True), (1, 41)) for p, q in ((790, 845), (1135, 1172)))
    across = _between(x, 845, 1150)[..., None]
    right = _between(x - 924 - np.maximum((250 - y) * .25, 0), 0, 5) * _between(1172 - x, 0, 12) * _between(372 - y, 0, 45)
    for new, amount in ((a * (1 - across) + b * across, right[..., None]), (sky, near[..., None])):
        city = city * (1 - amount) + new * amount
    city = np.uint8(np.clip(city, 0, 255))
    city[185:330, 888:918] = city[185:330, 858:888][:, ::-1].copy()                  # the tower's right side was behind a hand: mirror the left
    return cv2.GaussianBlur(city, (0, 0), 2.4)


def main():
    full = cv2.imread(str(FOLDER / "picture.png"))
    if full is None:
        raise SystemExit(f"Missing {FOLDER / 'picture.png'}")
    picture = cv2.resize(full, (W, H), interpolation=cv2.INTER_AREA)
    who = person(picture)
    alpha = cv2.GaussianBlur(cv2.erode(who, np.ones((3, 3))).astype(np.float32), (0, 0), 1.1)
    # leave the arms and hands out: yours are the ones holding the window
    h, w = full.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32) * W / w
    arms = np.maximum(_between(x, 1030, 1050) * _between(-y, -575, -555), (x > 880) & (y < 500)) + _between(-x, -310, -300)
    alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR) * (1 - np.clip(arms, 0, 1))
    cv2.imwrite(str(FOLDER / "character.png"), np.dstack([full, np.uint8(np.round(alpha * 255))]))
    cv2.imwrite(str(FOLDER / "background.png"), empty_city(picture, who))
    print("saved character.png and background.png in", FOLDER)

