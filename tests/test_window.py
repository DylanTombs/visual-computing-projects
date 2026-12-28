import cv2
import numpy as np
import pytest

from spiderman import window as W
from spiderman.hands import Hand

FPS = 24
SQUARE = np.array([[20, 20], [80, 20], [80, 80], [20, 80]], np.float32)


def hand(x, gap):
    """A hand 100 px tall whose thumb and index tips are `gap` px apart."""
    px = np.zeros((21, 2), np.float32) + (x, 200)
    px[9] = (x, 100)
    px[8], px[4] = (x, 100 - gap / 2), (x, 100 + gap / 2)
    return Hand("Right", 1.0, px, np.zeros(21), np.zeros((21, 3)))


def test_corners_go_round_the_window_whichever_hand_is_first():
    a, b = hand(50, 80), hand(300, 80)
    corners, _ = W.measure([b, a])
    assert corners.tolist() == [[50, 60], [300, 60], [300, 140], [50, 140]]
    assert W.measure([a]) is None


def test_widest_gap_decides_so_one_closed_hand_is_not_a_pinch():
    assert W.measure([hand(50, 10), hand(300, 80)])[1] == pytest.approx(.8)


def test_pinch_moves_on_once_and_shuts_the_window():
    gaps = [.8] * 10 + [.1] * 8 + [.8] * 10
    shut, scene = W.pinches(gaps, FPS)
    assert scene[0] == 0 and scene[-1] == 1 and max(scene) == 1
    assert shut[14] and not shut[5] and not shut[-1]


def test_a_flicker_or_a_half_open_wobble_does_not_count_twice():
    assert W.pinches([.8] * 5 + [.1] + [.8] * 5, FPS)[1][-1] == 0
    assert W.pinches([.8] * 5 + [.1] * 5 + [.4] * 3 + [.1] * 5 + [.8] * 5, FPS)[1][-1] == 1


def test_hands_lost_while_touching_stay_pinched():
    shut, scene = W.pinches([.8] * 5 + [.1] * 5 + [None] * 20 + [.8] * 5, FPS)
    assert all(shut[8:28]) and scene[-1] == 1


def test_short_tracking_gap_is_bridged_but_a_long_one_closes_the_window():
    seen = [(SQUARE, .8)] * 20
    short = [None if i in (9, 10) else s for i, s in enumerate(seen)]
    assert W.plan(short, FPS).open.min() > .95
    long = seen + [None] * 40 + seen
    assert W.plan(long, FPS).open[40] < .01


def test_no_hands_at_all_leaves_the_clip_alone():
    p = W.plan([None] * 10, FPS)
    assert p.open.max() == 0 and p.scene.max() == 0


def test_mask_covers_the_window_only():
    m = W.mask(SQUARE, 1.0, (100, 100))
    assert m[50, 50] == 1 and m[5, 5] == 0
    assert W.mask(SQUARE, 0.0, (100, 100)).max() == 0


def test_closing_window_stays_attached_to_both_hands():
    m = W.mask(SQUARE, 0.2, (100, 100))
    assert m[50, 22] == 1 and m[50, 78] == 1 and m[30, 50] == 0


def test_window_is_gone_on_the_frame_the_scene_changes():
    p = W.plan([(SQUARE, .8)] * 20 + [(SQUARE, .1)] * 10 + [(SQUARE, .8)] * 20, FPS)
    change = int(np.flatnonzero(np.diff(p.scene))[0]) + 1
    assert p.open[change] == 0 and p.open[-1] > .95


def clip(path, fps, size, frames):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(frames):
        out.write(np.full((size[1], size[0], 3), i, np.uint8))
    out.release()
    return path


def test_two_frame_rates_stay_in_time(tmp_path):
    fast, slow = clip(tmp_path / "a.mp4", 60, (64, 36), 120), clip(tmp_path / "b.mp4", 24, (64, 36), 48)
    a, b = list(W.frames(fast, 24)), list(W.frames(slow, 24))
    assert abs(len(a) - 48) <= 1 and len(b) == 48
    assert abs(int(a[24].mean()) - 60) <= 4


def test_a_missing_clip_is_explained(tmp_path):
    with pytest.raises(SystemExit, match="open"):
        W.info(tmp_path / "missing.mp4")
