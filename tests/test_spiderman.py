import json

import cv2
import numpy as np
import pytest

from spiderman import edit as E, looks
from spiderman.head import follow
from spiderman.settings import FIELDS, load

GOOD = json.loads((E.HERE / "settings.json").read_text())


@pytest.fixture
def folder(tmp_path):
    for name in ("take", "character", "background"):
        (tmp_path / GOOD[name]).write_bytes(b"x")
    return tmp_path


def write(folder, **changes):
    path = folder / "settings.json"
    path.write_text(json.dumps({**GOOD, **changes}))
    return path


def test_settings_load(folder):
    s = load(write(folder), folder)
    assert s.take == folder / GOOD["take"] and s.your_head == tuple(GOOD["your_head"]) and set(GOOD) == set(FIELDS)


@pytest.mark.parametrize("bad", [{"start": 20}, {"size": 0}, {"your_head": [1]}, {"reveal_pinch": "2"}, {"extra": 1}, {"take": "gone.mp4"}])
def test_bad_settings_are_explained(folder, bad):
    with pytest.raises(SystemExit):
        load(write(folder, **bad), folder)


def test_head_is_followed_through_a_move_and_turn():
    noise = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 255, (300, 400), np.uint8), (0, 0), 2)
    moves = [(2 * i, i, 1 + .004 * i, .01 * i) for i in range(12)]
    greys = []
    for dx, dy, zoom, turn in moves:
        m = cv2.getRotationMatrix2D((200, 150), -np.degrees(turn), zoom) + [[0, 0, dx], [0, 0, dy]]
        greys.append(cv2.warpAffine(noise, m, (400, 300)))
    found, seen = follow(greys, 4, (208, 154, 80, 80), (208, 154))
    assert seen.all()
    wanted = np.array(moves) - moves[4]
    assert np.abs(found[3:9, 3] - wanted[3:9, 3]).max() < .01 and np.abs(found[3:9, :2] - wanted[3:9, :2]).max() < 1.5


def test_character_sits_on_the_head_and_moves_with_it(folder):
    s = load(write(folder, your_head=[100, 80], their_head=[50, 50], their_neck=[90, 95], size=1.0), folder)
    cutout = np.zeros((100, 100, 4), np.uint8)
    cv2.circle(cutout, (50, 50), 15, (0, 0, 255, 255), -1)
    who = looks.Character(cutout, np.zeros((160, 200, 3), np.uint8), s, (200, 160))
    for dx in (0, 30):
        red = who.draw(0, 0, (dx, 0, 1, 0), np.s_[0:160, 0:200])[..., 2] > 128
        assert abs(np.argwhere(red).mean(0) - (80, 100 + dx)).max() < 1


def test_a_character_needs_transparency(folder):
    with pytest.raises(SystemExit):
        looks.Character(np.zeros((10, 10, 3), np.uint8), np.zeros((10, 10, 3), np.uint8), load(write(folder), folder), (10, 10))


def test_lens_stays_inside_its_box():
    frame = np.random.default_rng(1).integers(0, 255, (270, 480, 3), np.uint8)
    out = looks.lens(frame, 1.0, np.s_[10:60, 20:120])
    assert out.shape == (50, 100, 3) and np.isfinite(out).all()


def test_only_the_take_is_needed_to_look_at_it(folder):
    (folder / GOOD["character"]).unlink()
    assert load(write(folder), folder, ("take",)).take.exists()
    with pytest.raises(SystemExit, match="Missing"):
        load(write(folder), folder)
