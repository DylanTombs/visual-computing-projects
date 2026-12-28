import time

import cv2
import numpy as np

from spiderman import film as F


class Camera:
    def next(self, _):
        return 1, np.full((1080, 1920, 3), 90, np.uint8)


def test_picks_the_iphone_but_not_its_desk_view():
    assert F.choose(["FaceTime HD Camera", "My iPhone Desk View Camera", "My iPhone Camera"]) == 2
    assert F.choose(["FaceTime HD Camera"]) == 0 and F.choose([]) == 0


def test_recording_runs_in_real_time_at_full_size(tmp_path):
    take = F.Recorder(Camera(), F.next_path(tmp_path))
    time.sleep(1.6)
    take.stop()
    cap = cv2.VideoCapture(str(take.path))
    assert take.failed is None and cap.get(3) == 1920 and cap.get(4) == 1080
    assert abs(cap.get(cv2.CAP_PROP_FRAME_COUNT) / F.FPS - take.seconds()) < .5
    assert F.next_path(tmp_path).name == "take_2.mp4"


def test_button_and_preview_fit():
    x, y, w, h = F.BUTTON
    assert F.on_button(x + 5, y + 5) and not F.on_button(10, 10)
    assert F.fit(np.zeros((1080, 1440, 3), np.uint8)).shape == (720, 1280, 3)
    idle, live = (F.screen(np.zeros((720, 1280, 3), np.uint8), s, "camera") for s in (None, 65))
    assert idle.shape == (804, 1280, 3) and (idle != live).any()
