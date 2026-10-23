import cv2
import numpy as np

from mehndiprint import segment

SKIN = (120, 150, 200)    # BGR
HENNA = (40, 80, 160)


def draw_finger(img, tip, dip, width, colour, tip_colour=None):
    """A capsule from 2.5 phalanx-lengths below the DIP up to the tip."""
    tip, dip = np.asarray(tip, float), np.asarray(dip, float)
    v = (tip - dip) / np.linalg.norm(tip - dip)
    L = np.linalg.norm(tip - dip)
    base = dip - 2.5 * L * v
    tip_end = tip + 0.15 * L * v
    cv2.line(img, tuple(int(c) for c in base), tuple(int(c) for c in tip_end), colour, int(width))
    cv2.circle(img, tuple(int(c) for c in tip_end), int(width // 2), tip_colour or colour, -1)
    if tip_colour is not None:  # henna cap over the distal phalanx
        cv2.line(img, tuple(int(c) for c in dip + 0.2 * L * v), tuple(int(c) for c in tip_end), tip_colour, int(width))


def test_upright_crop_of_tilted_finger():
    img = np.zeros((1400, 1400, 3), np.uint8)
    tip, dip = np.array([820.0, 300.0]), np.array([700.0, 520.0])  # tilted to the right
    draw_finger(img, tip, dip, width=190, colour=SKIN)
    c = segment.crop_fingertip(img, tip, dip, finger="index")
    assert c.ok, c.qc
    assert c.crop.shape[1] == segment.COLFISPOOF_WIDTH
    assert 1.0 <= c.qc["aspect_hw"] <= 2.4
    # upright: the finger is narrower in the top rows (rounded tip) than in the middle
    top_w = c.mask[3].sum()
    mid_w = c.mask[c.mask.shape[0] // 2].sum()
    assert top_w < mid_w
    roi = segment.roi_200x100(c.crop)
    assert roi.shape[:2] == (200, 100)
    assert (cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) < 5).mean() < 0.05


def test_stained_tip_is_kept_and_neighbours_split():
    img = np.zeros((1400, 1600, 3), np.uint8)
    fingers = [((600.0, 300.0), (600.0, 540.0)), ((830.0, 270.0), (830.0, 510.0)), ((1060.0, 300.0), (1060.0, 540.0))]
    for tip, dip in fingers:
        draw_finger(img, tip, dip, width=200, colour=SKIN, tip_colour=HENNA)
    tip, dip = map(np.array, fingers[1])
    c = segment.crop_fingertip(img, tip, dip, finger="middle")
    assert c.ok, c.qc
    # roughly one finger wide (200 px native), not three
    assert 150 <= c.qc["native_width_px"] <= 260
    # the dark henna cap survived the foreground threshold
    hsv = cv2.cvtColor(c.crop, cv2.COLOR_BGR2HSV)
    top = hsv[5:40][c.mask[5:40]]
    assert len(top) and np.median(top[:, 2]) < 175  # V of henna (160) rather than skin (200)


def test_touching_fingers_split_by_landmark_territory():
    img = np.zeros((1400, 1600, 3), np.uint8)
    fingers = [((600.0, 300.0), (600.0, 540.0)), ((820.0, 270.0), (820.0, 510.0)), ((1040.0, 300.0), (1040.0, 540.0))]
    for tip, dip in fingers:
        draw_finger(img, tip, dip, width=240, colour=SKIN)  # 240 px wide, 220 px apart: no gap
    tip, dip = map(np.array, fingers[1])
    others = [tuple(map(np.array, f)) for i, f in enumerate(fingers) if i != 1]
    alone = segment.crop_fingertip(img, tip, dip, finger="middle")
    split = segment.crop_fingertip(img, tip, dip, finger="middle", neighbours=others)
    assert split.ok, split.qc
    assert split.qc["native_width_px"] <= 230 < alone.qc["native_width_px"]


def test_too_small_finger_fails_cleanly():
    img = np.zeros((300, 300, 3), np.uint8)
    c = segment.crop_fingertip(img, np.array([150.0, 100.0]), np.array([150.0, 120.0]))
    assert not c.ok and c.qc["reason"] == "finger_too_small"
