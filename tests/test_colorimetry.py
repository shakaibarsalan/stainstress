import cv2
import numpy as np
import pytest

from mehndiprint.colorimetry import card, measure


def photograph(cast=(0.85, 1.0, 1.2), flare=0.03, ppm=5.0, seed=0):
    """Simulate a phone photo of the card: perspective tilt, colour cast and flare."""
    rgb = card.render_raster(ppm).astype(np.float64) / 255.0
    lin = measure.srgb_to_linear(rgb) * np.array(cast) + flare
    photo = (measure.linear_to_srgb(lin) * 255).round().astype(np.uint8)
    bgr = cv2.cvtColor(photo, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[120, 80], [w + 60, 140], [w + 20, h + 170], [90, h + 120]])
    M = cv2.getPerspectiveTransform(src, dst)
    canvas = cv2.warpPerspective(bgr, M, (w + 250, h + 300), borderValue=(40, 40, 40))
    noise = np.random.default_rng(seed).normal(0, 1.5, canvas.shape)
    return np.clip(canvas + noise, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def photo():
    return photograph()


def test_card_detection_and_scale(photo):
    fit = measure.detect_card(photo)
    assert fit is not None and fit.n_markers == 4
    assert fit.reproj_err_mm < 0.5


def test_correction_recovers_nominal_patches(photo):
    img = photo
    fit = measure.detect_card(img)
    patches = measure.sample_patches(measure.warp_card(img, fit))
    raw_err = np.mean(measure.delta_e00(measure.srgb01_to_lab(patches), measure.srgb01_to_lab(measure.nominal_srgb())))
    corr = measure.fit_correction(patches, "neutral_affine")
    assert raw_err > 5          # the cast is visible before correction
    assert patches[0].max() > measure.SATURATED  # the blue cast clips the white patch, which must be skipped
    assert corr.residual_de00 < 2.0
    assert measure.fit_correction(patches, "full_affine").residual_de00 < 2.0


def test_ita_and_delta_e():
    assert np.isclose(measure.ita_degrees(50.0, 20.0), 0.0)
    assert measure.ita_degrees(70.0, 15.0) > 41  # 'light' skin category boundary is 41 deg
    lab_skin = measure.srgb01_to_lab(np.array([[[194, 150, 130]]]) / 255.0)[0, 0]
    lab_henna = measure.srgb01_to_lab(np.array([[[160, 72, 36]]]) / 255.0)[0, 0]
    assert measure.delta_e00(lab_skin, lab_henna) > 15
    assert measure.delta_e00(lab_skin, lab_skin) == 0


def test_pad_lab_drops_background_and_glints():
    bg = np.array([60.0, 0.0, 0.0])
    lab = np.zeros((50, 50, 3))
    lab[:] = bg
    lab[10:40, 10:40] = [55.0, 25.0, 30.0]       # stained pad
    lab[20:22, 20:22] = [99.0, 0.0, 1.0]         # specular glint
    mask = np.zeros((50, 50), bool)
    mask[5:45, 5:45] = True
    med, n = measure.pad_lab(lab[mask], bg)
    assert np.allclose(med, [55, 25, 30])
    assert n == 30 * 30 - 4
