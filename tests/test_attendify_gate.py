import numpy as np

from mehndiprint.attendify_gate import coach


def lens_photo(bgr, ridge_amp=40.0, seed=0):
    """Fingertip over the lens with torch: a uniform glow plus ridge texture."""
    rng = np.random.default_rng(seed)
    h, w = 1200, 900
    yy, xx = np.mgrid[:h, :w]
    ridges = ridge_amp * np.sin((xx + 0.4 * yy) / 6.0) + rng.normal(0, 3, (h, w))
    img = np.array(bgr, np.float64)[None, None, :] + ridges[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def test_states_follow_production_order():
    assert coach(lens_photo((60, 90, 200)))["state"] == "good"             # red glowing finger
    assert coach(lens_photo((120, 120, 120)))["state"] == "no_finger"      # grey room scene
    assert coach(lens_photo((20, 30, 70), ridge_amp=5))["state"] == "no_finger"  # luma < 45
    assert coach(lens_photo((30, 45, 120), ridge_amp=20))["state"] == "dark"     # luma between 45 and 70
    assert coach(lens_photo((60, 90, 200), ridge_amp=0.0))["state"] in ("blurry", "low_detail")


def test_henna_raises_redness_and_lowers_luma():
    skin = coach(lens_photo((60, 90, 200)))
    henna = coach(lens_photo((25, 50, 170)))  # lawsone absorbs blue-green
    assert henna["redness"] > skin["redness"]
    assert henna["luma"] < skin["luma"]
