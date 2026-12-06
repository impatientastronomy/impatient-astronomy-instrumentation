"""
Tests for astrocore/camera/demo_cam.py.

Run with: uv run pytest astrocore/tests/test_demo_cam.py -v
"""

from datetime import datetime, timezone

import numpy as np
import pytest

from astrocore.camera.base import ExposureStatus
from astrocore.camera.demo_cam import DemoCamera, bayer_mosaic
from astrocore.camera.frame_grabber import _debayer

LAT, LON = 38.44, -122.71
T0 = datetime(2026, 1, 15, 6, 0, tzinfo=timezone.utc)


def _master(size=400, sky=(1000.0, 1100.0, 1200.0)):
    """Flat B,G,R sky with one bright star in the centre (DN over total_exposure_s)."""
    img = np.empty((size, size, 3), dtype=np.float32)
    img[:] = sky
    c = size // 2
    img[c - 2:c + 3, c - 2:c + 3] += 20000.0
    return img


def _camera(master=None, **kw):
    params = dict(
        total_exposure_s=5.0, e_per_adu=0.25, read_noise_e=2.0,
        ra_hours=5.588, dec_deg=-5.39, fov_deg=1.0,
        lat_deg=LAT, lon_deg=LON, t_accel=1e6, seed=0, max_drift_px=0,
        offset_adu=200.0,   # tests check the offset arithmetic explicitly
    )
    params.update(kw)
    return DemoCamera(_master() if master is None else master, **params)


# -- bayer round trip ---------------------------------------------------------

@pytest.mark.parametrize("pattern", ["RGGB", "BGGR", "GRBG", "GBRG"])
def test_mosaic_debayers_back_to_bgr(pattern):
    img = np.empty((16, 16, 3), dtype=np.uint16)
    img[:] = (100, 2000, 30000)                 # B, G, R
    out = _debayer(bayer_mosaic(img, pattern).astype(np.uint16), pattern)
    np.testing.assert_array_equal(out[8, 8], [100, 2000, 30000])


def test_output_size_leaves_drift_margin():
    cam = _camera(master=_master(400), max_drift_px=16)
    cam.connect()
    assert (cam.info.sensor_height_px, cam.info.sensor_width_px) == (368, 368)
    assert cam.fov_deg == pytest.approx(1.0 * 368 / 400)


# -- camera behaviour -----------------------------------------------------------

def test_exposure_cycle_and_frame_shape():
    with _camera() as cam:
        cam.exposure_time = 2.0
        frame = cam.expose(poll_interval=0.0)
        assert frame.data.shape == (400, 400)
        assert frame.data.dtype == np.uint16
        assert frame.meta.exposure_seconds == 2.0
        assert cam.exposure_status == ExposureStatus.IDLE


def test_signal_scales_with_exposure():
    cam = _camera(read_noise_e=0.0)
    cam.connect()
    short = cam.render(1.0, T0).astype(float).mean()
    long_ = cam.render(4.0, T0).astype(float).mean()
    offset = 200.0
    assert (long_ - offset) / (short - offset) == pytest.approx(4.0, rel=0.02)


def _green_sky(frame):
    return frame.astype(np.float64)[20:80:2, 21:81:2]   # one Bayer site (G)


def test_noise_is_shot_plus_read_noise():
    """A frame gets t/T of the master; noise^2 = signal/e_per_adu + (read_e/e_per_adu)^2."""
    cam = _camera(total_exposure_s=100.0)
    cam.connect()
    g = _green_sky(cam.render(10.0, T0))       # sky 1100 DN * 10/100 = 110 DN
    assert g.mean() - 200.0 == pytest.approx(110.0, rel=0.03)
    assert g.std() == pytest.approx(np.sqrt(110 / 0.25 + (2 / 0.25) ** 2), rel=0.1)


def test_short_frames_are_read_noise_limited():
    cam = _camera(total_exposure_s=100.0)
    cam.connect()
    g = _green_sky(cam.render(0.1, T0))        # sky 1.1 DN, read noise 8 DN
    assert g.std() == pytest.approx(np.sqrt(1.1 / 0.25 + 64), rel=0.1)


def test_noise_falls_as_sqrt_of_frames():
    cam = _camera(total_exposure_s=100.0)
    cam.connect()

    def sky_noise(n):
        return np.mean([_green_sky(cam.render(5.0, T0)) for _ in range(n)], axis=0).std()

    assert sky_noise(1) / sky_noise(20) == pytest.approx(np.sqrt(20), rel=0.15)


def test_slewing_away_shows_only_sky():
    pointing = [None]
    cam = _camera(read_noise_e=0.0, pointing=lambda: pointing[0])
    cam.connect()
    centre = cam.render(5.0, T0)
    c = centre.shape[0] // 2
    assert centre[c - 6:c + 6, c - 6:c + 6].max() > 10000      # star visible
    pointing[0] = (5.588 + 0.5, -5.39)                          # 7.5 degrees away
    away = cam.render(5.0, T0)
    assert away.max() < 2000                                     # only sky


def test_star_cores_above_65535_survive_short_exposures():
    """A master star at 10x full scale is clipped at 5 s but not at 0.1 s."""
    m = _master()
    c = m.shape[0] // 2
    m[c - 2:c + 3, c - 2:c + 3] = 655_350.0
    cam = _camera(master=m, read_noise_e=0.0)
    cam.connect()
    assert cam.render(5.0, T0).max() == 65535
    short = cam.render(0.1, T0).astype(float)
    c = short.shape[0] // 2
    core = short[c - 2:c + 3, c - 2:c + 3]
    assert core.max() < 65535
    assert core.mean() == pytest.approx(655_350 * 0.1 / 5 + 200, rel=0.02)


def test_default_frames_have_no_offset_and_clip_at_zero():
    """Like a dark-subtracted frame: faint sky sits near 0, never below."""
    params = dict(total_exposure_s=100.0, ra_hours=5.588, dec_deg=-5.39, fov_deg=1.0,
                  lat_deg=LAT, lon_deg=LON, seed=0, max_drift_px=0)
    cam = DemoCamera(_master(sky=(10.0, 10.0, 10.0)), **params)
    cam.connect()
    frame = cam.render(0.1, T0).astype(float)    # sky 0.01 DN, read noise 8 DN
    assert frame.min() == 0
    assert frame.mean() < 5.0                     # half-normal of 8 DN ~ 3.2


def test_rejects_bad_master():
    with pytest.raises(ValueError):
        _camera(master=np.zeros((400, 400), np.float32))
