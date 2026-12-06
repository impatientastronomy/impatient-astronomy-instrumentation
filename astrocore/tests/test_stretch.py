"""
Tests for the stacked-image gain limits in astrocore/pipeline/stretch.py.

Run with: uv run pytest astrocore/tests/test_stretch.py -v
"""

import numpy as np
import pytest

from astrocore.pipeline.stretch import auto_brightness, limit_extended_saturation


def test_gain_grows_as_frames_accumulate():
    """Noise-limited gain grows as n^(gamma/2): the stack brightens over time."""
    img = np.full((200, 200), 400.0, dtype=np.float32)
    g1 = auto_brightness(img, 0.5, skyco=1.0, n_frames=1)
    g16 = auto_brightness(img, 0.5, skyco=1.0, n_frames=16)
    assert g16 / g1 == pytest.approx(16 ** 0.25, rel=1e-3)


def test_mean_limit_still_applies():
    img = np.full((200, 200), 400.0, dtype=np.float32)
    deep = auto_brightness(img, 0.5, skyco=0.0, n_frames=10_000)
    assert deep == pytest.approx(65535 * 0.2 / 400.0 ** 0.5, rel=1e-3)


def test_extended_saturation_is_scaled_to_full_scale():
    img = np.full((400, 400, 3), 1000.0, dtype=np.float32)
    img[100:300, 100:300] = 130_000.0                     # big bright nebula
    assert limit_extended_saturation(img) == pytest.approx(65535 / 130_000, rel=0.02)


def test_stars_and_small_cores_do_not_limit_gain():
    img = np.full((400, 400, 3), 1000.0, dtype=np.float32)
    img[200:230, 200:230] = 500_000.0                     # 30 px core < 71 px region
    for y, x in np.random.default_rng(0).integers(10, 390, (50, 2)):
        img[y - 2:y + 3, x - 2:x + 3] = 500_000.0
    assert limit_extended_saturation(img) == 1.0
