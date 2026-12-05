"""
Tests for digital_eyepiece/display.py (live-view stretch).

Run with: uv run pytest digital_eyepiece/tests/test_display.py -v
"""

import numpy as np
import pytest

from digital_eyepiece.display import MAX_AMPLIFICATION, estimate_noise, stretch_to_uint8


def _frame(sky, sigma, size=400, seed=0):
    rng = np.random.default_rng(seed)
    img = sky + rng.normal(0, sigma, (size, size, 3))
    return np.clip(img, 0, 65535).astype(np.uint16)


def test_noise_estimate():
    assert estimate_noise(_frame(1000, 20)) == pytest.approx(20, rel=0.1)


def test_well_exposed_frame_uses_full_histogram_stretch():
    img = _frame(1000, 5)
    img[100:300, 100:300] = 30000                  # bright object, small noise
    out = stretch_to_uint8(img)
    assert out.max() >= 254


def test_amplification_is_capped():
    """A faint, clean frame: 30 DN of signal can't reach full white."""
    img = _frame(200, 0.5)
    img[150:250, 150:250] += 30
    out = stretch_to_uint8(img).astype(float)
    obj = out[150:250, 150:250].mean() - out[:100, :100].mean()
    assert obj == pytest.approx(30 * MAX_AMPLIFICATION * 255 / 65535, rel=0.1)


def test_noise_is_capped_at_20_percent_of_full_scale():
    """Read-noise-dominated frame (sigma 8 DN): stretched noise <= 0.2 * 255."""
    out = stretch_to_uint8(_frame(200, 8), max_amplification=1e6)
    assert out[:, :, 1].astype(float).std() <= 0.2 * 255 * 1.1


def test_brightness_still_applies():
    img = _frame(200, 8)
    assert stretch_to_uint8(img, brightness=2.0).mean() > stretch_to_uint8(img).mean()
