"""
Tests for astrocore/pipeline/sky.py (light-pollution plane fit).

Run with: uv run pytest astrocore/tests/test_sky.py -v
"""

import numpy as np
import pytest

from astrocore.pipeline.sky import fit_sky_model


def _grid(h, w):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return y / (h - 1), x / (w - 1)


def test_constant_image_returns_constant():
    img = np.full((64, 64), 5000.0, dtype=np.float32)
    np.testing.assert_allclose(fit_sky_model(img), img, atol=1.0)


@pytest.mark.parametrize("bx, by", [(3000.0, 0.0), (0.0, 3000.0), (-2000.0, 1500.0)])
def test_tilted_plane_is_recovered(bx, by):
    y, x = _grid(300, 400)
    img = 2000.0 + bx * x + by * y
    np.testing.assert_allclose(fit_sky_model(img), img, atol=30.0)


def test_noisy_sky_level_is_slightly_below_mean():
    """A low percentile sits a little under the sky mean: subtraction never overshoots."""
    rng = np.random.default_rng(0)
    img = (3000.0 + rng.normal(0, 50, (300, 300))).astype(np.float32)
    sky = fit_sky_model(img)
    assert 3000.0 - 60.0 < sky.mean() < 3000.0


def test_stars_dont_bias_fit():
    img = np.full((200, 200), 3000.0, dtype=np.float32)
    rng = np.random.default_rng(1)
    for yy, xx in rng.integers(5, 195, (60, 2)):
        img[yy - 1:yy + 2, xx - 1:xx + 2] = 60000.0
    np.testing.assert_allclose(fit_sky_model(img), 3000.0, atol=20.0)


def test_central_nebula_does_not_make_a_donut():
    """A bright nebula over the middle third must not lift the sky under it."""
    y, x = _grid(400, 400)
    sky_true = 1000.0 + 500.0 * x
    r2 = (x - 0.5) ** 2 + (y - 0.5) ** 2
    img = sky_true + 30000.0 * np.exp(-r2 / (2 * 0.12 ** 2))
    sky = fit_sky_model(img)
    # Sky under the nebula's core stays at the true background, not lifted
    assert sky[200, 200] == pytest.approx(sky_true[200, 200], abs=50.0)
    np.testing.assert_allclose(sky, sky_true, atol=60.0)


def test_large_image_is_fitted_downsampled_but_returned_full_size():
    y, x = _grid(1500, 2000)
    img = 500.0 + 1000.0 * y
    sky = fit_sky_model(img)
    assert sky.shape == (1500, 2000) and sky.dtype == np.float32
    np.testing.assert_allclose(sky, img, atol=15.0)


def test_colour_channels_get_their_own_plane():
    y, x = _grid(200, 300)
    img = np.stack([100.0 + 0 * x, 200.0 + 400.0 * x, 300.0 + 400.0 * y], axis=2).astype(np.float32)
    sky = fit_sky_model(img)
    assert sky.shape == (200, 300, 3)
    np.testing.assert_allclose(sky, img, atol=10.0)
