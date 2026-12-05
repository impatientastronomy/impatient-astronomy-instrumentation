"""
Tests for digital_eyepiece/demo.py (building and loading demo images).

Run with: uv run pytest digital_eyepiece/tests/test_demo.py -v
"""

import numpy as np
import pytest
import tifffile

from digital_eyepiece.demo import (
    build_demo_image,
    decode,
    encode,
    list_demos,
    load_demo,
    parse_dec_deg,
    parse_ra_hours,
)


def _stack(size=512, seed=0):
    """Linear R,G,B stack: red-tinted sky with noise and a few stars."""
    rng = np.random.default_rng(seed)
    img = np.empty((size, size, 3), dtype=np.float32)
    img[:] = (1200.0, 1100.0, 1000.0)
    img += rng.normal(0, 10, img.shape).astype(np.float32)
    for y, x in rng.integers(20, size - 20, (30, 2)):
        img[y - 1:y + 2, x - 1:x + 2] += 8000.0
    return np.clip(img, 0, 65535)


def _build(tmp_path, name="M42", **kw):
    params = dict(fov_deg=1.2, demo_dir=tmp_path)
    params.update(kw)
    return build_demo_image(_stack(), 600, name, "05:35:17", "-05:23:28", **params)


def test_build_and_load_round_trip(tmp_path):
    png = _build(tmp_path)
    assert png.name == "01_m42.png"
    demo = load_demo(1, tmp_path)
    assert demo.name == "M42"
    assert demo.ra_hours == pytest.approx(5 + 35 / 60 + 17 / 3600, abs=1e-5)
    assert demo.dec_deg == pytest.approx(-(5 + 23 / 60 + 28 / 3600), abs=1e-5)
    assert demo.total_exposure_s == 600

    img = demo.load_image()
    assert img.shape == (512, 512, 3)
    # RGB input is stored B,G,R: red (channel 2) brightest, blue (0) faintest
    sky = np.median(img.reshape(-1, 3), axis=0)
    assert sky[2] > sky[1] > sky[0]
    assert demo.encoding_gamma == 0.5
    assert (demo.e_per_adu, demo.read_noise_e) == (0.25, 2.0)
    # Values are kept as DN (no rescaling), and gamma encoding + quantisation
    # error stays well below the master's own shot noise (2 * sqrt(dn)).
    src = _stack()[:, :, ::-1]
    err = np.abs(img - src)[:, :, 1]
    assert np.median(err) < 0.25 * 2 * np.sqrt(np.median(src[:, :, 1]))


def test_camera_model_is_stored(tmp_path):
    _build(tmp_path, e_per_adu=1.5, read_noise_e=3.0)
    demo = load_demo(1, tmp_path)
    assert (demo.e_per_adu, demo.read_noise_e) == (1.5, 3.0)


def test_numbering_and_replacement(tmp_path):
    _build(tmp_path, "M42")
    _build(tmp_path, "Moon")
    _build(tmp_path, "M42")                        # rebuild keeps number 1
    names = [(d.index, d.name) for d in list_demos(tmp_path)]
    assert names == [(1, "M42"), (2, "Moon")]


def test_load_demo_errors(tmp_path):
    with pytest.raises(LookupError, match="No demo images"):
        load_demo(1, tmp_path)
    _build(tmp_path)
    with pytest.raises(LookupError, match="out of range"):
        load_demo(3, tmp_path)


def test_build_from_tiff_path(tmp_path):
    path = tmp_path / "stack.tif"
    tifffile.imwrite(str(path), _stack().astype(np.uint16))
    out = build_demo_image(path, 300, "Field", 1.5, 20.0, fov_deg=2.0,
                           demo_dir=tmp_path / "demos")
    assert out.exists() and out.with_suffix(".yaml").exists()


def test_rejects_mono_image(tmp_path):
    with pytest.raises(ValueError, match="colour"):
        build_demo_image(np.zeros((512, 512)), 600, "X", 1.0, 0.0,
                         fov_deg=1.0, demo_dir=tmp_path)


@pytest.mark.parametrize("text, hours", [
    ("05:35:17", 5 + 35 / 60 + 17 / 3600),
    ("5h35m17s", 5 + 35 / 60 + 17 / 3600),
    (5.5, 5.5),
    ("12", 12.0),
])
def test_parse_ra(text, hours):
    assert parse_ra_hours(text) == pytest.approx(hours)


def test_parse_ra_rejects_degrees():
    with pytest.raises(ValueError, match="hours"):
        parse_ra_hours(83.8)


@pytest.mark.parametrize("text, deg", [
    ("-05:23:28", -(5 + 23 / 60 + 28 / 3600)),
    ("+22:00:52", 22 + 52 / 3600),
    ("-0:30", -0.5),
    (-12.25, -12.25),
])
def test_parse_dec(text, deg):
    assert parse_dec_deg(text) == pytest.approx(deg)


def test_bright_cores_are_not_clipped(tmp_path):
    stack = _stack()
    stack[100:103, 100:103] = 10 * stack.max()          # far above 16-bit
    build_demo_image(stack, 600, "Bright", 1.0, 0.0, fov_deg=1.0, demo_dir=tmp_path)
    img = load_demo(1, tmp_path).load_image()
    assert img[101, 101, 1] > 65535


def test_float_images_in_unit_range_are_scaled_to_dn(tmp_path):
    build_demo_image(_stack() / 65535.0, 600, "F", 1.0, 0.0, fov_deg=1.0, demo_dir=tmp_path)
    img = load_demo(1, tmp_path).load_image()
    assert np.median(img[:, :, 1]) == pytest.approx(1100.0, rel=0.02)


def test_encode_decode_inverse():
    adu = np.array([[[0.0, 10.0, 1000.0]]], dtype=np.float32)
    enc = encode(adu, white_adu=1e5, gamma=0.5)
    np.testing.assert_allclose(decode(enc, 1.0, 1e5, 0.5), adu, rtol=1e-4, atol=1e-3)


# -- fixed demo sky ---------------------------------------------------------------

@pytest.mark.parametrize("ra, dec, expected_az", [
    (5.588, -5.39, 180.0),     # M42: culminates south of zenith -> north up
    (16.695, 36.46, 180.0),    # M13
    (9.926, 69.07, 0.0),       # M81: culminates north of zenith -> north down
])
def test_demo_sky_time_is_meridian_transit(ra, dec, expected_az):
    from astrocore.mount.coord import radec_to_altaz
    from digital_eyepiece.demo import DEMO_SITE, demo_sky_time
    t = demo_sky_time(ra)
    assert t.year == 2000 and t.month == 1 and t.day == 1
    alt, az = radec_to_altaz(ra, dec, *DEMO_SITE, t)
    assert alt > 0
    assert min(abs(az - expected_az), 360 - abs(az - expected_az)) < 0.1


def test_frozen_sky_clock_makes_sky_repeatable():
    from astrocore import skyclock
    from astrocore.display.moon_mapper import moon_radec
    from astrocore.mount.coord import radec_to_altaz
    from digital_eyepiece.demo import demo_sky_time
    t = demo_sky_time(5.588)
    try:
        skyclock.freeze(t)
        assert radec_to_altaz(5.588, -5.39, 38.44, -122.71) == \
            radec_to_altaz(5.588, -5.39, 38.44, -122.71, t)
        assert moon_radec() == moon_radec(t)
    finally:
        skyclock.unfreeze()
    assert not skyclock.is_frozen()


def test_moon_demo_places_moon_at_fixed_sky_position(tmp_path):
    from astrocore.display.moon_mapper import MOON_ANGULAR_RADIUS_DEG, moon_radec
    from astrocore.mount.coord import radec_to_altaz
    from digital_eyepiece.demo import DEMO_SITE

    build_demo_image(_stack(), 2, "Moon", moon_diameter_px=400, demo_dir=tmp_path)
    demo = load_demo(1, tmp_path)
    # The demo points exactly at where the Moon is at its frozen sky time ...
    ra, dec = moon_radec(demo.sky_time)
    assert (demo.ra_hours, demo.dec_deg) == pytest.approx((ra, dec), abs=1e-3)   # sky_time stored to 1 s
    # ... which is the Moon's meridian crossing,
    alt, az = radec_to_altaz(ra, dec, *DEMO_SITE, demo.sky_time)
    assert alt > 0 and min(abs(az - 180), abs(az), abs(az - 360)) < 0.2
    # and the image scale matches the app's Moon size.
    assert demo.fov_deg == pytest.approx(2 * MOON_ANGULAR_RADIUS_DEG * 512 / 400)


def test_moon_demo_ignores_ra_dec_and_needs_a_scale(tmp_path):
    with pytest.raises(ValueError, match="fov_deg is required"):
        build_demo_image(_stack(), 2, "moon", demo_dir=tmp_path)
    build_demo_image(_stack(), 2, "Moon", "01:00:00", "+10:00:00",
                     fov_deg=1.0, demo_dir=tmp_path)
    assert load_demo(1, tmp_path).ra_hours != pytest.approx(1.0)


def test_non_moon_demo_requires_coordinates(tmp_path):
    with pytest.raises(ValueError, match="ra and dec are required"):
        build_demo_image(_stack(), 600, "M42", fov_deg=1.0, demo_dir=tmp_path)


def test_input_gamma_is_undone(tmp_path):
    """input_gamma 0.7 means the file holds dn ** 0.7."""
    linear = _stack()
    gammaed = linear ** 0.7
    build_demo_image(linear, 600, "Lin", 1.0, 0.0, fov_deg=1.0, demo_dir=tmp_path)
    build_demo_image(gammaed, 600, "Gam", 1.0, 0.0, fov_deg=1.0, input_gamma=0.7,
                     demo_dir=tmp_path)
    a, b = (d.load_image() for d in list_demos(tmp_path))
    sky = np.median(a[:, :, 1])
    assert np.median(b[:, :, 1]) == pytest.approx(sky, rel=0.02)
    star = a[:, :, 1] > 3 * sky
    assert np.median(b[:, :, 1][star]) == pytest.approx(np.median(a[:, :, 1][star]), rel=0.03)
