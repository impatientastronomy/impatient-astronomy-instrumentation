"""
Demo images for ``--demo`` mode.

A demo image is one clean, stacked image of a target plus a small YAML
sidecar describing it. At run time ``DemoCamera`` turns it into a stream of
realistic, noisy, *linear* frames (see astrocore/camera/demo_cam.py), so the
app can be tried with no camera, no calibration files and no recorded session.

Files live in ``digital_eyepiece/demo_images/`` as numbered pairs::

    01_m42.png    16-bit PNG, B,G,R channels, gamma-encoded (see below)
    01_m42.yaml   target, coordinates, field of view, camera noise, encoding

``--demo`` uses the first pair (sorted by filename), ``--demo 2`` the second,
and so on. Create pairs with :func:`build_demo_image` or its command-line
wrapper ``utilities/build_demo_image.py``.

Brightness and noise
--------------------
The input image's values, once any gamma is removed, are taken as camera DN
summed over the stack's total exposure. A simulated frame of exposure ``t``
gets ``t / total_exposure_s`` of that signal plus shot noise and read noise
from the camera model (``e_per_adu``, ``read_noise_e``). So a 0.1 s frame of
a 100 s stack is 1/1000 of the image, mostly read noise, and stacking cleans
it up just as a real camera would.

Storage encoding
----------------
The demo has to cover a ~600:1 exposure range: a 0.1 s streaming frame where
only bright stars register, up to a minute of stacking where the faint sky
matters. A linear 16-bit file can't do both: star cores clip, or faint sky
loses precision. So the stored value is gamma-encoded::

    stored * quant_step = 65535 * (dn / white_adu) ** encoding_gamma

with gamma 0.5 by default. ``DemoTarget.load_image()`` undoes this exactly,
so the camera simulation and everything the app sees stay linear. Gamma 0.5
also makes shot noise the same at every brightness, so one quantisation step
(half the master's shot noise) suits the whole image and keeps files small.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import yaml

DEMO_DIR = Path(__file__).resolve().parent / "demo_images"

#: Default camera model for the simulated frames.
DEFAULT_E_PER_ADU = 0.25
DEFAULT_READ_NOISE_E = 2.0

#: Files bigger than this get a warning: fine for a few demos, but each
#: rebuild of a committed demo adds its full size to git history.
_LARGE_FILE_MB = 25.0

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Fixed demo sky
# ---------------------------------------------------------------------------
# A demo must look the same whenever and wherever it is run, so the sky
# overlay and SkyMap use a fixed observing site and a frozen clock instead of
# the user's location and the real time.

#: Observing site for every demo: (latitude, longitude) in degrees, +N / +E.
DEMO_SITE = (38.44, -122.71)

#: Date on which every demo's sky is frozen; the time of day is chosen per
#: target by demo_sky_time().
_DEMO_DATE = datetime(2000, 1, 1, tzinfo=timezone.utc)
_SIDEREAL_PER_SOLAR = 1.00273790935


def demo_sky_time(ra_hours: float) -> datetime:
    """
    The frozen sky time for a demo target: the moment on 2000-01-01 when the
    target crosses the meridian at DEMO_SITE, so it is as high as it gets.

    In the overlay (Alt-Az, zenith up) the target then appears with celestial
    north **up** if its Dec is below the site latitude (+38.4°, i.e. it
    culminates south of the zenith), and north **down** if its Dec is higher.
    Orient demo images to match.
    """
    from astrocore.mount.coord import _jd, _lst_deg
    lst0_h = _lst_deg(_jd(_DEMO_DATE), DEMO_SITE[1]) / 15.0
    sidereal_h = (ra_hours - lst0_h) % 24.0
    return _DEMO_DATE + timedelta(hours=sidereal_h / _SIDEREAL_PER_SOLAR)


def moon_sky_time() -> datetime:
    """
    The frozen sky time for a Moon demo: the Moon's meridian crossing on
    2000-01-01 at DEMO_SITE. The Moon moves, so iterate until its RA and the
    transit time agree (converges to well under a second in a few steps).
    """
    from astrocore.display.moon_mapper import moon_radec
    t = _DEMO_DATE
    for _ in range(8):
        t = demo_sky_time(moon_radec(t)[0])
    return t


def is_moon(target_name: str) -> bool:
    """A demo named "Moon" (any case) is treated as a Moon demo."""
    return target_name.strip().lower() == "moon"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DemoTarget:
    """One demo image and the facts needed to simulate it."""
    index: int                # 1-based position, as used by --demo N
    name: str                 # human-readable target name, e.g. "M42"
    image_path: Path
    ra_hours: float
    dec_deg: float
    fov_deg: float            # horizontal field of view of the stored image
    total_exposure_s: float   # the master's DN are summed over this long
    e_per_adu: float          # simulated camera gain, electrons per DN
    read_noise_e: float       # simulated read noise per frame, electrons
    white_adu: float          # linear ADU that encodes to 65535
    encoding_gamma: float     # storage gamma (1.0 = linear)
    quant_step: float         # stored integer * quant_step = encoded value
    sky_time: datetime        # frozen sky clock for this demo (see demo_sky_time)

    def load_image(self) -> np.ndarray:
        """Return the master as linear float32 (H, W, 3) B,G,R in DN over total_exposure_s."""
        raw = cv2.imread(str(self.image_path), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 3 or raw.shape[2] != 3:
            raise ValueError(f"{self.image_path} is not a 3-channel image")
        return decode(raw, self.quant_step, self.white_adu, self.encoding_gamma)


def list_demos(demo_dir: Path = DEMO_DIR) -> list[DemoTarget]:
    """All demo images in ``demo_dir``, in --demo order (sorted by filename)."""
    targets = []
    for i, yml in enumerate(sorted(Path(demo_dir).glob("*.yaml")), start=1):
        meta = yaml.safe_load(yml.read_text()) or {}
        targets.append(DemoTarget(
            index=i,
            name=str(meta["name"]),
            image_path=yml.with_name(meta["image"]),
            ra_hours=float(meta["ra_hours"]),
            dec_deg=float(meta["dec_deg"]),
            fov_deg=float(meta["fov_deg"]),
            total_exposure_s=float(meta["total_exposure_s"]),
            e_per_adu=float(meta.get("e_per_adu", DEFAULT_E_PER_ADU)),
            read_noise_e=float(meta.get("read_noise_e", DEFAULT_READ_NOISE_E)),
            white_adu=float(meta.get("white_adu", 65535.0)),
            encoding_gamma=float(meta.get("encoding_gamma", 1.0)),
            quant_step=float(meta.get("quant_step", 1.0)),
            sky_time=_sky_time_from_meta(meta),
        ))
    return targets


def load_demo(n: int = 1, demo_dir: Path = DEMO_DIR) -> DemoTarget:
    """The n-th demo (1-based). Raises LookupError with a helpful message."""
    demos = list_demos(demo_dir)
    if not demos:
        raise LookupError(
            f"No demo images found in {demo_dir}. Create one with "
            "utilities/build_demo_image.py (see its --help)."
        )
    if not 1 <= n <= len(demos):
        listing = ", ".join(f"{d.index}={d.name}" for d in demos)
        raise LookupError(f"--demo {n} is out of range. Available: {listing}")
    return demos[n - 1]


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def linearize(image: np.ndarray, input_gamma: float) -> np.ndarray:
    """Undo a gamma applied directly to DN: ``dn = value ** (1 / input_gamma)``."""
    return np.power(np.maximum(image, 0.0), 1.0 / input_gamma, dtype=np.float32)


def encode(adu: np.ndarray, white_adu: float, gamma: float) -> np.ndarray:
    """Linear ADU -> float encoded value in [0, 65535]."""
    norm = np.clip(adu / np.float32(white_adu), 0.0, 1.0)
    return (65535.0 * np.power(norm, gamma, dtype=np.float32)).astype(np.float32)


def decode(stored: np.ndarray, quant_step: float, white_adu: float, gamma: float) -> np.ndarray:
    """Stored integers -> linear float32 ADU (inverse of encode + quantise)."""
    norm = stored.astype(np.float32) * np.float32(quant_step / 65535.0)
    return (np.float32(white_adu) * np.power(norm, 1.0 / gamma, dtype=np.float32)).astype(np.float32)


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------

def build_demo_image(
    image: np.ndarray | str | Path,
    total_exposure_s: float,
    target_name: str,
    ra: float | str | None = None,
    dec: float | str | None = None,
    *,
    fov_deg: float | None = None,
    moon_diameter_px: float | None = None,
    input_gamma: float = 1.0,
    e_per_adu: float = DEFAULT_E_PER_ADU,
    read_noise_e: float = DEFAULT_READ_NOISE_E,
    gamma: float = 0.5,
    channel_order: str = "RGB",
    demo_dir: Path = DEMO_DIR,
) -> Path:
    """
    Convert a stacked image into a demo image pair for ``--demo``.

    Parameters
    ----------
    image :
        The stacked image: an (H, W, 3) array, or a path to a TIFF (16-bit or
        32-bit float) or 16-bit PNG. Calibrated and not stretched (a simple
        gamma is fine, see ``input_gamma``). After removing the gamma, values
        are camera DN summed over ``total_exposure_s``; float images in
        [0, 1] are scaled by 65535 first. Any size from 256 pixels up;
        2000-4000 px wide works well.
    total_exposure_s :
        Total integration time of the stack, in seconds. A simulated frame of
        exposure t gets t / total_exposure_s of the image's signal.
    target_name :
        Display name, e.g. ``"M42"``. Also used for the file name. The name
        ``"Moon"`` makes a Moon demo (see below).
    ra, dec :
        Coordinates of the image centre. RA as decimal hours or
        ``"HH:MM:SS"``; Dec as decimal degrees or ``"+DD:MM:SS"``.
        Not used for a Moon demo.
    fov_deg :
        Horizontal field of view of the image, in degrees. Needed so star
        and object labels line up with the image.
    moon_diameter_px :
        Moon demos only, instead of ``fov_deg``: the Moon's diameter in the
        image, in pixels. The field of view is then set so the Moon matches
        the size the app's Moon map uses.

    Moon demos
    ----------
    The Moon map is drawn at a fixed spot: where the Moon was at the demo's
    frozen sky time (see moon_sky_time). A Moon demo therefore takes its
    RA/Dec from that, not from ``ra``/``dec``. The image should have the
    Moon centred and celestial north up, which is how the Moon map is drawn.
    The Moon map switches on when the Moon spans at least a third of the
    view's width, so use a field of view under ~1.5 degrees (or zoom in).
    input_gamma :
        Gamma already applied to the input image, undone first as
        ``dn = value ** (1 / input_gamma)``. 1.0 (default) means the input is
        already linear; e.g. 0.7 for an image saved as ``dn ** 0.7``.
    e_per_adu, read_noise_e :
        Camera model for the simulated frames: conversion gain (electrons per
        DN) and read noise (electrons). Defaults 0.25 e/DN and 2 e.
    gamma :
        Storage gamma (see the module docstring). 0.5 suits nearly all
        targets; 1.0 stores linearly.
    channel_order :
        ``"RGB"`` (default; typical for arrays and TIFFs from astro software)
        or ``"BGR"`` (OpenCV). Ignored for PNG paths, which OpenCV loads as BGR.
    demo_dir :
        Where to write. Defaults to the repo's ``digital_eyepiece/demo_images``.

    Returns
    -------
    Path of the written PNG. A demo whose name matches an existing one
    replaces it in place (keeping its --demo number); otherwise the new demo
    is numbered after the last existing one.
    """
    bgr = _load_as_bgr(image, channel_order)
    if min(bgr.shape[:2]) < 256:
        raise ValueError(f"image is too small ({bgr.shape[1]}x{bgr.shape[0]}); "
                         "use at least 256x256")
    if not 0.1 <= gamma <= 1.0:
        raise ValueError("gamma must be between 0.1 and 1.0")
    if not 0.1 <= input_gamma <= 1.0:
        raise ValueError("input_gamma must be between 0.1 and 1.0")
    if input_gamma != 1.0:
        bgr = linearize(bgr, input_gamma)

    if is_moon(target_name):
        from astrocore.display.moon_mapper import MOON_ANGULAR_RADIUS_DEG, moon_radec
        if ra is not None or dec is not None:
            log.info("Moon demo: ignoring the given RA/Dec; the Moon is placed "
                     "where it was at the demo's fixed sky time.")
        sky_time = moon_sky_time()
        ra_hours, dec_deg = moon_radec(sky_time)
        if moon_diameter_px is not None:
            if fov_deg is not None:
                raise ValueError("give either fov_deg or moon_diameter_px, not both")
            if moon_diameter_px <= 0:
                raise ValueError("moon_diameter_px must be positive")
            fov_deg = 2.0 * MOON_ANGULAR_RADIUS_DEG * bgr.shape[1] / moon_diameter_px
    else:
        if ra is None or dec is None:
            raise ValueError("ra and dec are required (except for a Moon demo)")
        if moon_diameter_px is not None:
            raise ValueError("moon_diameter_px is only for a Moon demo")
        ra_hours = parse_ra_hours(ra)
        dec_deg  = parse_dec_deg(dec)
        sky_time = demo_sky_time(ra_hours)

    if fov_deg is None:
        raise ValueError("fov_deg is required"
                         + (" (or moon_diameter_px)" if is_moon(target_name) else ""))
    if total_exposure_s <= 0 or fov_deg <= 0 or e_per_adu <= 0 or read_noise_e < 0:
        raise ValueError("total_exposure_s, fov_deg and e_per_adu must be positive")

    dn = np.maximum(bgr, 0.0)
    if float(dn[:, :, 1].max()) <= 0:
        raise ValueError("image is blank")
    white_adu = max(float(dn.max()), 1.0)

    # Quantise in the encoded domain. With gamma 0.5 the master's shot noise
    # (variance = dn / e_per_adu) encodes to the same value at every
    # brightness, 65535 / (2 * sqrt(e_per_adu * white)). A step of half that
    # adds rounding error far below the noise of any simulated stack, while
    # making the PNG much smaller.
    encoded = encode(dn, white_adu, gamma)
    quant_step = 1.0
    if gamma == 0.5:
        shot_enc = 65535.0 / (2.0 * math.sqrt(e_per_adu * white_adu))
        quant_step = max(1.0, float(math.floor(0.5 * shot_enc)))
    stored = np.round(encoded / quant_step).astype(np.uint16)

    demo_dir = Path(demo_dir)
    demo_dir.mkdir(parents=True, exist_ok=True)
    stem = _assign_stem(demo_dir, target_name)
    png = demo_dir / f"{stem}.png"
    if not cv2.imwrite(str(png), stored, [cv2.IMWRITE_PNG_COMPRESSION, 6]):
        raise OSError(f"failed to write {png}")

    meta = {
        "name": target_name,
        "image": png.name,
        "ra_hours": round(ra_hours, 6),
        "dec_deg": round(dec_deg, 6),
        "fov_deg": round(float(fov_deg), 6),
        "sky_time": sky_time.isoformat(timespec="seconds"),
        "total_exposure_s": float(total_exposure_s),
        "e_per_adu": float(e_per_adu),
        "read_noise_e": float(read_noise_e),
        "white_adu": round(white_adu, 1),
        "encoding_gamma": float(gamma),
        "input_gamma_removed": float(input_gamma),
        "quant_step": quant_step,
        "size": [int(bgr.shape[1]), int(bgr.shape[0])],
        "created": date.today().isoformat(),
    }
    yml = png.with_suffix(".yaml")
    yml.write_text(
        "# Demo image metadata -- written by build_demo_image(); see digital_eyepiece/demo.py\n"
        + yaml.safe_dump(meta, sort_keys=False)
    )
    size_mb = png.stat().st_size / 1e6
    log.info("Wrote %s (%.1f MB) and %s", png, size_mb, yml.name)
    if size_mb > _LARGE_FILE_MB:
        log.warning("%s is %.0f MB. Every rebuild of a committed demo adds its full "
                    "size to git history; consider Git LFS for images this large.",
                    png.name, size_mb)
    return png


def parse_ra_hours(ra: float | str) -> float:
    """RA as decimal hours or sexagesimal ``"05:35:17"`` / ``"5h35m17s"``."""
    hours = _parse_sexagesimal(ra)
    if not 0.0 <= hours < 24.0:
        hint = f" ({hours:g} degrees would be {hours / 15:.4f} h)" if hours < 360 else ""
        raise ValueError(f"RA must be in hours, 0-24; got {hours:g}{hint}")
    return hours


def parse_dec_deg(dec: float | str) -> float:
    """Dec as decimal degrees or sexagesimal ``"-05:23:28"`` / ``"-5d23m28s"``."""
    deg = _parse_sexagesimal(dec)
    if not -90.0 <= deg <= 90.0:
        raise ValueError(f"Dec must be between -90 and +90 degrees; got {deg:g}")
    return deg


# ---------------------------------------------------------------------------
# internals
# ---------------------------------------------------------------------------

def _parse_sexagesimal(value: float | str) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    sign = -1.0 if text.startswith("-") else 1.0
    parts = [p for p in re.split(r"[:hdms°'\"\s]+", text.lstrip("+-")) if p]
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"can't parse coordinate {value!r}")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        raise ValueError(f"can't parse coordinate {value!r}") from None
    return sign * sum(n / 60.0 ** i for i, n in enumerate(nums))


def _load_as_bgr(image: np.ndarray | str | Path, channel_order: str) -> np.ndarray:
    order = channel_order.upper()
    if order not in ("RGB", "BGR"):
        raise ValueError("channel_order must be 'RGB' or 'BGR'")
    if isinstance(image, (str, Path)):
        path = Path(image).expanduser()
        if path.suffix.lower() in (".tif", ".tiff"):
            import tifffile
            arr = tifffile.imread(str(path))
        else:
            arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if arr is None:
                raise ValueError(f"could not read {path}")
            order = "BGR"
    else:
        arr = np.asarray(image)

    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.moveaxis(arr, 0, -1)     # planar (3, H, W) TIFFs
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) colour image, got shape {arr.shape}")

    is_float = np.issubdtype(arr.dtype, np.floating)
    arr = arr.astype(np.float32)
    if is_float and float(arr.max()) <= 1.0:
        arr *= np.float32(65535.0)      # [0, 1] floats -> 16-bit DN scale
    if order == "RGB":
        arr = arr[:, :, ::-1]
    return np.ascontiguousarray(arr)


def _sky_time_from_meta(meta: dict) -> datetime:
    """Frozen sky time from the YAML, or the default for older files without one."""
    if "sky_time" in meta:
        t = datetime.fromisoformat(str(meta["sky_time"]))
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    return demo_sky_time(float(meta["ra_hours"]))


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "target"


def _assign_stem(demo_dir: Path, target_name: str) -> str:
    slug = _slug(target_name)
    existing = sorted(demo_dir.glob("*.yaml"))
    for yml in existing:
        m = re.fullmatch(r"(\d+)_(.+)", yml.stem)
        if m and m.group(2) == slug:
            return yml.stem
    numbers = [int(m.group(1)) for y in existing
               if (m := re.match(r"(\d+)_", y.stem))]
    return f"{max(numbers, default=0) + 1:02d}_{slug}"
