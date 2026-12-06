"""
DemoCamera — a simulated camera that turns one clean stacked image into a
stream of realistic, noisy raw frames.

Used by ``--demo`` so a new user can try the whole app (live view, stacking,
zoom, overlays) with no camera, no calibration files and no recorded session.

How a frame is made
-------------------
The *master* is a clean, linear, stacked image whose values are the signal,
in camera DN, collected over the stack's whole ``total_exposure_s`` (values
above 65535 are allowed: a frame of exposure ``t`` gets ``t / total_exposure_s``
of it). For each requested exposure ``t``:

1. **Geometry.** The frame is a crop of the master, slightly smaller than the
   master so a small random tracking drift (which gives the stacker's frame
   alignment real work to do) never shows the image edge. Slewing the virtual
   mount shifts the crop, so the view pans; anything beyond the master is
   plain sky. There is no field rotation: a demo runs for a minute or so, and
   the image orientation is fixed when the demo image is built.

2. **Signal.** Each pixel receives ``master * t / total_exposure_s`` DN.

3. **Noise.** Photon shot noise (Poisson in electrons, using the camera's
   ``e_per_adu``) plus read noise (``read_noise_e``), as one Gaussian draw.
   Short frames are dominated by read noise; stacking improves the image as
   sqrt(N) and converges on the master.

4. **Sensor.** Frames look as they do after dark subtraction, because the
   demo runs without calibration files: no readout offset by default, and
   negative noise is clipped at zero (as ``_subtract_dark`` does). The result
   is clipped to 16 bits
   and sampled into a Bayer mosaic so the app's normal debayer path runs.

Typical use::

    cam = DemoCamera(master, total_exposure_s=600, ra_hours=5.588, dec_deg=-5.39,
                     fov_deg=1.2, lat_deg=38.4, lon_deg=-122.7)
    with cam:
        cam.exposure_time = 5.0
        frame = cam.expose()
"""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Callable

import numpy as np

from astrocore.mount.coord import radec_to_altaz

from .base import (
    Camera,
    CameraInfo,
    ExposureStatus,
    Frame,
    FrameMeta,
)

#: Pixel size reported for the simulated sensor. Arbitrary but typical; the
#: focal length is derived from it so the field of view comes out right.
DEMO_PIXEL_SIZE_UM = 3.76

_BAYER_SITES = {
    # (row, col) of the R, B sites in the top-left 2x2 cell; the other two are G
    "RGGB": ((0, 0), (1, 1)),
    "BGGR": ((1, 1), (0, 0)),
    "GRBG": ((0, 1), (1, 0)),
    "GBRG": ((1, 0), (0, 1)),
}

PointingFn = Callable[[], "tuple[float, float] | None"]


def bayer_mosaic(image_bgr: np.ndarray, pattern: str) -> np.ndarray:
    """
    Sample a 3-channel image into a single-plane float32 Bayer mosaic.

    Channel placement is chosen so that FrameGrabber's ``_debayer(mosaic,
    pattern)`` returns the original channel order (B, G, R), which is what
    the display and JPEG-save code expect. (OpenCV's Bayer codes are named
    for a pixel offset from the top-left cell, so a sensor-true RGGB
    placement would come back with R and B swapped.)
    """
    if pattern not in _BAYER_SITES:
        raise ValueError(f"Unknown Bayer pattern {pattern!r}")
    (r_row, r_col), (b_row, b_col) = _BAYER_SITES[pattern]
    h, w = image_bgr.shape[:2]
    mosaic = np.array(image_bgr[:, :, 1], dtype=np.float32)
    # "R" sites carry channel 0 and "B" sites channel 2 -- see docstring.
    mosaic[r_row::2, r_col::2] = image_bgr[r_row::2, r_col::2, 0]
    mosaic[b_row::2, b_col::2] = image_bgr[b_row::2, b_col::2, 2]
    return mosaic


def _wrap180(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


class DemoCamera(Camera):
    """
    Simulated camera producing noisy raw frames from one clean master image.

    Parameters
    ----------
    master :
        float32 (H, W, 3) linear image in B, G, R channel order: the signal
        in DN summed over ``total_exposure_s``.
    total_exposure_s :
        Total integration the master's DN correspond to.
    e_per_adu :
        Camera conversion gain, electrons per DN (sets the shot noise).
    read_noise_e :
        Read noise per frame, in electrons.
    ra_hours, dec_deg :
        Centre of the master image.
    fov_deg :
        Horizontal field of view of the master image.
    lat_deg, lon_deg :
        Observer site, used to turn mount slews into image offsets.
        Must match the site the overlay uses. Sky positions are computed at
        ``astrocore.skyclock.now()``, which ``--demo`` freezes.
    t_accel :
        Time acceleration. 5 s exposures complete in 5/t_accel s of wall time.
    pointing :
        Optional callable returning the current mount (ra_hours, dec_deg),
        or None when no mount is connected (view stays on the target).
    max_drift_px :
        Largest tracking drift, in pixels; the frame is this much smaller
        than the master on every side.
    offset_adu :
        Readout offset added to every frame. Default 0: frames look as they
        do after dark subtraction, which the demo can't do itself.
    """

    def __init__(
        self,
        master: np.ndarray,
        *,
        total_exposure_s: float,
        ra_hours: float,
        dec_deg: float,
        fov_deg: float,
        lat_deg: float,
        lon_deg: float,
        t_accel: float = 1.0,
        bayer_pattern: str = "RGGB",
        pointing: PointingFn | None = None,
        name: str = "Demo",
        e_per_adu: float = 0.25,
        read_noise_e: float = 2.0,
        offset_adu: float = 0.0,
        max_drift_px: int = 16,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if master.ndim != 3 or master.shape[2] != 3:
            raise ValueError(f"master must be (H, W, 3), got {master.shape}")
        if total_exposure_s <= 0 or e_per_adu <= 0:
            raise ValueError("total_exposure_s and e_per_adu must be positive")

        self._master = np.ascontiguousarray(master, dtype=np.float32)
        self._total_exposure_s = float(total_exposure_s)
        self._e_per_adu  = float(e_per_adu)
        self._read_noise_adu = float(read_noise_e) / self._e_per_adu
        self._ra_hours = float(ra_hours)
        self._dec_deg  = float(dec_deg)
        self._fov_deg  = float(fov_deg)
        self._lat = float(lat_deg)
        self._lon = float(lon_deg)
        self._t_accel  = float(t_accel)
        self._pattern  = bayer_pattern
        self._offset_adu = float(offset_adu)
        self._max_drift  = int(max_drift_px)
        self._rng = np.random.default_rng(seed)
        self.pointing: PointingFn | None = pointing
        self.name = name

        # Sky background per channel: fill for areas off the master.
        bg = np.median(self._master[::4, ::4].reshape(-1, 3), axis=0)
        self._bg_bgr = bg.astype(np.float32)

        h, w = self._master.shape[:2]
        self._out_h = (h - 2 * self._max_drift) & ~1   # even, so the Bayer
        self._out_w = (w - 2 * self._max_drift) & ~1   # mosaic tiles exactly
        if min(self._out_h, self._out_w) < 64:
            raise ValueError("master image is too small for a demo")

        self.exposure_time: float = 1.0
        self.gain:   int = 0
        self.offset: int = int(offset_adu)
        self.bin:    int = 1

        self._drift = np.zeros(2, dtype=int)
        self._t_exp: float = float("inf")
        self._exp_started_s: float = 1.0
        self._info: CameraInfo | None = None

    # -- derived optics -----------------------------------------------------

    @property
    def fov_deg(self) -> float:
        """Horizontal field of view of the frames this camera produces."""
        return self._fov_deg * self._out_w / self._master.shape[1]

    @property
    def focal_length_mm(self) -> float:
        """Focal length that gives ``fov_deg`` with DEMO_PIXEL_SIZE_UM pixels."""
        sensor_mm = DEMO_PIXEL_SIZE_UM * self._out_w / 1000.0
        return sensor_mm / (2.0 * math.tan(math.radians(self.fov_deg) / 2.0))

    @property
    def target_radec(self) -> tuple[float, float]:
        return self._ra_hours, self._dec_deg

    # -- connection lifecycle ---------------------------------------------

    def connect(self) -> None:
        self._info = CameraInfo(
            model=f"Demo camera ({self.name})",
            usb_index=0,
            sensor_width_px=self._out_w,
            sensor_height_px=self._out_h,
            pixel_size_um=DEMO_PIXEL_SIZE_UM,
            bit_depth=16,
            camera_id=0,
            bayer_pattern=self._pattern,
        )
        self._t_exp = float("inf")
        self._connected = True

    def disconnect(self) -> None:
        self._t_exp = float("inf")
        self._connected = False

    @property
    def info(self) -> CameraInfo:
        self._require_connected()
        assert self._info is not None
        return self._info

    # -- non-blocking imaging primitives -------------------------------------

    def start_exposure(self, is_dark: bool = False) -> None:
        self._require_connected()
        self._exp_started_s = float(self.exposure_time)
        self._t_exp = time.monotonic() + self._exp_started_s / self._t_accel

    @property
    def exposure_status(self) -> ExposureStatus:
        if self._t_exp == float("inf"):
            return ExposureStatus.IDLE
        if time.monotonic() >= self._t_exp:
            return ExposureStatus.SUCCESS
        return ExposureStatus.WORKING

    def read_frame(self) -> Frame:
        self._require_connected()
        exposure_s = self._exp_started_s
        data = self.render(exposure_s)       # sky geometry uses the sky clock
        self._t_exp = float("inf")
        return Frame(data=data, meta=self._build_meta(exposure_s, datetime.now(tz=timezone.utc)))

    def abort(self) -> None:
        self._t_exp = float("inf")

    # -- simulation -----------------------------------------------------------

    def render(self, exposure_s: float, t: datetime | None = None) -> np.ndarray:
        """Produce one raw uint16 Bayer frame for an exposure of ``exposure_s``."""
        mosaic = bayer_mosaic(self._view(t), self._pattern)

        # Signal in DN for this exposure.
        mosaic *= np.float32(exposure_s / self._total_exposure_s)
        np.maximum(mosaic, 0.0, out=mosaic)

        # Shot noise (variance = signal / e_per_adu, in DN^2) plus read noise,
        # added in quadrature so one Gaussian draw covers both.
        std = mosaic * np.float32(1.0 / self._e_per_adu)
        std += np.float32(self._read_noise_adu ** 2)
        np.sqrt(std, out=std)

        noise = self._rng.standard_normal(mosaic.shape, dtype=np.float32)
        noise *= std
        mosaic += noise
        mosaic += np.float32(self._offset_adu)
        np.clip(mosaic, 0.0, 65535.0, out=mosaic)
        return mosaic.astype(np.uint16)

    def _view(self, t: datetime | None) -> np.ndarray:
        """The master cropped to the current field of view (float32 BGR)."""
        h, w = self._master.shape[:2]
        deg_per_px = self._fov_deg / w

        # Offset of the target from the mount pointing, in pixels.
        dx = dy = 0
        pointing = self.pointing() if self.pointing is not None else None
        if pointing is not None:
            p_ra, p_dec = pointing
            t_alt, t_az = radec_to_altaz(self._ra_hours, self._dec_deg, self._lat, self._lon, t)
            p_alt, p_az = radec_to_altaz(p_ra, p_dec, self._lat, self._lon, t)
            dx = round(_wrap180(t_az - p_az) * math.cos(math.radians(p_alt)) / deg_per_px)
            dy = round(-(t_alt - p_alt) / deg_per_px)

        # Tracking drift: bounded random walk in whole pixels.
        self._drift += self._rng.integers(-1, 2, 2)
        np.clip(self._drift, -self._max_drift, self._max_drift, out=self._drift)

        # Top-left corner of the crop in master coordinates. The target sits
        # dx right / dy down of the frame centre, so the crop moves opposite.
        y0 = (h - self._out_h) // 2 - dy + int(self._drift[1])
        x0 = (w - self._out_w) // 2 - dx + int(self._drift[0])
        y1, x1 = y0 + self._out_h, x0 + self._out_w
        if y0 >= 0 and x0 >= 0 and y1 <= h and x1 <= w:
            return self._master[y0:y1, x0:x1]          # no copy

        out = np.empty((self._out_h, self._out_w, 3), dtype=np.float32)
        out[:] = self._bg_bgr
        sy0, sx0 = max(y0, 0), max(x0, 0)
        sy1, sx1 = min(y1, h), min(x1, w)
        if sy0 < sy1 and sx0 < sx1:
            out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = self._master[sy0:sy1, sx0:sx1]
        return out

    def _build_meta(self, exposure_s: float, t: datetime) -> FrameMeta:
        info = self.info
        ra, dec = (self.pointing() if self.pointing is not None else None) \
            or (self._ra_hours, self._dec_deg)
        return FrameMeta(
            camera_id=info.camera_id,
            camera_model=info.model,
            timestamp=t,
            exposure_seconds=exposure_s,
            gain=self.gain,
            offset=self.offset,
            binning=1,
            temperature_c=None,
            bayer_pattern=info.bayer_pattern,
            roi_x=0, roi_y=0, roi_width=self._out_w, roi_height=self._out_h,
            pixel_size_um=info.pixel_size_um,
            telescope_description=self.meta.telescope_description,
            focal_length_mm=self.meta.focal_length_mm or self.focal_length_mm,
            RA=ra * 15.0,
            Dec=dec,
            Lat=self._lat,
            Lon=self._lon,
            extras={"demo": self.name},
        )
