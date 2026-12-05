"""
Sky background (light pollution) estimation: a plane fitted to low percentiles.

Over a field of a degree or less, light pollution is close to a plane. The
model is fitted without being pulled up by stars or a bright nebula:

  1. Take a low percentile of every row and every column. Stars and nebulae
     only add light, so a low percentile tracks the sky underneath them as
     long as some sky shows in that row or column.
  2. Fit a straight line to the row profile (vertical slope) and to the
     column profile (horizontal slope). Rows or columns that sit well above
     the line (e.g. crossing a nebula's core) are dropped and the line refit.
  3. Set the plane's level from the same low percentile of the whole image
     with the slopes removed.

A plane can't bulge under a central nebula, so subtracting it doesn't carve
a dark ring around bright targets, which the previous quadratic fit did.

Always fit the full camera frame (the stack), never a zoomed display crop:
the plane is only well determined over the whole field.
"""

import cv2
import numpy as np


def fit_sky_model(
    image: np.ndarray,
    percentile: float = 20.0,
    dwn_size: int = 400,
) -> np.ndarray:
    """
    Estimate the sky background of a float32 [0, 65535] image as a plane.

    image      : shape (H, W) or (H, W, C); each channel gets its own plane,
                 since light pollution has a colour of its own
    percentile : low percentile used for the row, column and level estimates
    dwn_size   : the fit runs on a copy whose longer side is at most this
                 (cheap; the result is a plane evaluated at full resolution)
    Returns: sky model of the same shape as image, float32
    """
    h, w = image.shape[:2]
    scale = dwn_size / max(h, w)
    small = image
    if scale < 1.0:
        small = cv2.resize(
            image, (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    # Normalised coordinates (0..1 across the frame) so slopes from the
    # downsampled fit apply directly at full resolution.
    y_full = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x_full = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    def plane(channel: np.ndarray) -> np.ndarray:
        level, bx, by = _fit_plane(channel.astype(np.float32), percentile)
        return np.float32(level) + np.float32(bx) * (x_full - 0.5) + np.float32(by) * (y_full - 0.5)

    if image.ndim == 3:
        return np.stack([plane(small[:, :, c]) for c in range(image.shape[2])], axis=2)
    return plane(small)


def _fit_plane(img: np.ndarray, percentile: float) -> tuple[float, float, float]:
    """(level at the frame centre, x slope, y slope) in units per frame width/height."""
    h, w = img.shape
    y = np.linspace(0.0, 1.0, h) - 0.5
    x = np.linspace(0.0, 1.0, w) - 0.5
    by = _robust_slope(y, np.percentile(img, percentile, axis=1))
    bx = _robust_slope(x, np.percentile(img, percentile, axis=0))
    level = np.percentile(img - (bx * x[None, :] + by * y[:, None]), percentile)
    return float(level), float(bx), float(by)


def _robust_slope(t: np.ndarray, profile: np.ndarray, k: float = 2.0) -> float:
    """Slope of a line fit to profile(t), refit once without points far above it."""
    slope, icpt = np.polyfit(t, profile, 1)
    resid = profile - (slope * t + icpt)
    mad = 1.4826 * np.median(np.abs(resid - np.median(resid)))
    keep = resid <= np.median(resid) + k * max(mad, 1e-6)
    if keep.sum() >= 2:
        slope, _ = np.polyfit(t[keep], profile[keep], 1)
    return float(slope)
