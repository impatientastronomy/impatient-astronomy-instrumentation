"""
Standalone image-processing utilities for stretching and tonal adjustment.

All functions operate on float32 images in the [0, 65535] range (matching
raw camera ADU scale) unless otherwise noted. This preserves the calibrated
constants from the original MATLAB implementation without rescaling.
"""

import numpy as np
import cv2


def gamma_correct(image: np.ndarray, gamma: float) -> np.ndarray:
    """Apply gamma to a float32 [0, 65535] image. Clips negatives before power."""
    return np.clip(image, 0.0, None) ** gamma


def sky_coefficient(t_accum: float) -> float:
    """Sky-subtraction strength: ramps 0 → 1 over ~30 s, starting after t = 3 s."""
    return float(max(0.0, 1 - np.exp(-(t_accum - 3.0) / 10.0)))


def saturation_coefficient(t_accum: float) -> float:
    """Saturation multiplier: ramps 1 → 2 starting around t = 7 s."""
    return float(max(1.0, min(2, 2 - np.exp(-(t_accum - 7.0) / 4.0))))


def auto_brightness(
    imdat: np.ndarray,
    gamma: float,
    skyco: float,
    n_frames: int = 1,
    max_samples: int = 500_000,
) -> float:
    """
    Compute a brightness gain for a gamma-corrected [0, 65535] image.

    Applies the tighter of two constraints:
      - post-gamma noise  ≤ MAX_NOISE_FRAC of full scale (65535)
      - post-gamma, sky-subtracted mean ≤ MAX_MEAN_FRAC of full scale

    imdat    : float32 [0, 65535], pre-gamma stack (before sky subtraction):
               the *mean* of n_frames frames
    skyco    : sky coefficient — used to estimate the sky-subtracted mean
    n_frames : frames averaged into imdat. The mean's noise falls as
               1/sqrt(n_frames), so the allowed gain grows as the stack
               deepens and the image gets brighter over time (the MATLAB
               original got the same effect by working on the sum).
    max_samples : median/mean are estimated from a strided subsample once the
        image exceeds this many pixels, rather than every pixel. np.median in
        particular requires a sort/selection pass, which is costly at full
        sensor resolution (this runs every accepted stacked frame, on the
        main thread) for no real gain in accuracy over a representative
        subset -- same reasoning as fit_sky_model's downsample.
    Returns: gain to multiply against gamma_correct(imdat, gamma)
    """
    MAX_NOISE_FRAC = 0.07
    MAX_MEAN_FRAC = 0.2

    if imdat.size > max_samples:
        stride = max(1, int(round((imdat.size / max_samples) ** 0.5)))
        sample = imdat[::stride, ::stride]
    else:
        sample = imdat

    median_val = float(np.median(sample))
    mean_val = float(np.mean(sample))

    # Poisson noise of one frame, sqrt(median/4), reduced by averaging
    # n_frames frames; gamma-compressed
    nval = max(1e-6, ((median_val / 4.0 / max(n_frames, 1)) ** 0.5) ** gamma)
    # Sky-subtracted mean, gamma-compressed
    mval = max(1e-6, ((1.0 - skyco) * mean_val) ** gamma)

    return min(65535.0 * MAX_NOISE_FRAC / nval, 65535.0 * MAX_MEAN_FRAC / mval)


def limit_extended_saturation(
    image: np.ndarray, region_px: int = 71, dwn_size: int = 400,
) -> float:
    """
    Gain (<= 1) that keeps extended bright regions below full scale.

    Finds the brightest region_px x region_px area in the green channel
    (a grey erosion, so single stars and small cores don't count) and
    returns the factor that brings it down to 65535. Runs on a copy
    downsampled to dwn_size on its longer side.

    image : processed float32 image, may exceed 65535
    """
    g = image[:, :, 1] if image.ndim == 3 else image
    h, w = g.shape
    scale = min(1.0, dwn_size / max(h, w))
    if scale < 1.0:
        g = cv2.resize(g, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    k = max(1, round(region_px * scale))
    peak = float(cv2.erode(g, np.ones((k, k), np.uint8)).max())
    return min(1.0, 65535.0 / peak) if peak > 0 else 1.0


def saturation_fraction(image: np.ndarray, threshold: int = 65000) -> float:
    """Fraction of pixels at or above threshold. Used for auto-exposure decisions."""
    return float(np.sum(image >= threshold)) / image.size


def adjust_saturation(image: np.ndarray, satco: float) -> np.ndarray:
    """
    Scale the saturation channel of a BGR float32 [0, 65535] image.

    satco = 1.0 → no change; satco = 2.0 → double saturation.
    Normalizes to [0, 1] for the HLS conversion, then restores the original scale.
    """
    norm = (image / 65535.0).astype(np.float32)
    hls = cv2.cvtColor(norm, cv2.COLOR_BGR2HLS)
    hls[:, :, 2] = np.clip(hls[:, :, 2] * satco, 0.0, 1.0)
    return (cv2.cvtColor(hls, cv2.COLOR_HLS2BGR) * 65535.0).astype(np.float32)
