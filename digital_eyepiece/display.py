"""
Display utilities for the digital eyepiece.

Converts raw uint16 numpy frames to pygame Surfaces for rendering.
"""

import numpy as np
import pygame


#: Largest amplification of a 16-bit frame for display. At 2000x, any pixel
#: above ~33 DN is already full white, so the display is never dominated by
#: the frame's lowest bits.
MAX_AMPLIFICATION = 2000.0

#: Largest displayed noise, as a fraction of full scale (1 sigma).
MAX_NOISE_FRAC = 0.2


def stretch_to_uint8(
    image: np.ndarray,
    lo_pct: float = 0.5,
    hi_pct: float = 99.5,
    brightness: float = 1.0,
    max_amplification: float = MAX_AMPLIFICATION,
    max_noise_frac: float = MAX_NOISE_FRAC,
) -> np.ndarray:
    """
    Percentile stretch a uint16 image to uint8 for display.

    Works on 2-D (mono) or 3-D (H×W×C) arrays.  The percentiles are computed
    over all pixels so colour channels are scaled consistently.
    brightness is a separate, user-controlled multiplier applied on top.

    The histogram stretch (lo..hi percentiles to 0..255) is limited so a
    faint, noisy frame isn't blown up into bright full-contrast noise:

    - max_amplification : the 16-bit signal is amplified at most this much
      (2000x maps 33 DN to full scale).
    - max_noise_frac : the frame's noise, once stretched, is at most this
      fraction of full scale.
    """
    lo = float(np.percentile(image, lo_pct))
    hi = float(np.percentile(image, hi_pct))
    gain = min(
        255.0 / max(hi - lo, 1e-6),
        max_amplification * 255.0 / 65535.0,
        max_noise_frac * 255.0 / max(estimate_noise(image), 1e-6),
    )
    clipped = np.clip(image.astype(np.float32), lo, None)
    scaled = np.clip((clipped - lo) * gain * brightness, 0.0, 255.0)
    return scaled.astype(np.uint8)


def estimate_noise(image: np.ndarray, row_step: int = 8) -> float:
    """
    Per-pixel noise (sigma, in the image's units) from the green channel.

    Uses the MAD of differences between pixels two apart along a row: same
    Bayer site type after debayering, and smooth structure cancels out.
    Every ``row_step``-th row is used, which is plenty and keeps it cheap.
    """
    g = image[::row_step, :, 1] if image.ndim == 3 else image[::row_step]
    d = np.diff(g.astype(np.float32)[:, ::2], axis=1)
    mad = float(np.median(np.abs(d - np.median(d))))
    return 1.4826 * mad / np.sqrt(2.0)


def to_surface(image: np.ndarray) -> pygame.Surface:
    """
    Convert a uint8 numpy array to a pygame Surface.

    Accepts:
      - H×W      → greyscale, displayed as RGB
      - H×W×3    → BGR (from cv2 debayer), converted to RGB
    """
    if image.ndim == 2:
        # Mono: broadcast to RGB
        rgb = np.stack([image, image, image], axis=2)
    else:
        # cv2 returns BGR; pygame wants RGB
        rgb = image[:, :, ::-1].copy()

    # pygame.surfarray expects (W, H, 3) with C-contiguous memory
    transposed = np.ascontiguousarray(rgb.transpose(1, 0, 2))
    return pygame.surfarray.make_surface(transposed)
