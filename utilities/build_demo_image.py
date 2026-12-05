#!/usr/bin/env python3
"""
build_demo_image.py — Turn a stacked image into a demo image for --demo mode.

The input should be a calibrated, unstretched colour stack, 2000-4000 pixels
wide, saved as a 16-bit or 32-bit float TIFF, or a 16-bit PNG. Its values (after
undoing --input-gamma) are camera DN summed over --total-exposure. The output is
a numbered PNG + YAML pair in digital_eyepiece/demo_images/ (gamma-encoded;
roughly 5 MB at 2000x2000, up to ~20 MB at 4000x4000).

    uv run python -m digital_eyepiece.main --demo       # first demo image
    uv run python -m digital_eyepiece.main --demo 2     # second, etc.

Usage
-----
    uv run python utilities/build_demo_image.py stack.tif --target "M42" \\
        --ra 05:35:17 --dec -05:23:28 --total-exposure 600 --fov 1.2

    # Moon: no RA/Dec (the Moon map sits at a fixed spot); give the Moon's
    # diameter in pixels instead of --fov. Image: Moon centred, north up.
    uv run python utilities/build_demo_image.py moon.tif --target "Moon" \\
        --total-exposure 0.01 --moon-diameter-px 1500

    uv run python utilities/build_demo_image.py --list

Building a demo with the same --target name as an existing one replaces it
and keeps its number. To reorder demos, rename the file pairs' number prefixes.
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from digital_eyepiece.demo import (
    DEFAULT_E_PER_ADU,
    DEFAULT_READ_NOISE_E,
    DEMO_DIR,
    build_demo_image,
    is_moon,
    list_demos,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image", nargs="?", help="Stacked image (16-bit TIFF or PNG)")
    p.add_argument("--target", help='Target name, e.g. "M42"')
    p.add_argument("--ra", help="Image-centre RA: decimal hours or HH:MM:SS")
    p.add_argument("--dec", help="Image-centre Dec: decimal degrees or +DD:MM:SS")
    p.add_argument("--total-exposure", type=float, metavar="SECONDS",
                   help="Total integration time of the stack")
    p.add_argument("--moon-diameter-px", type=float, metavar="PIXELS",
                   help="Moon demos only, instead of --fov: the Moon's diameter in the image")
    p.add_argument("--fov", type=float, metavar="DEGREES",
                   help="Horizontal field of view of the image")
    p.add_argument("--input-gamma", type=float, default=1.0,
                   help="Gamma already applied to the input (e.g. 0.7); undone before "
                        "building. Default 1.0 = input is linear")
    p.add_argument("--e-per-adu", type=float, default=DEFAULT_E_PER_ADU, metavar="E",
                   help=f"Simulated camera gain, electrons per DN (default {DEFAULT_E_PER_ADU})")
    p.add_argument("--read-noise-e", type=float, default=DEFAULT_READ_NOISE_E, metavar="E",
                   help=f"Simulated read noise, electrons (default {DEFAULT_READ_NOISE_E})")
    p.add_argument("--gamma", type=float, default=0.5,
                   help="Storage gamma (default 0.5; 1.0 = linear). Frames sent to "
                        "the app are always linear.")
    p.add_argument("--bgr", action="store_true",
                   help="TIFF channels are B,G,R rather than R,G,B")
    p.add_argument("--demo-dir", type=Path, default=DEMO_DIR,
                   help=f"Output folder (default {DEMO_DIR})")
    p.add_argument("--list", action="store_true", help="List existing demo images and exit")
    return p.parse_args(_join_negative_coords(_strip_stray_spaces(sys.argv[1:])))


def _strip_stray_spaces(argv: list[str]) -> list[str]:
    """
    Forgive a "\\" typed mid-line (meant as a line continuation): the shell
    turns "\\ --ra" into the argument " --ra", or a lone "\\ " into " ".
    Strip surrounding spaces and drop arguments that are only spaces.
    """
    return [a.strip() for a in argv if a.strip()]


def _join_negative_coords(argv: list[str]) -> list[str]:
    """
    argparse reads "--dec -05:23:28" as two flags because the value starts
    with "-". Rewrite it as "--dec=-05:23:28" so either spelling works.
    """
    out: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] in ("--ra", "--dec") and i + 1 < len(argv) and argv[i + 1].startswith("-"):
            out.append(f"{argv[i]}={argv[i + 1]}")
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _parse_args()

    if args.list:
        demos = list_demos(args.demo_dir)
        if not demos:
            print(f"No demo images in {args.demo_dir}")
        for d in demos:
            size_mb = d.image_path.stat().st_size / 1e6
            w, h = yaml.safe_load(d.image_path.with_suffix(".yaml").read_text()).get(
                "size", ["?", "?"])
            print(f"--demo {d.index}: {d.name:<20} RA {d.ra_hours:7.4f} h  "
                  f"Dec {d.dec_deg:+8.4f}°  FOV {d.fov_deg:.2f}°  "
                  f"{w}x{h}  {d.total_exposure_s:g} s total  ({size_mb:.1f} MB)")
        return

    moon = args.target is not None and is_moon(args.target)
    required = [("image", args.image), ("--target", args.target),
                ("--total-exposure", args.total_exposure)]
    if moon:
        if args.fov is None and args.moon_diameter_px is None:
            required.append(("--fov or --moon-diameter-px", None))
    else:
        required += [("--ra", args.ra), ("--dec", args.dec), ("--fov", args.fov)]
    missing = [flag for flag, val in required if val is None]
    if missing:
        sys.exit(f"Missing required argument(s): {', '.join(missing)}  (see --help)")

    try:
        png = build_demo_image(
            args.image, args.total_exposure, args.target, args.ra, args.dec,
            fov_deg=args.fov,
            moon_diameter_px=args.moon_diameter_px,
            e_per_adu=args.e_per_adu,
            read_noise_e=args.read_noise_e,
            input_gamma=args.input_gamma,
            gamma=args.gamma,
            channel_order="BGR" if args.bgr else "RGB",
            demo_dir=args.demo_dir,
        )
    except (ValueError, OSError) as exc:
        sys.exit(f"Error: {exc}")

    demo = next(d for d in list_demos(args.demo_dir) if d.image_path == png)
    n = demo.index
    print(f"Sky frozen at {demo.sky_time:%Y-%m-%d %H:%M} UTC; target at "
          f"RA {demo.ra_hours:.4f} h, Dec {demo.dec_deg:+.3f}°, FOV {demo.fov_deg:.3f}°")
    print(f"\nRun it with:  uv run python -m digital_eyepiece.main --demo {n} --windowed")


if __name__ == "__main__":
    main()
