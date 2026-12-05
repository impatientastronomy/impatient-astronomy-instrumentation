# Demo images

Images used by `--demo` mode, which simulates a camera and mount so the app can be
tried with no hardware:

```bash
uv run python -m digital_eyepiece.main --demo --windowed      # first image
uv run python -m digital_eyepiece.main --demo 2 --windowed    # second image
uv run python -m digital_eyepiece.main --demo --accel 10      # 10x faster than real time
```

Each demo is a numbered pair: a 16-bit PNG holding one clean stacked image, and a
YAML file describing it (target, coordinates, field of view, camera noise model). The
number prefix sets the `--demo N` order.

## How the demo works

The demo camera (`astrocore/camera/demo_cam.py`) makes every frame from the stored
image. It:

- gives each frame its share of the stored signal: a 0.1 s frame of a 100 s stack
  gets 1/1000 of it
- adds shot noise and read noise from a camera model (default 0.25 e⁻/DN, 2 e⁻ read
  noise), so short frames are noisy and stacking cleans them up as a real camera would
- adds a small tracking drift
- pans the view when you slew the virtual mount

No calibration files are needed.

## A demo looks the same every time

The star and object labels, the horizon and SkyMap don't use the real time or your
configured location. They use a fixed site (38.44° N, 122.71° W) and a frozen clock:
the moment on 1 January 2000 when the demo's target crosses the meridian. A demo
therefore looks the same at 8 am or 8 pm, on any computer.

### Orienting a demo image

The overlay draws the sky with the zenith up. At the frozen time, that means:

- **Targets with Dec below +38.4°** (most targets, e.g. M42): build the image with
  **north up**.
- **Targets with Dec above +38.4°** (e.g. M31, M81): build it with **north down**,
  rotated 180°.

If the labels still don't line up, rotate your image in your editing software and
build it again.

### Moon demos

A demo whose target is named `Moon` places the Moon map at a fixed spot: wherever the
Moon was at its meridian crossing on 1 January 2000, as seen from the demo site. You
don't give RA/Dec. Give the Moon's diameter in pixels instead of a field of view:

```bash
uv run python utilities/build_demo_image.py moon.tif --target "Moon" \
    --total-exposure 0.01 --moon-diameter-px 1500
```

The image needs the Moon **centred** with **north up**, which is how the Moon map is
drawn. The Moon map turns on only when the Moon spans at least a third of the view's
width. A Moon that fills most of the image works well; otherwise, zoom in during the demo.

## Adding a demo image

Start from a calibrated stack that hasn't been stretched. A stack saved with a
simple gamma also works if you pass `--input-gamma`. Save it as a 16-bit or
32-bit float TIFF.

**The pixel values set the brightness.** After the gamma is removed
(`value ^ (1/input_gamma)`), each value is taken as camera DN summed over
`--total-exposure`. Don't rescale or normalise the stack: a dim-looking file is
correct if that's what the camera collected.

**The cleaner the stack, the better.** The demo adds all its own noise, so noise
already in the image just adds to it. The best input is a long, deep stack scaled
down to the brightness of the exposure you want to simulate. For example, take a
1-hour stack, scale it to the brightness of 100 s, and pass
`--total-exposure 100`. Then run:

```bash
uv run python utilities/build_demo_image.py stack.tif --target "M42" \
    --ra 05:35:17 --dec -05:23:28 --total-exposure 600 --fov 1.2
```

| Option | Meaning |
|---|---|
| `--ra`, `--dec` | Image centre. RA in hours (`05:35:17` or `5.588`), Dec in degrees (`-05:23:28` or `-5.39`). Not used for the Moon |
| `--total-exposure` | Total integration time of the stack, in seconds |
| `--fov` | Horizontal field of view of the input image, in degrees. Needed for labels to line up |
| `--input-gamma` | Gamma already applied to your image, e.g. `0.7` for a file saved as `DN^0.7`. It's undone first so the demo works from linear data (default 1.0 = already linear) |
| `--e-per-adu` | Simulated camera gain, electrons per DN (default 0.25) |
| `--read-noise-e` | Simulated read noise, electrons (default 2) |
| `--gamma` | Storage gamma (default 0.5). See below |
| `--moon-diameter-px` | Moon demos only, instead of `--fov`: the Moon's diameter in pixels |

From Python, call `digital_eyepiece.demo.build_demo_image(...)` with the same
arguments. List the existing demos with `--list`. Building a demo with an existing
target name replaces it and keeps its number.

### Image size

| Size | File | Notes |
|---|---|---|
| 2000×2000 | about 5 MB | Fast everywhere |
| 4000×4000 | about 20 MB | More detail to zoom into. Stacking takes about 0.8 s per frame on an Apple Silicon Mac and will be several times slower on a Pi |

Every rebuild of a committed image adds its full size to the git history. Settle on
the final version before committing large images, or use Git LFS.

### Why gamma 0.5

The demo has to cover about a 600:1 exposure range: from a 0.1 s streaming frame,
where only bright stars show, up to a minute of stacking, where the faint sky
matters. A linear 16-bit file can't hold both ends: either star cores clip or faint
sky loses precision. The image is therefore stored with gamma 0.5, and decoded back
to linear when it's loaded. Frames sent to the app are always linear, just like a
real camera's.

**The image must not be mirrored.** If labels come out mirrored, flip the image
before building.
