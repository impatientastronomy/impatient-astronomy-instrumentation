# Getting Started — From Zero to a Digital Eyepiece

This guide is a roadmap. It breaks the journey into small stages, each of which ends
with something working that you can try before you spend more money or time. If you
lose interest at any stage, you've lost very little.

Each stage links to the detailed instructions for that step. This page only tells you
**what to do, in what order, and how to know you're ready to move on.**

| Stage | What you do | Cost | Time |
|---|---|---|---|
| [1. Install](#stage-1--install-on-your-computer) | Clone and install the software on your Mac or PC | Free | ~15 min |
| [2. Demo](#stage-2--try-the-demo) | Run the app on built-in sample data | Free | ~10 min |
| [3. Camera](#stage-3--connect-a-camera-to-your-computer) | Buy an astronomy camera and run the app with it | Camera (~$200–500) | An evening |
| [4. Calibrate](#stage-4--set-up-and-calibrate-your-camera) | Give the camera an ID, configure it, capture darks and flats | Free | An evening |
| [5. Raspberry Pi](#stage-5--move-to-a-raspberry-pi-5) | Install on a Pi 5 and copy over your setup | Pi + SD card (~$220) | 1–2 hours |
| [6. Field test](#stage-6--test-the-pi-with-your-camera) | Run the Pi with your camera at the telescope | Free | A night out |
| [7. Build](#stage-7--build-the-full-digital-eyepiece) | Build the eyepiece enclosure | See BOM | A weekend |

Your work carries forward. The configuration and calibration files you create on your
computer in Stage 4 are copied to the Pi in Stage 5, so you won't have to redo them.

---

## Stage 1 — Install on your computer

**You need:** a Mac (Apple Silicon or Intel) or Windows 10/11 PC and an internet connection.

Follow **[mac_pc_setup.md](mac_pc_setup.md), steps 1–3**:

1. Install `uv` (the Python environment manager)
2. Clone this repository
3. Run `uv run python utilities/install.py`

The installer creates your data folder at `~/digital_eyepiece/` (with `cals/`,
`sessions/` and `images/` inside) and your personal configuration file at
`digital_eyepiece/config/configuration.yaml`.

**Ready to move on when:** the installer finishes without errors.

---

## Stage 2 — Try the demo

**You need:** nothing beyond Stage 1.

```bash
uv run python -m digital_eyepiece.main --demo --windowed
```

Demo mode simulates a camera and mount from a built-in image, so you can try the
interface without hardware. It doesn't need any calibration files or a configuration.

- Middle-click to switch from the live view to stacking, and watch the noise fall
  as frames accumulate
- Scroll to zoom, and try the menus and the star and object labels
- Save an image and open the gallery

`--demo 2`, `--demo 3` and so on choose other targets. `--accel 10` runs ten times
faster than real time. To list the available demos, run
`uv run python utilities/build_demo_image.py --list`.

**Ready to move on when:** you like what you see and want to try it on the real sky.

---

## Stage 3 — Connect a camera to your computer

**You need:** a USB astronomy camera and a telescope (or a camera lens) to attach it to.

### Choosing a camera

| Camera brand | Status |
|---|---|
| **ZWO ASI** (e.g. ASI676MC, the camera in the [BOM](digital_eyepiece_bom.csv)) | Supported. No driver install needed on Mac. On Windows, install ZWO ASI Studio once to get the USB driver. |
| QHY, Player One, ToupTek, SVBony, others | Not yet supported. See *Requesting a driver* below. |

If you want the easiest path, buy a ZWO ASI camera. A color camera ("MC" in the model
name) gives you color images.

### Requesting a driver for another camera

The software talks to cameras through a common interface (`astrocore/camera/base.py`),
so adding a new brand means writing one driver file. It does not require changing the
app. To request one, open a GitHub issue titled **"Camera driver request: \<brand\>
\<model\>"** and include:

- The camera's brand and exact model
- A link to the manufacturer's SDK download page (most brands publish one)
- Which computers you'll use it on (Mac Apple Silicon or Intel, Windows, Raspberry Pi)
- Whether you can test a development version with your camera

If you're comfortable with Python, you can write the driver yourself, using
`astrocore/camera/zwo_asi.py` as the example to follow. Contributions are welcome.

### Running with the camera

Plug the camera in and follow **[mac_pc_setup.md](mac_pc_setup.md), step 7**:

```bash
uv run python -m digital_eyepiece.main --windowed
```

If you have a supported mount, see step 6 of the same guide. Otherwise, add
`--vmount` so that features needing a mount still work.

**Ready to move on when:** you see a live image from your camera and can stack it.
The image won't be calibrated yet. Expect hot pixels and some vignetting.

---

## Stage 4 — Set up and calibrate your camera

**You need:** your camera on your computer, and a way to make a flat field (for example,
a tablet showing a blank white screen, or a white t-shirt over the telescope in daylight).

Do these steps in order. Each one depends on the one before it.

**4a. Give the camera an ID.** This stores a number (1–8) in the camera's own memory,
so the software recognizes it in any USB port. It also adds a starting entry for the
camera to your `configuration.yaml`.

```bash
uv run python utilities/set_camera_id.py 1
```

**4b. Edit `configuration.yaml`.** Set your latitude and longitude, plus the camera's
telescope focal length, Bayer pattern, and region of interest (`cam_size`). The table in
[mac_pc_setup.md, step 5](mac_pc_setup.md#5-edit-the-configuration-file) explains each field.

**4c. Capture darks.** Cover the telescope (lens cap on, no light at all), then run:

```bash
uv run python utilities/acquire_darks.py -e 0.0001 0.1 1 2 5 10
```

The `-e` values are exposure times in seconds. Always include `0.0001`. The flats step
needs that very short dark as its bias reference. Add any exposure times you plan to use.

**4d. Capture flats.** Point the telescope at an even light source and run:

```bash
uv run python utilities/acquire_flats.py -f 0
```

`-f 0` means "no filter". Capture flats again for each filter you use. Flats depend on
your telescope's optics, so redo them if you change the telescope or move the camera's
position on it.

Calibration files are saved in `~/digital_eyepiece/cals/`. They belong to the camera and
telescope, not to the computer, which is why Stage 5 can reuse them.

**Ready to move on when:** the live image no longer shows hot pixels or dark corners,
and the startup log shows no missing-calibration warnings.

---

## Stage 5 — Move to a Raspberry Pi 5

**You need:** a Raspberry Pi 5 with **8 GB** of RAM, the official 27 W power supply, an active
cooler, and a 32 GB or larger microSD card. Use any HDMI monitor for now. The eyepiece's
small display comes in Stage 7.

> **Why 8 GB?** Stacking full-resolution frames from a 12-megapixel camera uses about
> 3–4 GB at its peak, which would leave almost nothing free on a 4 GB Pi.

Follow **[pi_setup.md](pi_setup.md), steps 1–5** (flash the OS, update, install uv,
clone, run the installer).

Then copy your work from your computer. Run these on your **computer**, from the repo
folder, replacing `pi@astro-eye.local` with your Pi's username and hostname:

```bash
scp digital_eyepiece/config/configuration.yaml pi@astro-eye.local:~/impatient-astronomy-instrumentation/digital_eyepiece/config/
scp -r ~/digital_eyepiece/cals/ pi@astro-eye.local:~/digital_eyepiece/
```

Now you can skip the configuration and calibration steps in `pi_setup.md`. The one
exception: if you changed `cal_path`, `record_path` or `image_path` in your configuration
to a location that only exists on your computer, change them back to the defaults.

**Ready to move on when:** the app starts on the Pi with no calibration warnings.

---

## Stage 6 — Test the Pi with your camera

**You need:** the Pi, your camera, a monitor, and a mouse. Take them to the telescope.

Run the app from the desktop icon or with `uv run python -m digital_eyepiece.main`
(see [pi_setup.md, step 10](pi_setup.md#10-run-the-eyepiece-software)). Check that:

- The live view is responsive
- Stacking keeps up with your exposure time
- Your mount connects (see pi_setup.md step 6), if you have one

This is also a good time to set up the optional guest image-sharing hotspot
([pi_setup.md, step 11](pi_setup.md#11-optional-guest-image-sharing-hotspot)).

**Ready to move on when:** you've had a successful night of observing with the Pi.

---

## Stage 7 — Build the full digital eyepiece

**You need:** the parts in the bill of materials and access to a 3D printer.

- Parts list: **[digital_eyepiece_bom.csv](digital_eyepiece_bom.csv)**
- Assembly instructions: **[digital_eyepiece_assembly.pdf](digital_eyepiece_assembly.pdf)**
- CAD files: [`../hardware/cad/`](../hardware/cad/)

After assembly, finish the display and mouse steps in
[pi_setup.md (steps 8–9)](pi_setup.md#8-connect-the-display), and optionally set the app
to start on boot (step 12).

**Done!** Enjoy the view.
