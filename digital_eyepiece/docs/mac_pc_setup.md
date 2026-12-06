# Mac / Windows Setup — Digital Eyepiece

This guide walks through installing and running the digital eyepiece software on a Mac
or Windows PC.  This is the recommended path for development, testing with a virtual
camera, and verifying hardware before deploying to a Raspberry Pi.

---

## What you need

- Mac (Apple Silicon or Intel) or Windows 10/11 PC
- An astronomy camera connected via USB (optional: see [Running without a camera](#9-running-without-a-camera-demo-and-vcam))
- Internet connection during setup

### Which cameras work

| Camera brand | Status |
|---|---|
| **ZWO ASI** (e.g. ASI676MC, the camera in the [BOM](digital_eyepiece_bom.csv)) | Supported. No driver install needed on Mac. On Windows, install ZWO ASI Studio once to get the USB driver. |
| QHY, Player One, ToupTek, SVBony, others | Not yet supported. See *Requesting a driver* below. |

For the easiest path, buy a ZWO ASI camera. A colour camera ("MC" in the model name)
gives you colour images.

**Requesting a driver for another camera.** The software talks to cameras through a
common interface (`astrocore/camera/base.py`), so adding a brand means writing one
driver file, without changing the app. To request one, open a GitHub issue titled
**"Camera driver request: \<brand\> \<model\>"** and include:

- The camera's brand and exact model
- A link to the manufacturer's SDK download page (most brands publish one)
- Which computers you'll use it on (Mac Apple Silicon or Intel, Windows, Raspberry Pi)
- Whether you can test a development version with your camera

If you're comfortable with Python, you can write the driver yourself, using
`astrocore/camera/zwo_asi.py` as the example. Contributions are welcome.

---

## 1. Install uv (Python package manager)

The project uses [uv](https://docs.astral.sh/uv/) to manage its Python environment.

**Mac:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
Open a new terminal so that the `uv` command is on your PATH.

**Windows (PowerShell):**
```powershell
winget install --id=astral-sh.uv
```
Or:
```powershell
irm https://astral.sh/uv/install.ps1 | iex
```

Verify on any platform:
```bash
uv --version
```

---

## 2. Clone the repository

This needs `git`. On a Mac, the first `git` command offers to install Apple's command
line tools if they're missing; accept, then run the command again. On Windows, install
git with `winget install --id Git.Git`, then open a new PowerShell window.

**Mac / Linux:**
```bash
cd ~
git clone https://github.com/impatientastronomy/impatient-astronomy-instrumentation.git
cd impatient-astronomy-instrumentation
```

**Windows (PowerShell):**
```powershell
cd $HOME
git clone https://github.com/impatientastronomy/impatient-astronomy-instrumentation.git
cd impatient-astronomy-instrumentation
```

---

## 3. Run the install script

A single script installs Python dependencies and sets up your data directory.

**Mac:**
```bash
uv run python utilities/install.py
```

**Windows (PowerShell):**
```powershell
uv run python utilities\install.py
```

> **Note:** Always use `uv run python` rather than bare `python` or `python3`.  If you
> have pyenv, conda, or another version manager installed, bare `python` will go through
> that tool's shim and may fail if the pinned version isn't installed.  `uv run` bypasses
> all of that and uses uv's own managed Python.

The script:
- Installs all Python packages via `uv sync`
- Creates `~/digital_eyepiece/{cals,sessions,images}/`
- Copies `digital_eyepiece/config/configuration-example.yaml` to
  `digital_eyepiece/config/configuration.yaml` (in the repo, already gitignored)
  if no configuration file exists there yet
- **Mac only:** fixes a libSDL2 conflict between opencv and pygame

It is safe to run more than once — each step checks whether it has already been applied.

---

## 4. Find your camera ID

Connect the camera via USB and run:

**Mac:**
```bash
uv run python -c "from astrocore.camera.zwo_asi import list_cameras; print(list_cameras())"
```

**Windows (PowerShell):**
```powershell
uv run python -c "from astrocore.camera.zwo_asi import list_cameras; print(list_cameras())"
```

This prints each connected camera's model, USB index, and camera ID (stored in the
camera's EEPROM).  If the camera ID shows `0`, assign one (1–8). The ID is stored in
the camera itself, so the software recognizes it in any USB port. This also adds a
starting entry for the camera to your configuration file:

```bash
uv run python utilities/set_camera_id.py 1
```

---

## 5. Edit the configuration file

The configuration file lives inside the repository at `digital_eyepiece/config/configuration.yaml`
(gitignored — safe to edit without affecting version control).

Open it in a text editor:

**Mac:**
```bash
open -e digital_eyepiece/config/configuration.yaml
```
Or use any editor (`nano`, VS Code, etc.):
```bash
code digital_eyepiece/config/configuration.yaml
```

**Windows:**
```powershell
notepad "digital_eyepiece\config\configuration.yaml"
```

Key fields to set:

| Field | What to change |
|---|---|
| `latitude` / `longitude` | Your observing location in decimal degrees |
| `mount_driver` | Driver module for your mount (e.g. `zwo_am5`), or leave blank if no mount |
| `cameras."primary".id` | The camera ID from step 4 |
| `cameras."primary".focal_length_mm` | Focal length of your telescope in mm |
| `cameras."primary".cam_size` | `[width, height]` of the ROI, or `[-1, -1]` for full sensor |
| `cameras."primary".pattern` | Bayer pattern for your sensor (e.g. `GBRG`, `RGGB`) |
| `cameras."primary".telescope_description` | A short label used in saved file metadata |

**Paths** (`cal_path`, `record_path`, `image_path`) default to subdirectories of
`~/digital_eyepiece/` — no changes needed unless you want data elsewhere.

See `digital_eyepiece/config/configuration-example.yaml` for a fully commented reference.

---

## 6. Capture calibration frames (darks and flats)

Calibration removes hot pixels (darks) and vignetting and dust shadows (flats). The app
runs without it, but the image looks much better with it. Do darks before flats.

**Darks.** Cover the telescope (lens cap on, no light at all), then run:

```bash
uv run python utilities/acquire_darks.py -e 0.0001 0.1 1 2 5 10
```

The `-e` values are exposure times in seconds. Always include `0.0001`: the flats
step uses that very short dark as its bias reference. Add any other exposure times
you plan to use.

**Flats.** Point the telescope at an even light source (for example, a tablet showing
a blank white screen, or a white t-shirt over the telescope in daylight), then run:

```bash
uv run python utilities/acquire_flats.py -f 0
```

`-f 0` means "no filter". Capture flats again for each filter you use. Flats depend on
the optics, so redo them if you change the telescope or move the camera on it.

Calibration files are saved in `~/digital_eyepiece/cals/`. They belong to the camera and
telescope, not the computer, so you can copy them to a Raspberry Pi later (see
`pi_setup.md`, step 7) instead of capturing them again.

---

## 7. Connect to the mount (optional)

The ZWO AM5 (and similar mounts) broadcasts a WiFi hotspot.  The eyepiece software
connects to it at a fixed IP address (`192.168.4.1`) — no configuration needed beyond
having your computer on that network.

Click the WiFi icon in the menu bar (Mac) or taskbar (Windows) and select the mount's
hotspot (e.g. `ZWO-AM5-XXXXXX`).  Your internet connection will drop while connected
to the mount — this is expected and fine for testing.

To test mount-related features without a physical mount, use `--vmount` when launching
the app (see [Running without a camera](#9-running-without-a-camera-demo-and-vcam)).

> On the Raspberry Pi, a dedicated USB WiFi dongle handles the mount connection
> automatically so the Pi can stay on the home network at the same time.  That
> dongle-based setup is not needed on a Mac or PC used for development.

---

## 8. Run the app

From the repository root:

**Mac:**
```bash
uv run python -m digital_eyepiece.main
```

**Windows (PowerShell):**
```powershell
uv run python -m digital_eyepiece.main
```

The application opens fullscreen by default.  To run in a window (recommended during
development):

```bash
uv run python -m digital_eyepiece.main --windowed
```

The ZWO camera connects automatically.  If no camera is found, an alert is shown.

**To exit:** press `Q` or `Escape`.

---

## 9. Running without a camera (demo and vcam)

**Demo mode** is the easiest way to try the app. It simulates a camera and mount from a
built-in demo image, and needs no hardware, calibration files or configuration:

```bash
uv run python -m digital_eyepiece.main --demo --windowed        # first demo image
uv run python -m digital_eyepiece.main --demo 2 --windowed      # second demo image
```

Add `--accel 10` to run ten times faster than real time. See
`digital_eyepiece/demo_images/README.md` to add your own demo images.

**Session replay (vcam)** is mainly for development. It replays a session you recorded
yourself:

```bash
uv run python -m digital_eyepiece.main --vcam <SessionFolderName>
```

The session folder must be inside `~/digital_eyepiece/sessions/` (or the `record_path`
set in your configuration file).  Use `--vmount` alongside `--vcam` to simulate a
connected mount:

```bash
uv run python -m digital_eyepiece.main --vcam <SessionFolderName> --vmount
```

---

## 10. View saved images (gallery server)

When you save an image (Action Menu → Save), the software:

1. Writes a JPEG to `~/digital_eyepiece/images/` (or your configured `image_path`)
2. Automatically opens the gallery in your default browser at `http://localhost:8080`
3. Shows a QR code on screen — scan it with a phone on the same WiFi network to view
   images there too

The gallery page lists all saved images in reverse chronological order and
auto-refreshes every 15 seconds.

> On the Raspberry Pi the QR code is a WiFi join code for the dedicated guest hotspot.
> On Mac and Windows it encodes the gallery URL directly so the phone can open it
> without switching networks.

---

## Troubleshooting

**Camera not found**
On Mac, ZWO cameras are recognised automatically via the bundled SDK library — no driver
installation is needed.  On Windows, install the ZWO ASI Studio software once to get the
USB driver, then the eyepiece software will be able to open the camera.

**`libASICamera2` not found (Mac)**
The macOS SDK library (`libASICamera2.dylib`) is included in the repository under
`astrocore/camera/asi_sdk/lib/mac_arm64/` (Apple Silicon) or `mac/` (Intel).  If the
error appears, confirm you are running the correct architecture: `uname -m` should print
`arm64` (Apple Silicon) or `x86_64` (Intel).

**pygame `No available video device` (Mac)**
If you launch the app over SSH without a display attached, pygame cannot open a window.
Run the app directly in a terminal session on the Mac itself, not over SSH.

**SDL2 warnings on Mac**
Both opencv and pygame bundle `libSDL2`.  The install script symlinks one to the other
to silence the warning.  If you see `Class X is implemented in both...` messages, re-run
`python utilities/install.py`.

**App opens but image is black**
Check that the camera ID in `configuration.yaml` matches the value printed by
`list_cameras()`.  A mismatch means the wrong config is loaded and settings like gain
and pattern may be wrong.
