# Getting Started: From Zero to a Digital Eyepiece

You build the digital eyepiece in small stages. Each stage ends with something working
that you can try before spending more money or time. The table below lists the stages
and the document with the instructions for each one.

## The stages

| Stage | What you do | Instructions | Cost | Time |
|---|---|---|---|---|
| 1. Install | Install the software on your Mac or PC | [mac_pc_setup.md](https://github.com/impatientastronomy/impatient-astronomy-instrumentation/blob/master/digital_eyepiece/docs/mac_pc_setup.md), steps 1 and 3 (step 2 is cloning, covered below) | Free | ~15 min |
| 2. Demo | Try the app on built-in sample images, with no hardware | [mac_pc_setup.md](https://github.com/impatientastronomy/impatient-astronomy-instrumentation/blob/master/digital_eyepiece/docs/mac_pc_setup.md#9-running-without-a-camera-demo-and-vcam), step 9 | Free | ~10 min |
| 3. Camera | Buy an astronomy camera and run the app with it | [mac_pc_setup.md](https://github.com/impatientastronomy/impatient-astronomy-instrumentation/blob/master/digital_eyepiece/docs/mac_pc_setup.md#which-cameras-work), "Which cameras work" and step 8 | Camera (~$200–500) | An evening |
| 4. Calibrate | Give the camera an ID, configure it, capture darks and flats | [mac_pc_setup.md](https://github.com/impatientastronomy/impatient-astronomy-instrumentation/blob/master/digital_eyepiece/docs/mac_pc_setup.md#4-find-your-camera-id), steps 4–6 | Free | An evening |
| 5. Raspberry Pi | Install on a Pi 5 and copy over your configuration and calibration files | [pi_setup.md](https://github.com/impatientastronomy/impatient-astronomy-instrumentation/blob/master/digital_eyepiece/docs/pi_setup.md), steps 1–7 | Pi + SD card (~$220) | 1–2 hours |
| 6. Field test | Run the Pi with your camera at the telescope | [pi_setup.md](https://github.com/impatientastronomy/impatient-astronomy-instrumentation/blob/master/digital_eyepiece/docs/pi_setup.md#10-run-the-eyepiece-software), steps 6 and 10 | Free | A night out |
| 7. Build | Build the eyepiece enclosure | [Parts list](https://github.com/impatientastronomy/impatient-astronomy-instrumentation/blob/master/digital_eyepiece/docs/digital_eyepiece_bom.csv), [assembly instructions](https://github.com/impatientastronomy/impatient-astronomy-instrumentation/blob/master/digital_eyepiece/docs/digital_eyepiece_assembly.pdf), then [pi_setup.md](https://github.com/impatientastronomy/impatient-astronomy-instrumentation/blob/master/digital_eyepiece/docs/pi_setup.md#8-connect-the-display) steps 8, 9 and 12 | See parts list | A weekend |


## First, get the files

All the software and instructions are in one GitHub repository. Copy it ("clone" it) to
your computer.

**Mac:** open the Terminal app and run:

```bash
cd ~
git clone https://github.com/impatientastronomy/impatient-astronomy-instrumentation.git
```

If your Mac doesn't have `git` yet, it offers to install Apple's command line tools.
Accept, wait for the install to finish, then run the `git clone` line again.

**Windows:** open PowerShell and run:

```powershell
winget install --id Git.Git
```

Close PowerShell, open a new PowerShell window, and run:

```powershell
cd $HOME
git clone https://github.com/impatientastronomy/impatient-astronomy-instrumentation.git
```

You now have a folder called `impatient-astronomy-instrumentation` in your home folder.
The documents in the table are in its `digital_eyepiece/docs/` folder. You can also read
them on GitHub using the links in the table.

> **No git?** On the [GitHub page](https://github.com/impatientastronomy/impatient-astronomy-instrumentation),
> click **Code → Download ZIP** and unzip it in your home folder. Rename the folder to
> `impatient-astronomy-instrumentation` if needed. This works, but `git` makes it
> easier to get updates later (`git pull`).

