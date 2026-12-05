"""
Digital eyepiece — live viewer.

Connects to the configured ZWO ASI camera, streams RAW16 frames, and
displays them in a pygame window with live stacking and sky overlay.

With --demo [N], a simulated camera and mount stand in for the hardware,
generating realistic frames from built-in demo image N (see demo.py).

Layout
------
The eyepiece optics only clearly show roughly a centered circle inscribed
in the display — the corners are effectively invisible while looking
through it. The UI is built around that constraint:

  - Upper-left corner : dim "menu" icon — opens the one consolidated menu
                         tree for less-common settings (mount/record/camera/
                         clear images). Always visible but small and
                         low-contrast; corners are already a "look for it"
                         zone by design.
  - Lower-left corner : passive status text, stacked vertically, ordered
                         so the most-glanced-at line sits nearest the
                         visible circle and the least essential (e.g.
                         Pi temperature) sits nearest the true corner.
                         Deliberately hard to read during a session; the
                         same info is burned into saved images instead.
  - Upper-right / lower-right : intentionally blank.
  - Edges (top/right/bottom/left) : the common-action buttons, sitting on
    the literal screen edges (not the circle boundary — the circle is a
    rough visibility guide, not a placement rule). Hidden by default;
    each edge reveals its buttons when the cursor comes near that edge
    (proximity auto-reveal, mac-dock style) and hides again after a short
    idle hold. Every button also has a hover tooltip and reflects state
    via color (see EDGE_BUTTONS below).

    Top    : Stream/Stack toggle, Play/Pause toggle, Save
    Right  : Overlay toggle, SkyMap toggle, Quit
    Bottom : Connect/Disconnect mount (color = connection state)
    Left   : Display (opens the exposure/brightness/sky-sub slider panel)

Mouse
-----
Left-click  : over open menu item → select; off menu → cancel
              off menu, near an edge → revealed edge button → its action
              off menu, upper-left  → menu icon → open the menu tree
              off menu, on image, in SkyMap → hold+drag to pan the sky map
Middle-click: no menu → toggle Stack/Stream (same action as the Top button)
Right-click : context menu (Slew here / Sync here / SkyMap / Focus / Exit SkyMap)
Right-hold  : pan image (normal zoomed view only — SkyMap uses left-hold instead)
Scroll      : zoom, always about the current view center (never the cursor)
Hover       : show object name when star overlay is active; show tooltip
              over a revealed edge button

Press Q or Escape to quit.
"""

from __future__ import annotations

import argparse
import importlib
import logging
import math
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass
from dataclasses import replace as _dc_replace
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pygame

import cv2

from astrocore import skyclock
from astrocore.camera.catalog import scan_folder
from astrocore.camera.demo_cam import DemoCamera
from astrocore.camera.frame_grabber import FrameGrabber, GrabResult, GrabStatus
from astrocore.camera.virtual_cam import NullCamera, VirtualCamera
from astrocore.camera.zwo_asi import ZwoAsiCamera, list_cameras
from astrocore.config.camera_config import CameraConfig, Configuration, HotspotConfig, compute_hfov, load
from digital_eyepiece.demo import DEMO_SITE, DemoTarget, load_demo
from digital_eyepiece.gallery_server import GalleryServer
from astrocore.display.overlay_style import load_overlay_style
from astrocore.display.skyoverlay import CatalogEntry, ObjType, compute_overlay, load_catalog, load_constellation_lines
from astrocore.display.moon_mapper import (
    MOON_ANGULAR_RADIUS_DEG, MOON_RADIUS_KM, compute_moon_overlay, load_moon_catalog, moon_radec,
)
from astrocore.display.planets import PLANET_NAMES, planet_radec
from astrocore.mount.coord import altaz_to_radec, angular_separation_deg, radec_to_altaz
from astrocore.pipeline.stacker import ConstellationStacker, ExposureSequence
from astrocore.pipeline.streaming import StreamExposure
from digital_eyepiece.display import stretch_to_uint8, to_surface
from digital_eyepiece.input.dispatcher import InputDispatcher
from digital_eyepiece.input.menu import Menu, MenuItem
from digital_eyepiece.recorder import Recorder
from digital_eyepiece.view_state import FocusState, ViewMode, ViewState

_DATA_ROOT               = Path.home() / Path(__file__).parent.name   # ~/digital_eyepiece (cals/sessions/images)
_DEFAULT_CONFIG          = Path(__file__).parent / "config" / "configuration.yaml"  # repo-local, gitignored
_CATALOG_PATH            = Path(__file__).resolve().parent.parent / "astrocore" / "mount" / "skychart.csv"
_MOON_CATALOG_PATH       = Path(__file__).resolve().parent.parent / "astrocore" / "mount" / "moon_features.csv"
_OVERLAY_STYLE_PATH      = Path(__file__).resolve().parent.parent / "overlay_style.yaml"
_CONSTELLATION_PATH      = Path(__file__).resolve().parent.parent / "astrocore" / "mount" / "constellation_lines.csv"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STACKING_SEQUENCE = [
    0.1, 1, 2,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    10, 10, 10, 10, 10, 10,
    20,
]

WINDOW_W = 1280
WINDOW_H = 960

WINDOW_TITLE      = "Digital Eyepiece"
TARGET_FPS        = 60
ALERT_DURATION    = 3.0
SAVE_FLASH_DURATION = 0.6   # seconds the Save button flashes green after a successful save

# Longest legitimate single grab_frame() call is a 20s exposure plus its 5s
# timeout margin (~25s); anything beyond that means the call never returned
# (a true hang inside the camera driver), not just a long exposure in progress.
GRAB_STALL_THRESHOLD_S = 30.0

FOCUS_ROI_HALF = 200

# Automatic Moon-map switch: while Overlay is on, moon feature labels replace
# the star catalog when the scope is centered on the Moon and it's large
# enough on screen to be worth labeling.
MOON_MODE_SEPARATION_DEG   = 0.7    # max scope-to-Moon pointing error
MOON_MODE_MIN_FOV_FRACTION = 0.33   # min Moon diameter as a fraction of the horizontal FOV


def _solar_system_catalog_entries() -> list[CatalogEntry]:
    """
    Moon + planet positions as CatalogEntry rows, for merging into the star
    catalog before compute_overlay().  Ensures the Moon and planets always
    render as overlay markers (SkyMap and normal sky overlay alike) whenever
    they're in the current field of view, independent of Moon-map mode.
    """
    entries: list[CatalogEntry] = []

    moon_ra_h, moon_dec_deg = moon_radec()
    entries.append(CatalogEntry(
        ra_deg      = moon_ra_h * 15.0,
        dec_deg     = moon_dec_deg,
        mag         = -12.7,
        size_arcmin = 2 * MOON_ANGULAR_RADIUS_DEG * 60.0,
        obj_type    = ObjType.MOON,
        name        = "Moon",
    ))

    for name in PLANET_NAMES:
        ra_h, dec_deg, mag = planet_radec(name)
        entries.append(CatalogEntry(
            ra_deg      = ra_h * 15.0,
            dec_deg     = dec_deg,
            mag         = mag,
            size_arcmin = 0.0,
            obj_type    = ObjType.PLANET,
            name        = name,
        ))

    return entries

# Edge-button geometry, expressed as fractions of window height so it scales
# with resolution. Tune EDGE_REVEAL_HOLD / _EDGE_REVEAL_BAND_FRAC against the
# actual eyepiece optics once you can look through it — these are first-pass
# defaults, not measured values.
_EDGE_BTN_FRAC        = 1 / 14   # button size
_EDGE_BTN_GAP_FRAC    = 1 / 64   # gap between buttons on the same edge
_EDGE_MARGIN_FRAC     = 1 / 40   # inset of a button cluster from the true screen edge
_EDGE_REVEAL_BAND_FRAC = 1 / 6   # how close the cursor must get to reveal that edge
_CORNER_ICON_FRAC     = 1 / 16   # upper-left menu icon size
EDGE_REVEAL_HOLD      = 0.6      # seconds buttons stay visible after cursor leaves the zone

# Color palette — black background, dim grey UI elements
BLACK  = (0, 0, 0)
DIM    = (100, 100, 100)    # borders, inactive icons
GREY   = (160, 160, 160)    # text and icons
WHITE  = (210, 210, 210)    # highlighted text
GREEN  = (0, 200, 0)        # selected menu item / active-state buttons
AMBER  = (200, 160, 0)      # warnings / in-progress state
RED    = (200, 50, 50)      # recording indicator / alerts / failed state

# Controls menu values
_EXPOSURE_STEPS: list[tuple[str, float | None]] = [
    ("Auto",   None),
    ("0.1ms",  0.0001), ("0.2ms", 0.0002), ("0.5ms", 0.0005),
    ("1ms",    0.001),  ("2ms",   0.002),  ("5ms",   0.005),
    ("10ms",   0.01),   ("20ms",  0.02),   ("50ms",  0.05),
    ("0.1s",   0.1),    ("0.2s",  0.2),    ("0.5s",  0.5),
    ("1s",     1.0),    ("2s",    2.0),    ("5s",    5.0),
    ("10s",    10.0),   ("20s",   20.0),
]
_BRIGHTNESS_STEPS: list[tuple[str, float]] = [
    ("0.1×", 0.1), ("0.2×", 0.2), ("0.3×", 0.3),
    ("0.5×", 0.5), ("0.7×", 0.7), ("1×",   1.0),
    ("1.2×", 1.2), ("1.5×", 1.5), ("2×",   2.0),
]
_SKY_STEPS: list[tuple[str, float]] = [
    ("0×",   0.0), ("0.1×", 0.1), ("0.2×", 0.2), ("0.3×", 0.3),
    ("0.5×", 0.5), ("0.7×", 0.7), ("1×",   1.0), ("1.2×", 1.2),
    ("1.5×", 1.5), ("2×",   2.0),
]


@dataclass
class EdgeButton:
    """
    One proximity-revealed edge button. The main() closure that builds the
    EDGE_BUTTONS table owns the action/color closures over live app state;
    this is just the data + rendering contract the render loop and click
    handler iterate over instead of one-off per-button branches.
    """
    key:         str
    edge:        str    # "top" | "right" | "bottom" | "left"
    hover_label: Callable[[], str]
    draw_fn:     Callable[[pygame.Surface, pygame.Rect, tuple], None]
    color_fn:    Callable[[], tuple]
    action_fn:   Callable[[], None]
    rect:        pygame.Rect | None = None   # assigned by _layout_edge_buttons()


def _layout_edge_buttons(buttons: list[EdgeButton], w: int, h: int) -> None:
    """Assign .rect on each button by grouping them per edge and centering each group."""
    for edge in ("top", "right", "bottom", "left"):
        group = [b for b in buttons if b.edge == edge]
        rects = _edge_button_rects(w, h, edge, len(group))
        for b, r in zip(group, rects):
            b.rect = r


# ---------------------------------------------------------------------------
# Layout geometry
# ---------------------------------------------------------------------------

def _make_layout(w: int, h: int) -> dict:
    """
    Compute all screen regions from window dimensions.

    The image fills the whole window (no carved-out status bars). status_x/
    status_w describe a centered square sub-region — used only by the menu/
    controls/context panel helpers below, which predate this layout and are
    reused unchanged. For the square displays this project targets, that
    square is the whole window, so this is a no-op in practice; on a
    non-square window it just keeps panels centered rather than stretched.
    """
    sw = min(h, w)
    sx = (w - sw) // 2
    return dict(
        win_w     = w,
        win_h     = h,
        status_x  = sx,
        status_w  = sw,
        central   = pygame.Rect(0, 0, w, h),
        menu_icon = pygame.Rect(
            int(h * _EDGE_MARGIN_FRAC), int(h * _EDGE_MARGIN_FRAC),
            int(h * _CORNER_ICON_FRAC), int(h * _CORNER_ICON_FRAC),
        ),
    )


def _edge_button_rects(w: int, h: int, edge: str, count: int) -> list[pygame.Rect]:
    """Button rects centered along the given screen edge, inset from the true edge."""
    if count <= 0:
        return []
    size   = int(h * _EDGE_BTN_FRAC)
    gap    = int(h * _EDGE_BTN_GAP_FRAC)
    margin = int(h * _EDGE_MARGIN_FRAC)
    total  = count * size + (count - 1) * gap

    if edge in ("top", "bottom"):
        start_x = w // 2 - total // 2
        y = margin if edge == "top" else h - margin - size
        return [pygame.Rect(start_x + i * (size + gap), y, size, size) for i in range(count)]
    else:
        start_y = h // 2 - total // 2
        x = margin if edge == "left" else w - margin - size
        return [pygame.Rect(x, start_y + i * (size + gap), size, size) for i in range(count)]


def _edge_reveal_zone(w: int, h: int, edge: str) -> pygame.Rect:
    """Proximity band along the given edge — cursor inside it reveals that edge's buttons."""
    band = int(h * _EDGE_REVEAL_BAND_FRAC)
    if edge == "top":
        return pygame.Rect(0, 0, w, band)
    if edge == "bottom":
        return pygame.Rect(0, h - band, w, band)
    if edge == "left":
        return pygame.Rect(0, 0, band, h)
    return pygame.Rect(w - band, 0, band, h)   # right


def _image_rect(cam_w: int, cam_h: int, central: pygame.Rect) -> pygame.Rect:
    """Scale the camera image to fit inside the central region without clipping."""
    cam_aspect     = cam_w / cam_h
    central_aspect = central.width / central.height
    if cam_aspect >= central_aspect:
        iw = central.width
        ih = int(iw / cam_aspect)
    else:
        ih = central.height
        iw = int(ih * cam_aspect)
    ix = central.x + (central.width  - iw) // 2
    iy = central.y + (central.height - ih) // 2
    return pygame.Rect(ix, iy, iw, ih)


def _apply_zoom_pan(surface: pygame.Surface, state: ViewState) -> pygame.Surface:
    """
    Return a new surface showing the zoomed and panned crop of `surface`.
    When zoom_level is 1.0 the original surface is returned unchanged.
    """
    zoom = state.zoom_level
    if zoom <= 1.0:
        return surface
    W, H = surface.get_size()
    crop_w = max(1, int(W / zoom))
    crop_h = max(1, int(H / zoom))
    cx = state.zoom_center_x * W
    cy = state.zoom_center_y * H
    x = max(0, min(W - crop_w, int(cx - crop_w / 2)))
    y = max(0, min(H - crop_h, int(cy - crop_h / 2)))
    cropped = surface.subsurface(pygame.Rect(x, y, crop_w, crop_h))
    return pygame.transform.smoothscale(cropped, (W, H))


def _screen_to_sensor_norm(
    mx: int, my: int,
    img_rect: pygame.Rect,
    state: ViewState,
) -> tuple[float, float]:
    """Map a screen pixel to sensor-normalised coords [0, 1], accounting for zoom/pan."""
    nx = (mx - img_rect.left) / img_rect.width
    ny = (my - img_rect.top)  / img_rect.height
    zoom = state.zoom_level
    half = 0.5 / zoom
    cx = max(half, min(1.0 - half, state.zoom_center_x))
    cy = max(half, min(1.0 - half, state.zoom_center_y))
    sx = cx + (nx - 0.5) / zoom
    sy = cy + (ny - 0.5) / zoom
    return max(0.0, min(1.0, sx)), max(0.0, min(1.0, sy))


# ---------------------------------------------------------------------------
# Menu builders
# ---------------------------------------------------------------------------

def _build_main_menu(
    state: ViewState,
    recorder,
    on_set_dpc,
    mount_driver: str = "",
    on_clear_images=None,
) -> Menu:
    """
    The one consolidated menu tree for everything that isn't common enough
    to earn an edge button. Stream/Stack, Play/Pause, Save, Connect/Disconnect,
    SkyMap, and Quit all live on edge buttons instead — see EDGE_BUTTONS.
    """
    def _toggle_record() -> None:
        if recorder is None:
            return
        if state.recording:
            state.recording = False
            recorder.stop()
        else:
            state.recording = True
            recorder.start()

    def _record_label() -> str:
        return "Stop Recording" if state.recording else "Record"

    mount_submenu = [
        MenuItem(mount_driver or "no driver configured"),
        MenuItem("Park", action=lambda: None),
        MenuItem("Back"),
    ]

    bin_items = [
        MenuItem("1×", action=lambda: None),   # TODO: wire to cam.bin
        MenuItem("2×", action=lambda: None),
        MenuItem("Back"),
    ]
    temp_items = [
        MenuItem(f"{t}°C", action=lambda t=t: None)  # TODO: wire to cam TEC
        for t in (0, 5, 10, 15, 20)
    ]
    temp_items.append(MenuItem("Back"))

    camera_submenu = [
        MenuItem("Bin",         submenu=bin_items),
        MenuItem("Temperature", submenu=temp_items),
        MenuItem("Set DPC",     action=on_set_dpc),
        MenuItem("Back"),
    ]

    m = Menu()
    m.add(MenuItem("Mount",       submenu=mount_submenu))
    m.add(MenuItem(_record_label, action=_toggle_record))
    m.add(MenuItem("Camera",      submenu=camera_submenu))
    if on_clear_images is not None:
        m.add(MenuItem("Clear Images", action=on_clear_images))
    return m


def _build_context_menu(
    near_object: bool,
    object_name: str,
    on_focus,
    on_slew,
    on_sync,
    on_sky_map,
    mount_connected: bool,
    in_sky_map: bool = False,
    on_exit_sky_map=None,
    cam_select_items: list | None = None,
    moon_mode: bool = False,
) -> Menu:
    m = Menu()
    if near_object:
        m.add(MenuItem(f"About {object_name}", action=lambda: None))
    if not in_sky_map:
        m.add(MenuItem("Focus here", action=on_focus))
    if mount_connected:
        m.add(MenuItem("Slew here", action=on_slew))
    if near_object or moon_mode:
        # In Moon-map mode, sync always targets the Moon's own current
        # position regardless of which crater (if any) was clicked near --
        # craters have no RA/Dec of their own, see _do_sync().
        m.add(MenuItem("Sync here", action=on_sync if mount_connected else None))
    if not in_sky_map and cam_select_items is not None:
        submenu = list(cam_select_items)
        m.add(MenuItem("Cam Select", submenu=submenu))
    if in_sky_map:
        m.add(MenuItem("Exit SkyMap", action=on_exit_sky_map))
    return m


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

#: Scale for all on-screen text, and for the menus and panels that hold it.
#: Sizes in the code are written for a scale of 1.0.
UI_SCALE = 1.5

_FONT_CACHE: dict[int, pygame.font.Font] = {}


def _px(n: float) -> int:
    """A layout size written for UI_SCALE = 1, scaled to the current UI_SCALE."""
    return round(n * UI_SCALE)


#: DejaVu Sans ships with the repo so the UI looks the same on every computer
#: (it's also the standard font on Raspberry Pi OS). See fonts/LICENSE_DejaVu.txt.
_UI_FONT_FILE = Path(__file__).resolve().parent / "fonts" / "DejaVuSans.ttf"


def _font(size: int) -> pygame.font.Font:
    """UI font (DejaVu Sans); ``size`` is the point size at UI_SCALE = 1."""
    px = _px(size)
    if px not in _FONT_CACHE:
        if _UI_FONT_FILE.exists():
            _FONT_CACHE[px] = pygame.font.Font(str(_UI_FONT_FILE), px)
        else:
            _FONT_CACHE[px] = pygame.font.SysFont("dejavusans,verdana,sans", px)
    return _FONT_CACHE[px]


def _draw_icon_menu(surface: pygame.Surface, rect: pygame.Rect, color: tuple) -> None:
    """Three-line 'hamburger' icon — the single consolidated menu tree, upper-left."""
    cx, cy  = rect.centerx, rect.centery
    hw      = int(rect.width * 0.30)
    spacing = int(rect.height * 0.22)
    for i in range(3):
        y = cy + (i - 1) * spacing
        pygame.draw.line(surface, color, (cx - hw, y), (cx + hw, y), max(2, rect.height // 14))


def _draw_icon_sliders(surface: pygame.Surface, rect: pygame.Rect, color: tuple) -> None:
    """Three horizontal lines with offset slider handles. Used by the Display edge button."""
    cx, cy   = rect.centerx, rect.centery
    hw       = int(rect.width  * 0.30)   # half-line width
    spacing  = int(rect.height * 0.22)
    handles  = [0.4, -0.1, 0.2]          # handle offset from center, normalized to hw
    r_handle = max(3, rect.height // 12)
    for i, ho in enumerate(handles):
        y  = cy + (i - 1) * spacing
        pygame.draw.line(surface, color, (cx - hw, y), (cx + hw, y), 2)
        hx = cx + int(ho * hw)
        pygame.draw.circle(surface, color, (hx, y), r_handle)
        pygame.draw.circle(surface, BLACK, (hx, y), r_handle - 2)


def _draw_icon_stream_stack(surface: pygame.Surface, rect: pygame.Rect, color: tuple,
                             stacking: bool) -> None:
    """Broadcast dot with nested arcs (streaming) or three stacked diamonds (stacking)."""
    cx, cy = rect.centerx, rect.centery
    lw = max(2, rect.height // 16)
    if not stacking:
        r_dot = max(2, int(rect.height * 0.05))
        pygame.draw.circle(surface, color, (cx, cy), r_dot)
        for frac in (0.45, 0.80):
            radius = rect.height * frac * 0.5
            bbox = pygame.Rect(0, 0, int(radius * 2), int(radius * 2))
            bbox.center = (cx, cy)
            pygame.draw.arc(surface, color, bbox, math.radians(-45), math.radians(45), lw)
            pygame.draw.arc(surface, color, bbox, math.radians(135), math.radians(225), lw)
    else:
        hw = rect.width * 0.32
        hh = rect.height * 0.11
        spacing = rect.height * 0.20
        for i in range(3):
            y = cy + (i - 1) * spacing
            pts = [(cx, y - hh), (cx + hw, y), (cx, y + hh), (cx - hw, y)]
            pygame.draw.polygon(surface, color, pts, 2)


def _draw_icon_play_pause(surface: pygame.Surface, rect: pygame.Rect, color: tuple,
                           paused: bool) -> None:
    """Play triangle when paused (click to resume); pause bars when running (click to pause)."""
    cx, cy = rect.centerx, rect.centery
    s = rect.height * 0.32
    if paused:
        pts = [(cx - s * 0.5, cy - s), (cx - s * 0.5, cy + s), (cx + s, cy)]
        pygame.draw.polygon(surface, color, pts)
    else:
        bw  = max(3, int(rect.width * 0.14))
        gap = int(rect.width * 0.12)
        for sign in (-1, 1):
            x = cx + sign * gap
            pygame.draw.rect(surface, color, pygame.Rect(x - bw // 2, int(cy - s), bw, int(2 * s)))


def _draw_icon_save(surface: pygame.Surface, rect: pygame.Rect, color: tuple) -> None:
    """Downward arrow into a tray — save glyph."""
    cx, cy = rect.centerx, rect.centery
    s = rect.height * 0.30
    pygame.draw.line(surface, color, (cx, cy - s), (cx, cy + s * 0.3), 2)
    pygame.draw.polygon(surface, color, [
        (cx - s * 0.5, cy - s * 0.1), (cx + s * 0.5, cy - s * 0.1), (cx, cy + s * 0.5),
    ])
    tray_w = s * 1.3
    pygame.draw.line(surface, color, (cx - tray_w / 2, cy + s), (cx + tray_w / 2, cy + s), 2)


def _draw_icon_overlay(surface: pygame.Surface, rect: pygame.Rect, color: tuple) -> None:
    """Circle with a crosshair — object-label overlay toggle."""
    cx, cy = rect.centerx, rect.centery
    r = rect.height * 0.26
    pygame.draw.circle(surface, color, (cx, cy), int(r), 2)
    pygame.draw.line(surface, color, (cx - r * 1.4, cy), (cx - r * 0.5, cy), 2)
    pygame.draw.line(surface, color, (cx + r * 0.5, cy), (cx + r * 1.4, cy), 2)
    pygame.draw.line(surface, color, (cx, cy - r * 1.4), (cx, cy - r * 0.5), 2)
    pygame.draw.line(surface, color, (cx, cy + r * 0.5), (cx, cy + r * 1.4), 2)


def _draw_icon_skymap(surface: pygame.Surface, rect: pygame.Rect, color: tuple) -> None:
    """Globe glyph — circle with a graticule ellipse — sky map toggle."""
    cx, cy = rect.centerx, rect.centery
    r = int(rect.height * 0.28)
    pygame.draw.circle(surface, color, (cx, cy), r, 2)
    pygame.draw.ellipse(surface, color, pygame.Rect(cx - r, cy - r // 2, r * 2, r), 2)
    pygame.draw.line(surface, color, (cx, cy - r), (cx, cy + r), 2)


def _draw_icon_quit(surface: pygame.Surface, rect: pygame.Rect, color: tuple) -> None:
    """Power symbol — circle with a gap at top, vertical tick through the gap."""
    cx, cy = rect.centerx, rect.centery
    r = int(rect.height * 0.26)
    pygame.draw.circle(surface, color, (cx, cy), r, 2)
    gap_w = max(3, r // 2)
    pygame.draw.rect(surface, BLACK, pygame.Rect(cx - gap_w, cy - r - 2, gap_w * 2, r))
    pygame.draw.line(surface, color, (cx, int(cy - r * 1.1)), (cx, cy), 2)


def _draw_icon_mount(surface: pygame.Surface, rect: pygame.Rect, color: tuple) -> None:
    """Two overlapping rings — connection glyph for mount connect/disconnect."""
    cx, cy = rect.centerx, rect.centery
    r   = int(rect.height * 0.18)
    off = int(r * 0.9)
    pygame.draw.circle(surface, color, (cx - off, cy), r, 2)
    pygame.draw.circle(surface, color, (cx + off, cy), r, 2)


def _render_menu_icon(surface: pygame.Surface, rect: pygame.Rect, active: bool) -> None:
    """Always-visible, dim upper-left icon that opens the consolidated menu tree."""
    color = WHITE if active else GREY
    _draw_icon_menu(surface, rect, color)


def _render_button_tooltip(surface: pygame.Surface, rect: pygame.Rect, text: str, edge: str) -> None:
    """Hover-text label placed just off the button, toward the visible center."""
    f = _font(12)
    label = f.render(text, True, WHITE)
    lw, lh = label.get_size()
    pad = 6
    if edge == "top":
        x, y = rect.centerx - lw // 2, rect.bottom + pad
    elif edge == "bottom":
        x, y = rect.centerx - lw // 2, rect.top - lh - pad
    elif edge == "left":
        x, y = rect.right + pad, rect.centery - lh // 2
    else:  # right
        x, y = rect.left - lw - pad, rect.centery - lh // 2
    bg = pygame.Surface((lw + 8, lh + 4), pygame.SRCALPHA)
    bg.fill((0, 0, 0, 200))
    surface.blit(bg, (x - 4, y - 2))
    surface.blit(label, (x, y))


def _render_edge_buttons(
    surface: pygame.Surface,
    buttons: list["EdgeButton"],
    edge_reveal: dict[str, float],
    cursor_pos: tuple[int, int],
) -> None:
    """Draw only the currently-revealed edge buttons, with hover highlight + tooltip."""
    mx, my = cursor_pos
    for b in buttons:
        if edge_reveal.get(b.edge, 0.0) <= 0.0 or b.rect is None:
            continue
        hovered = b.rect.collidepoint(mx, my)
        color = WHITE if hovered else b.color_fn()
        bg = pygame.Surface(b.rect.size, pygame.SRCALPHA)
        bg.fill((0, 0, 0, 150))
        surface.blit(bg, b.rect.topleft)
        pygame.draw.rect(surface, DIM, b.rect, 1)
        b.draw_fn(surface, b.rect, color)
        if hovered:
            _render_button_tooltip(surface, b.rect, b.hover_label(), b.edge)


def _render_status_stack(surface: pygame.Surface, win_h: int, lines: list[str]) -> None:
    """
    Vertically stacked passive status text, lower-left corner.

    lines[0] is the highest-priority line and is drawn nearest the visible
    circle; later lines are drawn progressively closer to the (largely
    invisible) true corner. Deliberately low-contrast — this is glance-if-
    you-strain info during a session, not a primary control surface.
    """
    f = _font(11)
    pad = 4
    x = pad
    y = win_h - pad
    for line in reversed(lines):
        label = f.render(line, True, GREY)
        y -= label.get_height()
        surface.blit(label, (x, y))
        y -= pad


_SCALE_BAR_TARGET_FRAC = 0.18   # target scale-bar length as a fraction of the image width
_SCALE_BAR_GAP_FRAC    = 1 / 60 # gap between the scale bar and the mount-connect button row


def _nice_round_km(value: float) -> float:
    """Snap to a conventional 1-2-5 map-scale sequence, for a clean bar label."""
    if value <= 0:
        return 0.0
    exp  = math.floor(math.log10(value))
    base = value / (10 ** exp)
    if base < 1.5:
        nice = 1.0
    elif base < 3.5:
        nice = 2.0
    elif base < 7.5:
        nice = 5.0
    else:
        nice = 10.0
    return nice * (10 ** exp)


def _render_moon_scale_bar(
    surface: pygame.Surface,
    win_w: int, win_h: int,
    img_w: int,
    moon_r_px: float,
) -> None:
    """
    Distance scale bar for Moon-map mode, showing crater/feature size in km.

    Bottom-center, sitting just above the (proximity-revealed) mount-connect
    edge button. Bar length in pixels is recomputed every frame from the
    current Moon disk radius, so it tracks the zoom level live.
    """
    if moon_r_px <= 0:
        return

    km_per_px = MOON_RADIUS_KM / moon_r_px
    target_px = img_w * _SCALE_BAR_TARGET_FRAC
    nice_km   = _nice_round_km(target_px * km_per_px)
    if nice_km <= 0:
        return
    bar_px = nice_km / km_per_px

    btn_size = int(win_h * _EDGE_BTN_FRAC)
    margin   = int(win_h * _EDGE_MARGIN_FRAC)
    gap      = int(win_h * _SCALE_BAR_GAP_FRAC)
    y = win_h - margin - btn_size - gap

    cx = win_w // 2
    x0 = int(cx - bar_px / 2)
    x1 = int(cx + bar_px / 2)

    tick_h = 5
    pygame.draw.line(surface, WHITE, (x0, y), (x1, y), 2)
    pygame.draw.line(surface, WHITE, (x0, y - tick_h), (x0, y + tick_h), 2)
    pygame.draw.line(surface, WHITE, (x1, y - tick_h), (x1, y + tick_h), 2)

    label = _font(12).render(f"{nice_km:g} km", True, WHITE)
    surface.blit(label, (cx - label.get_width() // 2, y - tick_h - label.get_height() - 2))


# --- vertical drop-down panel (Action + Utilities menus) --------------------

_MENU_ROW_H = _px(24)
_MENU_PAD   = _px(6)
_MENU_W     = _px(200)


def _menu_panel_rect(anchor: str, layout: dict) -> pygame.Rect:
    """Return the bounding rect for an action/utilities menu panel."""
    central = layout["central"]
    h = 0   # computed dynamically when drawing
    if anchor == "left":
        return pygame.Rect(central.x, central.y, _MENU_W, central.height)
    else:
        return pygame.Rect(central.right - _MENU_W, central.y, _MENU_W, central.height)


def _render_vertical_menu(
    surface: pygame.Surface,
    menu: Menu,
    anchor: str,
    layout: dict,
    cursor_pos: tuple[int, int],
) -> None:
    """Render action or utilities menu as a drop-down panel."""
    items  = menu.current_items
    if not items:
        return

    n      = len(items)
    ph     = n * _MENU_ROW_H + 2 * _MENU_PAD
    central = layout["central"]
    sx, sw = layout["status_x"], layout["status_w"]
    pw     = _MENU_W

    if anchor == "left":
        px = sx
    else:
        px = sx + sw - pw
    py = central.y

    # Dim the rest of the image area
    overlay = pygame.Surface((central.width, central.height), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 160))
    surface.blit(overlay, (central.x, central.y))

    # Panel background
    panel = pygame.Surface((pw, ph), pygame.SRCALPHA)
    panel.fill((0, 0, 0, 220))
    surface.blit(panel, (px, py))
    pygame.draw.rect(surface, DIM, pygame.Rect(px, py, pw, ph), 1)

    f   = _font(14)
    sel = menu.selection_index
    mx, my = cursor_pos

    for i, item in enumerate(items):
        ry = py + _MENU_PAD + i * _MENU_ROW_H
        row_rect = pygame.Rect(px, ry, pw, _MENU_ROW_H)
        hovered = row_rect.collidepoint(mx, my)
        if hovered:
            menu.set_selection(i)

        if i == sel or hovered:
            pygame.draw.rect(surface, (40, 40, 40), row_rect)

        color = GREEN if (i == sel or hovered) else GREY
        label = f.render(item.label_text, True, color)
        surface.blit(label, (px + _MENU_PAD, ry + (_MENU_ROW_H - label.get_height()) // 2))


def _vertical_menu_hit(
    pos: tuple[int, int],
    menu: Menu,
    anchor: str,
    layout: dict,
) -> int | None:
    """Return clicked item index, or None if outside the panel."""
    items   = menu.current_items
    if not items:
        return None
    n       = len(items)
    ph      = n * _MENU_ROW_H + 2 * _MENU_PAD
    central = layout["central"]
    sx, sw  = layout["status_x"], layout["status_w"]
    pw      = _MENU_W
    px      = sx if anchor == "left" else sx + sw - pw
    py      = central.y
    mx, my  = pos

    if not (px <= mx < px + pw and py <= my < py + ph):
        return None
    row = (my - py - _MENU_PAD) // _MENU_ROW_H
    if 0 <= row < n:
        return row
    return None


# --- Controls panel (sliders) ------------------------------------------------

_CTRL_ROW_H   = _px(36)
_CTRL_LABEL_W = _px(108)
_CTRL_VAL_W   = _px(54)
_CTRL_PAD     = _px(6)
_CTRL_TRACK_H = _px(4)
_CTRL_THUMB_R = _px(7)

_CONTROLS_ROWS = [
    ("Stream Exp",   "stream_exposure",  _EXPOSURE_STEPS),
    ("Stack Exp",    "stack_exposure",   _EXPOSURE_STEPS),
    ("Brightness",   "brightness",       _BRIGHTNESS_STEPS),
    ("Sky Sub",      "sky_subtraction",  _SKY_STEPS),
]


def _controls_panel_rect(layout: dict) -> pygame.Rect:
    """Controls panel rises from the bottom of the central region, within status bar bounds."""
    central = layout["central"]
    ph = len(_CONTROLS_ROWS) * _CTRL_ROW_H + 2 * _CTRL_PAD
    return pygame.Rect(layout["status_x"], central.bottom - ph, layout["status_w"], ph)


def _ctrl_track_x(pr: pygame.Rect) -> int:
    return pr.x + _CTRL_LABEL_W + _CTRL_VAL_W + _CTRL_PAD


def _ctrl_track_w(pr: pygame.Rect) -> int:
    return pr.right - _ctrl_track_x(pr) - _CTRL_PAD


def _ctrl_thumb_x(track_x: int, track_w: int, idx: int, n_steps: int) -> int:
    t = idx / max(1, n_steps - 1)
    return track_x + int(t * track_w)


def _render_controls_menu(
    surface: pygame.Surface,
    layout: dict,
    state: ViewState,
    cursor_pos: tuple[int, int],
) -> None:
    central = layout["central"]
    pr = _controls_panel_rect(layout)

    overlay = pygame.Surface((central.width, central.height), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 160))
    surface.blit(overlay, (central.x, central.y))

    panel = pygame.Surface((pr.width, pr.height), pygame.SRCALPHA)
    panel.fill((0, 0, 0, 220))
    surface.blit(panel, (pr.x, pr.y))
    pygame.draw.rect(surface, DIM, pr, 1)

    f_lbl    = _font(13)
    f_val    = _font(13)
    f_tip    = _font(11)
    mx, my   = cursor_pos
    track_x  = _ctrl_track_x(pr)
    track_w  = _ctrl_track_w(pr)

    for ri, (label, attr, steps) in enumerate(_CONTROLS_ROWS):
        cy = pr.y + _CTRL_PAD + ri * _CTRL_ROW_H + _CTRL_ROW_H // 2
        current = getattr(state, attr)
        cur_idx = next((i for i, (_, v) in enumerate(steps) if v == current), 0)

        # Label
        lbl = f_lbl.render(label + ":", True, GREY)
        surface.blit(lbl, (pr.x + _CTRL_PAD, cy - lbl.get_height() // 2))

        # Current value — always visible, left of track
        val_text = steps[cur_idx][0]
        vsurf = f_val.render(val_text, True, WHITE)
        vx = pr.x + _CTRL_LABEL_W + (_CTRL_VAL_W - vsurf.get_width()) // 2
        surface.blit(vsurf, (vx, cy - vsurf.get_height() // 2))

        # Track rail
        rail = pygame.Rect(track_x, cy - _CTRL_TRACK_H // 2, track_w, _CTRL_TRACK_H)
        pygame.draw.rect(surface, (50, 50, 50), rail, border_radius=2)

        # Filled portion (left of thumb)
        thumb_x = _ctrl_thumb_x(track_x, track_w, cur_idx, len(steps))
        if thumb_x > track_x:
            filled = pygame.Rect(track_x, cy - _CTRL_TRACK_H // 2,
                                 thumb_x - track_x, _CTRL_TRACK_H)
            pygame.draw.rect(surface, GREY, filled, border_radius=2)

        # Thumb
        pygame.draw.circle(surface, WHITE, (thumb_x, cy), _CTRL_THUMB_R)

        # Hover: ghost thumb + tooltip
        hover_zone = pygame.Rect(track_x - _CTRL_THUMB_R, cy - _CTRL_THUMB_R * 2,
                                 track_w + _CTRL_THUMB_R * 2, _CTRL_THUMB_R * 4)
        if hover_zone.collidepoint(mx, my):
            raw_t     = (mx - track_x) / max(1, track_w)
            hover_idx = max(0, min(len(steps) - 1, round(raw_t * (len(steps) - 1))))
            if hover_idx != cur_idx:
                ghost_x = _ctrl_thumb_x(track_x, track_w, hover_idx, len(steps))
                pygame.draw.circle(surface, DIM, (ghost_x, cy), _CTRL_THUMB_R - 1)
                tip = f_tip.render(steps[hover_idx][0], True, GREY)
                tip_x = max(pr.x + _CTRL_PAD,
                            min(pr.right - tip.get_width() - _CTRL_PAD,
                                ghost_x - tip.get_width() // 2))
                tip_y = cy - _CTRL_THUMB_R - tip.get_height() - 2
                surface.blit(tip, (tip_x, tip_y))


def _controls_hit(
    pos: tuple[int, int],
    layout: dict,
) -> tuple[str, object] | None:
    """Return (attr_name, new_value) if pos lands on a slider track, else None."""
    pr = _controls_panel_rect(layout)
    mx, my = pos
    if not pr.collidepoint(mx, my):
        return None

    ri = (my - pr.y - _CTRL_PAD) // _CTRL_ROW_H
    if ri < 0 or ri >= len(_CONTROLS_ROWS):
        return None
    _label, attr, steps = _CONTROLS_ROWS[ri]

    track_x = _ctrl_track_x(pr)
    track_w = _ctrl_track_w(pr)
    if mx < track_x or mx > track_x + track_w:
        return None

    raw_t = (mx - track_x) / max(1, track_w)
    idx   = max(0, min(len(steps) - 1, round(raw_t * (len(steps) - 1))))
    return (attr, steps[idx][1])


# --- Context menu -----------------------------------------------------------

_CTX_ROW_H = _px(22)
_CTX_PAD   = _px(4)
_CTX_W     = _px(150)


def _render_context_menu(
    surface: pygame.Surface,
    menu: Menu,
    pos: tuple[int, int],
    cursor_pos: tuple[int, int],
    layout: dict,
) -> None:
    items = menu.current_items
    if not items:
        return
    ph  = len(items) * _CTX_ROW_H + 2 * _CTX_PAD
    sx, sw = layout["status_x"], layout["status_w"]
    px  = max(sx, min(pos[0], sx + sw - _CTX_W - 4))
    py  = min(pos[1], layout["win_h"] - ph - 4)

    panel = pygame.Surface((_CTX_W, ph), pygame.SRCALPHA)
    panel.fill((0, 0, 0, 230))
    surface.blit(panel, (px, py))
    pygame.draw.rect(surface, DIM, pygame.Rect(px, py, _CTX_W, ph), 1)

    f   = _font(12)
    sel = menu.selection_index
    mx, my = cursor_pos

    for i, item in enumerate(items):
        ry = py + _CTX_PAD + i * _CTX_ROW_H
        row_rect = pygame.Rect(px, ry, _CTX_W, _CTX_ROW_H)
        hovered = row_rect.collidepoint(mx, my)
        if hovered:
            menu.set_selection(i)
        if i == sel or hovered:
            pygame.draw.rect(surface, (40, 40, 40), row_rect)
        color = GREEN if (i == sel or hovered) else GREY
        label = f.render(item.label_text, True, color)
        surface.blit(label, (px + _CTX_PAD, ry + (_CTX_ROW_H - label.get_height()) // 2))


def _context_hit(
    pos: tuple[int, int],
    menu: Menu,
    menu_pos: tuple[int, int],
    layout: dict,
) -> int | None:
    items = menu.current_items
    if not items:
        return None
    ph  = len(items) * _CTX_ROW_H + 2 * _CTX_PAD
    sx, sw = layout["status_x"], layout["status_w"]
    px  = max(sx, min(menu_pos[0], sx + sw - _CTX_W - 4))
    py  = min(menu_pos[1], layout["win_h"] - ph - 4)
    mx, my = pos
    if not (px <= mx < px + _CTX_W and py <= my < py + ph):
        return None
    row = (my - py - _CTX_PAD) // _CTX_ROW_H
    return row if 0 <= row < len(items) else None


# --- Misc overlays ----------------------------------------------------------

_DSO_HIT_MARGIN = 15   # px beyond the drawn radius that counts as a hit

def _render_constellation_labels(
    surface: pygame.Surface,
    table: list[dict],
    img_rect: pygame.Rect | None,
) -> None:
    """Render permanent constellation name labels from entries with type 'constellation_label'."""
    ox = img_rect.left if img_rect else 0
    oy = img_rect.top  if img_rect else 0
    f  = _font(10)
    con_color = (140, 150, 230)   # soft blue-grey to match constellation line color
    for entry in table:
        if entry.get("type") != "constellation_label":
            continue
        name = entry.get("name", "")
        if not name:
            continue
        sx = entry["px"] + ox
        sy = entry["py"] + oy
        label = f.render(name, True, con_color)
        lw, lh = label.get_size()
        # Centre the text on the centroid
        tx = sx - lw // 2
        ty = sy - lh // 2
        bg = pygame.Surface((lw + 4, lh + 2), pygame.SRCALPHA)
        bg.fill((0, 0, 0, 120))
        surface.blit(bg,    (tx - 2, ty - 1))
        surface.blit(label, (tx, ty))


def _render_hover_label(
    surface: pygame.Surface,
    table: list[dict],
    cursor_x: int,
    cursor_y: int,
    img_rect: pygame.Rect | None = None,
    threshold: int = 25,
) -> None:
    if not table:
        return

    # Hit detection uses overlay-local coords (origin = img_rect top-left).
    # Label rendering uses screen coords (cursor_x / cursor_y unchanged).
    ox = img_rect.left if img_rect else 0
    oy = img_rect.top  if img_rect else 0
    lx = cursor_x - ox   # cursor in overlay-local space
    ly = cursor_y - oy

    # Non-stars (DSOs) take priority over stars when their regions overlap.
    best_dso  = None
    best_dso_d2 = float("inf")
    best_star  = None
    best_star_d2 = float("inf")

    for entry in table:
        if entry.get("type") == "constellation_label":
            continue
        d2 = (entry["px"] - lx) ** 2 + (entry["py"] - ly) ** 2
        is_star = entry.get("type") == "star"
        if is_star:
            if d2 < threshold * threshold and d2 < best_star_d2:
                best_star_d2 = d2
                best_star = entry
        else:
            hit_r = entry.get("radius", 0) + _DSO_HIT_MARGIN
            hit_r = max(hit_r, threshold)
            if d2 < hit_r * hit_r and d2 < best_dso_d2:
                best_dso_d2 = d2
                best_dso = entry

    best = best_dso if best_dso is not None else best_star
    if best is None:
        return

    name = best.get("name") or best.get("type") or ""
    mag  = best.get("mag")
    typ  = best.get("type") or ""
    text = f"{name}  mag {mag:.1f}  {typ}" if mag is not None else f"{name}  {typ}"
    f = _font(10)
    label = f.render(text, True, WHITE)
    x = min(cursor_x + 16, surface.get_width()  - label.get_width()  - 10)
    y = max(cursor_y - 10, 4)
    bg = pygame.Surface((label.get_width() + 8, label.get_height() + 4), pygame.SRCALPHA)
    bg.fill((0, 0, 0, 190))
    surface.blit(bg,    (x - 4, y - 2))
    surface.blit(label, (x, y))


def _render_focus_waiting(surface: pygame.Surface, win_w: int, top_y: int) -> None:
    f = _font(12)
    label = f.render("FOCUS — click to set point", True, GREEN)
    surface.blit(label, (win_w // 2 - label.get_width() // 2, top_y + 8))


def _render_alert(
    surface: pygame.Surface, text: str, win_w: int, win_h: int,
    color: tuple = RED,
) -> None:
    f = _font(16)
    label = f.render(text, True, color)
    x = win_w // 2 - label.get_width() // 2
    y = win_h // 2 - label.get_height() // 2
    bg = pygame.Surface((label.get_width() + 20, label.get_height() + 10))
    bg.fill(BLACK)
    surface.blit(bg,    (x - 10, y - 5))
    surface.blit(label, (x, y))


def _draw_cursor(surface: pygame.Surface, x: int, y: int) -> None:
    size = 10
    pygame.draw.line(surface, GREEN, (x - size, y), (x + size, y), 2)
    pygame.draw.line(surface, GREEN, (x, y - size), (x, y + size), 2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", metavar="PATH", default=None,
                   help="Path to configuration.yaml (overrides default search)")
    p.add_argument("--exposure", type=float, default=None,
                   help="Override streaming start exposure in seconds")
    sim = p.add_mutually_exclusive_group()
    sim.add_argument("--demo", nargs="?", type=int, const=1, default=None, metavar="N",
                     help="Demo mode: simulate a camera and mount from built-in demo "
                          "image N (default 1). No hardware or calibration needed. "
                          "List images with: uv run python utilities/build_demo_image.py --list")
    sim.add_argument("--vcam", metavar="SUBFOLDER",
                     help="Replay a recorded session instead of live hardware.")
    p.add_argument("--accel", "--vcam-accel", dest="accel", type=float, default=1.0,
                   metavar="FACTOR",
                   help="Time-acceleration for --demo and --vcam (default: 1.0 = real time)")
    p.add_argument("--vmount", action="store_true",
                   help="Use a virtual mount for testing (no hardware required). "
                        "Connect via Action > Telescope > Connect.")
    p.add_argument("--windowed", action="store_true",
                   help="Run in a window instead of fullscreen.")
    p.add_argument("--window-size", metavar="WxH", default=None,
                   help="Windowed size override, e.g. 1280x720. Implies --windowed.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()

    try:
        _cfg_path = args.config or (_DEFAULT_CONFIG if _DEFAULT_CONFIG.exists() else None)
        config = load(config_path=_cfg_path, data_root=_DATA_ROOT)
    except FileNotFoundError as exc:
        logging.warning("%s — using defaults", exc)
        config = None

    lat = config.latitude  if config else 38.44
    lon = config.longitude if config else -122.71

    # -- camera setup --------------------------------------------------------
    demo_target: DemoTarget | None = None
    if args.demo is not None:
        try:
            demo_target = load_demo(args.demo)
        except LookupError as exc:
            logging.error("%s", exc)
            sys.exit(1)
        logging.info("Demo mode: %s (demo %d)", demo_target.name, demo_target.index)
        # A demo looks the same whenever and wherever it runs: fixed site, and
        # the sky clock frozen at the target's meridian crossing (see demo.py).
        lat, lon = DEMO_SITE
        skyclock.freeze(demo_target.sky_time)
        cam_ctx: DemoCamera | VirtualCamera | ZwoAsiCamera | NullCamera = DemoCamera(
            demo_target.load_image(),
            total_exposure_s = demo_target.total_exposure_s,
            e_per_adu        = demo_target.e_per_adu,
            read_noise_e     = demo_target.read_noise_e,
            ra_hours         = demo_target.ra_hours,
            dec_deg          = demo_target.dec_deg,
            fov_deg          = demo_target.fov_deg,
            lat_deg          = lat,
            lon_deg          = lon,
            t_accel          = args.accel,
            name             = demo_target.name,
        )
    elif args.vcam:
        if config is None or config.record_path is None:
            logging.error("--vcam requires record_path in configuration.yaml")
            sys.exit(1)
        session_path = config.record_path / args.vcam
        if not session_path.is_dir():
            logging.error("Session folder not found: %s", session_path)
            sys.exit(1)
        _vcam_table = scan_folder(session_path)
        if len(_vcam_table) == 0:
            logging.error("No canonical .tif frames in %s", session_path)
            sys.exit(1)
        _vcam_id  = int(_vcam_table.camera_id.iloc[0])
        _vcam_cfg = config.get_config(_vcam_id) if config else None
        cam_ctx = VirtualCamera(
            session_path,
            camera_id     = _vcam_id,
            bayer_pattern = _vcam_cfg.pattern if _vcam_cfg else None,
            t_accel       = args.accel,
        )
    else:
        cameras = list_cameras()
        if not cameras:
            logging.warning("No ZWO ASI cameras found — starting without camera.")
            cam_ctx = NullCamera()
        else:
            # Pick the first connected camera in YAML order; fall back to USB order.
            connected_ids = {c.get("camera_id", 0): c["usb_index"] for c in cameras}
            yaml_ids = config.camera_ids() if config else []
            start_id = next((cid for cid in yaml_ids if cid in connected_ids), None)
            usb_index = connected_ids.get(start_id, cameras[0]["usb_index"])
            cam_ctx = ZwoAsiCamera(index=usb_index)

    catalog      = load_catalog(str(_CATALOG_PATH))
    moon_catalog = load_moon_catalog(str(_MOON_CATALOG_PATH))
    try:
        constellation_lines = load_constellation_lines(
            str(_CONSTELLATION_PATH), str(_CATALOG_PATH))
    except Exception as exc:
        logging.warning("Failed to load constellation lines: %s", exc)
        constellation_lines = []

    # -- pygame init ---------------------------------------------------------
    pygame.init()

    info = pygame.display.Info()
    screen_w = info.current_w if info.current_w > 0 else WINDOW_W
    screen_h = info.current_h if info.current_h > 0 else WINDOW_H

    windowed = args.windowed or bool(args.window_size)

    if args.window_size:
        try:
            win_w, win_h = (int(v) for v in args.window_size.lower().split("x"))
        except ValueError:
            logging.error("--window-size must be WxH, e.g. 1280x720")
            sys.exit(1)
    elif windowed:
        # In windowed mode the OS menu bar / notch / dock eat into the available
        # height.  Reserve a platform-appropriate margin so the window fits.
        if sys.platform == "darwin":
            margin_h = 90   # menu bar (~38 px) + notch headroom + dock
        elif sys.platform == "win32":
            margin_h = 48   # taskbar
        else:
            margin_h = 40   # Pi / Linux desktop taskbar (~36 px)
        win_w = min(WINDOW_W, screen_w)
        win_h = min(WINDOW_H, screen_h - margin_h)
    else:
        win_w, win_h = screen_w, screen_h

    if windowed:
        screen = pygame.display.set_mode((win_w, win_h))
    else:
        screen = pygame.display.set_mode((win_w, win_h),
                                         pygame.FULLSCREEN | pygame.NOFRAME)

    pygame.display.set_caption(WINDOW_TITLE)
    pygame.mouse.set_visible(True)
    clock = pygame.time.Clock()

    layout = _make_layout(win_w, win_h)

    state = ViewState()

    cam_config_ref: list[CameraConfig] = [CameraConfig()]
    fov_ref:        list[float]        = [30.0]
    mount_holder:   list               = [None]
    _mount_pos:     list               = [None]   # cached (ra_h, dec_deg) from poll thread
    _mount_connect_failed: list[bool]  = [False]  # drives the mount button's RED state
    _MOUNT_CONNECT_DONE = pygame.event.custom_type()
    overlay_style = load_overlay_style(
        _OVERLAY_STYLE_PATH,
        cam_config_ref[0].overlay_style,
    )

    def _open_menu(name: str) -> None:
        state.active_menu = name

    def _close_menu() -> None:
        state.active_menu = None
        main_menu.reset()
        if context_menu_ref[0] is not None:
            context_menu_ref[0].reset()

    def _connect_mount() -> None:
        nonlocal alert_timer, alert_message, alert_color
        _mount_connect_failed[0] = False
        if args.vmount or demo_target is not None:
            from astrocore.mount.virtual_mount import VirtualMount
            mount_holder[0] = VirtualMount(lat_deg=lat, lon_deg=lon)
            if demo_target is not None:
                mount_holder[0].sync(demo_target.ra_hours, demo_target.dec_deg)
                _mount_pos[0] = mount_holder[0].position
            state.mount_connected = True
            state.mount_tracking  = True   # VirtualMount always tracks
            return
        driver = config.mount_driver if config else ""
        if not driver:
            # Previously a silent no-op — now surfaced the same way any other
            # connect failure is, instead of doing nothing with no feedback.
            _mount_connect_failed[0] = True
            alert_message = "No mount driver configured"
            alert_color   = RED
            alert_timer   = ALERT_DURATION
            return
        state.mount_connecting = True

        def _worker() -> None:
            try:
                mod = importlib.import_module(f"astrocore.mount.{driver}")
                cls = getattr(mod, "Driver", None)
                if cls is None:
                    pygame.event.post(pygame.event.Event(
                        _MOUNT_CONNECT_DONE, mount=None, error="No Driver in module"))
                    return
                mount = cls()
                try:
                    tracking = mount.is_tracking
                except Exception:
                    tracking = False
                try:
                    site = mount.site_location
                except Exception:
                    site = None
                pygame.event.post(pygame.event.Event(
                    _MOUNT_CONNECT_DONE, mount=mount, tracking=tracking, site=site, error=None))
            except Exception as exc:
                pygame.event.post(pygame.event.Event(
                    _MOUNT_CONNECT_DONE, mount=None, tracking=False, site=None, error=str(exc)))

        threading.Thread(target=_worker, daemon=True).start()

    def _disconnect_mount() -> None:
        if mount_holder[0] is not None:
            mount_holder[0].disconnect()
            mount_holder[0] = None
        _mount_pos[0] = None
        _mount_connect_failed[0] = False
        state.mount_connected  = False
        state.mount_tracking   = False
        state.mount_connecting = False

    with cam_ctx as cam:
        _cam_configured = config is not None and cam.info.camera_id in config.camera_ids()
        if not _cam_configured and demo_target is None:
            id_note = " (EEPROM not set)" if cam.info.camera_id == 0 else ""
            logging.warning("Camera ID %d%s not in configuration.yaml", cam.info.camera_id, id_note)

        if isinstance(cam, DemoCamera):
            # Demo optics come from the demo image, never the user's config --
            # the user's camera (if any) has nothing to do with the demo image.
            # Slewing the virtual mount pans the simulated view.
            cam.pointing = lambda: _mount_pos[0]
            cam_config: CameraConfig | None = CameraConfig(
                telescope_description = f"Demo: {cam.name}",
                focal_length_mm       = cam.focal_length_mm,
                pattern               = cam.info.bayer_pattern,
            )
        elif config is not None:
            cam_config = config.get_config(cam.info.camera_id)
        else:
            cam_config = None

        if cam_config is not None:
            cam_config_ref[0] = cam_config
            overlay_style = load_overlay_style(_OVERLAY_STYLE_PATH, cam_config.overlay_style)
            if cam_config.bin > 1:
                cam.bin = cam_config.bin
            if cam_config.gain is not None:
                cam.gain = cam_config.gain
            if cam_config.data_offset is not None:
                cam.offset = cam_config.data_offset
            if cam_config.pattern is not None:
                cam._info = _dc_replace(cam.info, bayer_pattern=cam_config.pattern)
            cam.meta.telescope_description = cam_config.telescope_description
            cam.meta.focal_length_mm       = cam_config.focal_length_mm
            cam.meta.Lat = lat
            cam.meta.Lon = lon
            roi_x, roi_y, roi_w, roi_h = cam_config.effective_roi(
                cam.info.sensor_width_px, cam.info.sensor_height_px)
            if (isinstance(cam, ZwoAsiCamera)
                    and (cam_config.cam_size[0] > 0 or cam_config.cam_size[1] > 0)):
                cam.set_roi(x=roi_x, y=roi_y, width=roi_w, height=roi_h)
            fov_ref[0] = compute_hfov(
                cam_config.focal_length_mm, cam.info.pixel_size_um, roi_w,
            ) or fov_ref[0]

        # Live-mode default: bin=2 regardless of the static cam_config.bin
        # applied above -- see _set_live_bin()/_update_live_bin() below, which
        # take over from here once the render loop starts.
        _live_bin: list[int] = [1]
        if isinstance(cam, ZwoAsiCamera):
            cam.set_roi(x=0, y=0, width=None, height=None, bin=2)
            _live_bin[0] = 2

        # -- open all other configured cameras so we can switch between them ----
        cam_pool: dict[int, ZwoAsiCamera | VirtualCamera] = {cam.info.camera_id: cam}
        _extra_cams: list[ZwoAsiCamera] = []
        if not args.vcam and demo_target is None:
            for _uc in cameras:
                _eid = _uc.get("camera_id", 0)
                if _eid not in cam_pool:
                    _ec = ZwoAsiCamera(index=_uc["usb_index"])
                    try:
                        _ec.connect()
                        cam_pool[_eid] = _ec
                        _extra_cams.append(_ec)
                        logging.info("Opened secondary camera ID %d", _eid)
                    except Exception as _ex:
                        logging.warning("Could not open camera ID %d: %s", _eid, _ex)

        def _apply_cam_config(target_cam, cfg: CameraConfig) -> None:
            """Apply CameraConfig settings to a camera object."""
            if cfg.gain is not None:
                target_cam.gain = cfg.gain
            if cfg.data_offset is not None:
                target_cam.offset = cfg.data_offset
            if cfg.pattern is not None:
                target_cam._info = _dc_replace(target_cam.info, bayer_pattern=cfg.pattern)
            target_cam.meta.telescope_description = cfg.telescope_description
            target_cam.meta.focal_length_mm       = cfg.focal_length_mm
            target_cam.meta.Lat = lat
            target_cam.meta.Lon = lon

        def _switch_cam_config(name: str, camera_id: int) -> None:
            """Switch to a named config; if it belongs to a different physical camera, swap hardware."""
            if config is None:
                return
            new_cfg = config.get_config(camera_id, name)
            new_cam = cam_pool.get(camera_id)

            if new_cam is not None and new_cam is not grabber.cam:
                grabber.reset()
                if isinstance(new_cam, ZwoAsiCamera):
                    _apply_cam_config(new_cam, new_cfg)
                    if new_cfg.cam_size[0] > 0 or new_cfg.cam_size[1] > 0:
                        rx, ry, rw, rh = new_cfg.effective_roi(
                            new_cam.info.sensor_width_px, new_cam.info.sensor_height_px)
                        new_cam.set_roi(x=rx, y=ry, width=rw, height=rh)
                grabber.cam     = new_cam
                grabber.imDark  = 0
                grabber.imFlat  = 0
                grabber.imDPC   = 0
                grabber.pattern = new_cfg.pattern or None
                cam_config_ref[0] = new_cfg
                # New physical camera -- its actual bin may not match what
                # _live_bin thinks the old one was. Force a resync: 0 never
                # matches a real bin, so the next call below always applies.
                _live_bin[0] = 0
                if state.mode == ViewMode.LIVE:
                    _set_live_bin(2)
                else:
                    _revert_static_bin()

            cam_config_ref[0] = new_cfg
            roi_x, roi_y, roi_w, roi_h = new_cfg.effective_roi(
                grabber.cam.info.sensor_width_px, grabber.cam.info.sensor_height_px)
            fov_ref[0] = compute_hfov(
                new_cfg.focal_length_mm, grabber.cam.info.pixel_size_um, roi_w
            ) or fov_ref[0]
            stacker.reset()
            state.paused = False
            _close_menu()

        grabber = FrameGrabber(cam)
        grabber.pattern = cam.info.bayer_pattern
        if config is not None and config.cal_path is not None and demo_target is None:
            grabber.cal_path = config.cal_path   # demo frames need no calibration

        recorder: Recorder | None = (
            None if args.vcam or demo_target is not None
            else Recorder(config.record_path)
            if config is not None and config.record_path is not None
            else None
        )

        # -- image save / gallery setup --------------------------------------
        image_path: Path | None = config.image_path if config else None
        hotspot: HotspotConfig  = config.hotspot    if config else HotspotConfig()

        if image_path is not None:
            image_path.mkdir(parents=True, exist_ok=True)
            GalleryServer(image_path, port=hotspot.port).start()

        _is_pi = sys.platform == "linux"

        _save_frame_ref:    list[np.ndarray | None] = [None]   # latest displayed uint8 frame
        _hotspot_started:   list[bool]             = [False]  # guest hotspot launched this session
        _save_flash_timer:  list[float]            = [0.0]    # Save button green-flash countdown

        if _is_pi:
            # Script writes its own trace to /tmp/astro-hotspot-start.log.
            subprocess.Popen(
                ["sudo", "/usr/local/bin/astro-hotspot-start"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            _hotspot_started[0] = True

        def _pos_poll() -> None:
            """Background thread: keeps _mount_pos cache fresh every 500 ms."""
            while True:
                m = mount_holder[0]
                if m is not None:
                    try:
                        _mount_pos[0] = m.position
                    except Exception:
                        pass
                time.sleep(0.5)

        threading.Thread(target=_pos_poll, daemon=True).start()

        _pi_temp_c: list[float | None] = [None]

        def _temp_poll() -> None:
            """Background thread: keeps _pi_temp_c cache fresh every 2 s (Pi only)."""
            _thermal_zone = Path("/sys/class/thermal/thermal_zone0/temp")
            while True:
                try:
                    _pi_temp_c[0] = int(_thermal_zone.read_text()) / 1000.0
                except (OSError, ValueError):
                    _pi_temp_c[0] = None
                time.sleep(2.0)

        if _is_pi:
            threading.Thread(target=_temp_poll, daemon=True).start()

        def _on_save() -> None:
            if image_path is None:
                logging.warning("image_path not set in configuration.yaml — cannot save")
                _close_menu()
                return

            save_frame = _save_frame_ref[0]
            if save_frame is None:
                logging.warning("No frame available to save yet")
                _close_menu()
                return

            # Scale stacked frame to the displayed image dimensions
            out_w, out_h = img_rect.width, img_rect.height
            scaled = cv2.resize(save_frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            bgr = (cv2.cvtColor(scaled, cv2.COLOR_GRAY2BGR)
                   if scaled.ndim == 2
                   else scaled)  # already BGR from cv2 debayer pipeline

            # Text annotations
            exp_s   = _exposure_ref[0] / 1_000_000
            stats   = [
                f"exp {exp_s:.3g}s",
                f"total {stacker.t_accum:.0f}s",
                f"frames {stacker.frame_count}",
                time.strftime("%Y-%m-%d"),
            ]
            wm_text = "impatientastronomy.com"

            cv_font    = cv2.FONT_HERSHEY_SIMPLEX
            margin     = max(8, out_h // 80)
            stat_scale = max(0.35, out_h / 2000)
            wm_scale   = max(0.4,  out_h / 1800)

            def _shadowed(img, text, org, scale, thick):
                cv2.putText(img, text, (org[0] + 1, org[1] + 1),
                            cv_font, scale, (30, 30, 30), thick + 1, cv2.LINE_AA)
                cv2.putText(img, text, org,
                            cv_font, scale, (220, 220, 220), thick, cv2.LINE_AA)

            # Left side, vertically stacked from bottom up
            (_, line_h), baseline = cv2.getTextSize("A", cv_font, stat_scale, 1)
            line_step = line_h + baseline + max(2, out_h // 150)
            for i, line in enumerate(reversed(stats)):
                y = out_h - margin - i * line_step
                _shadowed(bgr, line, (margin, y), stat_scale, 1)

            # Bottom-centre watermark
            (ww, _), _ = cv2.getTextSize(wm_text, cv_font, wm_scale, 1)
            _shadowed(bgr, wm_text, ((out_w - ww) // 2, out_h - margin), wm_scale, 1)

            ts   = time.strftime("%Y-%m-%d_%H-%M-%S")
            path = image_path / f"{ts}.jpg"
            cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            logging.info("Saved %s", path)
            _save_flash_timer[0] = SAVE_FLASH_DURATION
            if _is_pi:
                if not _hotspot_started[0]:
                    subprocess.Popen(["sudo", "/usr/local/bin/astro-hotspot-start"])
                    _hotspot_started[0] = True
            else:
                webbrowser.open(f"http://localhost:{hotspot.port}")
            _close_menu()

        def _on_clear_images() -> None:
            if image_path is None:
                _close_menu()
                return
            deleted = 0
            for f in image_path.glob("*.jpg"):
                f.unlink()
                deleted += 1
            logging.info("Cleared %d image(s) from %s", deleted, image_path)
            _close_menu()

        def _on_set_dpc() -> None:
            # TODO: trigger DPC acquisition
            _close_menu()

        def _on_quit() -> None:
            pygame.event.post(pygame.event.Event(pygame.QUIT))

        main_menu = _build_main_menu(
            state, recorder, _on_set_dpc,
            mount_driver  = ("Virtual mount" if args.vmount or demo_target is not None
                             else config.mount_driver if config else ""),
            on_clear_images  = _on_clear_images,
        )

        context_menu_ref: list[Menu | None] = [None]

        _zoom_min = 1.0
        _zoom_max = config.max_zoom if config else 5.0

        dispatcher = InputDispatcher(
            state, main_menu,
            zoom_step       = 1.2,
            zoom_min        = _zoom_min,
            zoom_max        = _zoom_max,
            sky_map_fov_min = config.sky_map.fov_min  if config else 10.0,
            sky_map_fov_max = config.sky_map.fov_max  if config else 60.0,
        )

        actual_gain = grabber.cam.gain
        ae        = StreamExposure(start=args.exposure if args.exposure is not None else 0.1)
        stacker = ConstellationStacker()
        stack_seq = ExposureSequence(STACKING_SEQUENCE)

        # Camera image dimensions — determined on first frame
        cam_w_ref: list[int] = [cam.info.sensor_width_px  or win_w]
        cam_h_ref: list[int] = [cam.info.sensor_height_px or win_h]
        img_rect   = _image_rect(cam_w_ref[0], cam_h_ref[0], layout["central"])
        dispatcher.set_img_rect(img_rect)

        # -- SkyMap toggle — hoisted out of the right-click handler so the SkyMap
        # edge button can call the same logic; behavior is unchanged from before. --
        def _enter_sky_map() -> None:
            state.all_sky_mode   = True
            state.overlay_active = True
            state.sky_map_fov    = (config.sky_map.fov_default if config else 20.0)
            state.zoom_center_x  = 0.5
            state.zoom_center_y  = 0.5
            state.sky_map_cam_fov_h = fov_ref[0]
            cw = cam_w_ref[0] if cam_w_ref[0] > 0 else 1
            ch = cam_h_ref[0] if cam_h_ref[0] > 0 else 1
            state.sky_map_cam_fov_v = fov_ref[0] * ch / cw
            _close_menu()

        def _exit_sky_map() -> None:
            state.all_sky_mode      = False
            state.overlay_active    = state.overlay_pinned
            state.zoom_center_x     = 0.5
            state.zoom_center_y     = 0.5
            state.sky_map_cam_fov_h = None
            state.sky_map_cam_fov_v = None
            _close_menu()

        def _toggle_sky_map() -> None:
            if state.all_sky_mode:
                _exit_sky_map()
            else:
                _enter_sky_map()

        # -- Edge-button actions/colors ------------------------------------------

        def _toggle_stream_stack() -> None:
            state.mode = ViewMode.LIVE if state.mode == ViewMode.ACCUMULATE else ViewMode.ACCUMULATE

        def _toggle_play_pause() -> None:
            state.paused = not state.paused

        def _toggle_overlay_button() -> None:
            """
            Toggle between pinned-always-on and the default mouse-move + auto-hide
            behavior. Either way, show_overlay() makes the overlay visible right
            now -- forced on indefinitely if pinning, or for the standard
            OVERLAY_DURATION window (from which it then auto-hides) if unpinning.
            """
            state.overlay_pinned = not state.overlay_pinned
            dispatcher.show_overlay()

        def _toggle_display_panel() -> None:
            if state.active_menu == "controls":
                _close_menu()
            else:
                _open_menu("controls")

        def _toggle_mount_connect() -> None:
            if state.mount_connected:
                _disconnect_mount()
            else:
                _connect_mount()

        def _mount_button_color() -> tuple:
            if state.mount_connecting:
                return AMBER
            if _mount_connect_failed[0]:
                return RED
            if state.mount_connected:
                return GREEN
            return GREY

        EDGE_BUTTONS: list[EdgeButton] = [
            EdgeButton("stream_stack", "top",
                       lambda: "Stream/Stack",
                       lambda s, r, c: _draw_icon_stream_stack(s, r, c, state.mode == ViewMode.ACCUMULATE),
                       lambda: GREEN if state.mode == ViewMode.ACCUMULATE else GREY,
                       _toggle_stream_stack),
            EdgeButton("play_pause", "top",
                       lambda: "Play/Pause",
                       lambda s, r, c: _draw_icon_play_pause(s, r, c, state.paused),
                       lambda: AMBER if state.paused else GREY,
                       _toggle_play_pause),
            EdgeButton("save", "top",
                       lambda: "Save",
                       _draw_icon_save,
                       lambda: GREEN if _save_flash_timer[0] > 0 else GREY,
                       _on_save),
            EdgeButton("overlay", "right",
                       lambda: "Overlay",
                       _draw_icon_overlay,
                       lambda: GREEN if state.overlay_pinned else GREY,
                       _toggle_overlay_button),
            EdgeButton("skymap", "right",
                       lambda: "SkyMap",
                       _draw_icon_skymap,
                       lambda: GREEN if state.all_sky_mode else GREY,
                       _toggle_sky_map),
            EdgeButton("quit", "right",
                       lambda: "Quit",
                       _draw_icon_quit,
                       lambda: GREY,
                       _on_quit),
            EdgeButton("mount_connect", "bottom",
                       lambda: "Disconnect Mount" if state.mount_connected else "Connect Mount",
                       _draw_icon_mount,
                       _mount_button_color,
                       _toggle_mount_connect),
            EdgeButton("display", "left",
                       lambda: "Display",
                       _draw_icon_sliders,
                       lambda: GREEN if state.active_menu == "controls" else GREY,
                       _toggle_display_panel),
        ]
        _layout_edge_buttons(EDGE_BUTTONS, win_w, win_h)

        if demo_target is not None:
            _connect_mount()   # virtual mount, already pointed at the demo target

        # Single-slot "latest frame" handoff between the grab worker and the render
        # loop. A FIFO queue would let stale frames pile up when rendering falls
        # behind capture, so displayed frames lag real time by multiple frame
        # periods; storing only the newest result guarantees the render loop
        # always shows the most recent frame, dropping anything older.
        _frame_lock  = threading.Lock()
        _latest_frame: list[GrabResult | None] = [None]
        _exposure_ref = [int(ae.current * 1_000_000)]
        _focus_hardware_roi: bool = False

        # Updated every time grab_frame() returns, regardless of status -- a
        # legitimate long exposure still returns WORKING/TIMEOUT periodically,
        # so this only goes stale if a call into the camera driver genuinely
        # never returns (a true hang, e.g. stuck inside the SDK), which no
        # amount of try/except around the loop can catch or recover from.
        # The render loop watches this to surface a visible warning instead
        # of silently freezing with no indication anything is wrong.
        _worker_heartbeat: list[float] = [time.monotonic()]

        def _make_grab_worker(stop_event: threading.Event) -> threading.Thread:
            def _worker() -> None:
                configured_us: int | None = None
                while not stop_event.is_set():
                    try:
                        exp_us = _exposure_ref[0]
                        result = grabber.grab_frame(
                            exposure_us = exp_us if exp_us != configured_us else None,
                            dark        = not _focus_hardware_roi and grabber.cal_path is not None,
                            flat        = not _focus_hardware_roi and grabber.cal_path is not None,
                            dpc         = False,
                            demosaic    = grabber.pattern is not None,
                            median      = True,
                        )
                        _worker_heartbeat[0] = time.monotonic()
                        if result.status == GrabStatus.WORKING:
                            time.sleep(0.001)
                            continue
                        if result.status == GrabStatus.STARTED:
                            configured_us = exp_us
                            continue
                        configured_us = exp_us
                        if (result.status == GrabStatus.SUCCESS
                                and recorder is not None
                                and result.raw_frame is not None):
                            recorder.save(result.raw_frame)
                        with _frame_lock:
                            _latest_frame[0] = result
                    except Exception:
                        # This thread has no supervisor to restart it -- an
                        # uncaught exception here silently freezes the live
                        # view for the rest of the session. Log and keep
                        # going instead of dying on a one-off hiccup (e.g.
                        # a transient camera/USB read failure or disk error
                        # from recorder.save()).
                        logging.exception("Grab worker iteration failed; continuing")
                        time.sleep(0.1)
            return threading.Thread(target=_worker, daemon=True)

        _stop_grab  = threading.Event()
        _grab_thread = None
        if not isinstance(cam, NullCamera):
            _grab_thread = _make_grab_worker(_stop_grab)
            _grab_thread.start()

        _focus_roi_saved: tuple[int, int, int, int] | None = None

        def _stop_and_reset_grab() -> None:
            _stop_grab.set()
            if _grab_thread is not None:
                _grab_thread.join(timeout=5.0)
            grabber.reset()
            # The stopping worker can complete one more write to _latest_frame[0]
            # (captured under the OLD ROI) in its final iteration before it sees
            # the stop flag. Left in place, the render loop hands that stale,
            # wrong-shaped frame to the just-reset stacker as frame #1, which
            # then breaks on frame #2 once the new worker's correctly-shaped
            # frames start arriving. Join() above guarantees the old thread has
            # fully exited, so clearing here can't race a concurrent write.
            with _frame_lock:
                _latest_frame[0] = None

        def _restart_grab() -> None:
            nonlocal _stop_grab, _grab_thread
            _stop_grab  = threading.Event()
            _grab_thread = _make_grab_worker(_stop_grab)
            _grab_thread.start()

        def _enter_focus_active() -> None:
            nonlocal _focus_roi_saved, _focus_hardware_roi
            if not isinstance(grabber.cam, ZwoAsiCamera):
                return
            _stop_and_reset_grab()
            saved = grabber.cam.get_roi()
            _focus_roi_saved = saved
            roi_x, roi_y, roi_w, roi_h = saved
            sensor_cx = roi_x + int(state.focus_center_x * roi_w)
            sensor_cy = roi_y + int(state.focus_center_y * roi_h)
            sensor_w  = grabber.cam.info.sensor_width_px
            sensor_h  = grabber.cam.info.sensor_height_px
            fx = max(0, min(sensor_w - FOCUS_ROI_HALF * 2, (sensor_cx - FOCUS_ROI_HALF) & ~1))
            fy = max(0, min(sensor_h - FOCUS_ROI_HALF * 2, (sensor_cy - FOCUS_ROI_HALF) & ~1))
            grabber.cam.set_roi(x=fx, y=fy, width=FOCUS_ROI_HALF * 2, height=FOCUS_ROI_HALF * 2)
            _focus_hardware_roi = True
            _restart_grab()

        def _focus_here(cx: float, cy: float) -> None:
            """Immediately activate focus centred at normalised window coords (cx, cy)."""
            if state.recording and recorder is not None:
                state.recording = False
                recorder.stop()
            state.focus_center_x = cx
            state.focus_center_y = cy
            state.mode            = ViewMode.LIVE
            _enter_focus_active()
            state.focus_state     = FocusState.ACTIVE
            _close_menu()

        def _exit_focus() -> None:
            nonlocal _focus_roi_saved, _focus_hardware_roi
            if _focus_hardware_roi and _focus_roi_saved is not None and isinstance(grabber.cam, ZwoAsiCamera):
                _stop_and_reset_grab()
                x, y, w, h = _focus_roi_saved
                grabber.cam.set_roi(x=x, y=y, width=w, height=h)
                _focus_hardware_roi = False
                _focus_roi_saved    = None
                _restart_grab()
            state.focus_state = FocusState.OFF
            state.mode        = ViewMode.LIVE

        # -- Live-mode dynamic bin (streaming only, never during stacking) -----
        #
        # bin=2 cuts the sensor data rate (and so USB/CPU load and frame rate)
        # to about a quarter of native bin=1 -- default there for a responsive
        # live view. bin=1 + a centered 50% crop has the *same* pixel count as
        # full-sensor bin=2 (half the linear extent at double the linear
        # resolution), so switching to it once digitally zoomed in far enough
        # that bin=2 can't fill the display sharpens the image without costing
        # any extra data rate. Always centered -- scroll-wheel zoom (and this)
        # never depend on cursor/pan position, unlike focus mode's ROI, which
        # is deliberately centered wherever the user clicked to focus.
        #
        # Hysteresis: switching bin rescales zoom_level by 2x (halved going to
        # bin=1, doubled coming back), which swamps any small hysteresis ratio
        # -- e.g. an 0.85x margin flips right back after a 2x jump, producing
        # an infinite switch-every-frame loop right at the threshold. Anchor
        # the down-switch to the zoom_min floor instead: switching up leaves
        # zoom_level at roughly threshold/2, comfortably above zoom_min as
        # long as threshold > 2*zoom_min, so there's a real gap the user has
        # to actually scroll back through before the down-switch can fire.

        def _live_bin_threshold() -> float:
            """zoom_level above which bin=2 no longer has enough pixels for the display."""
            if cam_w_ref[0] <= 0 or img_rect.width <= 0:
                return float("inf")
            return cam_w_ref[0] / img_rect.width

        def _set_live_bin(target_bin: int) -> None:
            """
            Reconfigure the live camera to bin=2 (full sensor) or bin=1 (centered
            50% crop).

            _live_bin[0] is 2, 1, or 0 -- the last meaning "static/accumulate
            bin is active, not tracked by this dynamic system" (see
            _revert_static_bin()). 0 never equals 1 or 2, so returning to LIVE
            after stacking always falls through and reconfigures, even if the
            static bin happened to also be 1 or 2.
            """
            if not isinstance(grabber.cam, ZwoAsiCamera) or _live_bin[0] == target_bin:
                return
            was_cropped = _live_bin[0] == 1
            _stop_and_reset_grab()
            # set_roi() below changes the frame's pixel dimensions (full sensor
            # <-> 50% crop) without the grabber knowing -- its cached dark/flat/DPC
            # arrays are keyed on bin number alone, not actual shape, so a crop at
            # the same bin as a previous full-sensor load would otherwise reuse a
            # wrong-shaped array and crash downstream in _apply_flat_field/
            # _subtract_dark. Invalidate and let the next grab reload them to match.
            grabber.imDark  = 0
            grabber.imFlat  = 0
            grabber.imDPC   = 0
            grabber.current_dark = ""
            grabber.current_dark_flip = 0
            if target_bin == 2:
                grabber.cam.set_roi(x=0, y=0, width=None, height=None, bin=2)
                if was_cropped:
                    # Only restore if we're actually leaving the halved-FOV crop --
                    # coming from static/accumulate (sentinel 0), zoom_level and
                    # fov_ref[0] were never touched on the way in and are already
                    # correct; doubling them here would overcorrect (this is the
                    # "reset point" call from ViewMode.ACCUMULATE -> LIVE).
                    state.zoom_level = min(_zoom_max, state.zoom_level * 2)
                    fov_ref[0] *= 2
            else:
                sensor_w = grabber.cam.info.sensor_width_px
                sensor_h = grabber.cam.info.sensor_height_px
                crop_w = (sensor_w // 2) & ~7
                crop_h = (sensor_h // 2) & ~1
                x = ((sensor_w - crop_w) // 2) & ~1
                y = ((sensor_h - crop_h) // 2) & ~1
                grabber.cam.set_roi(x=x, y=y, width=crop_w, height=crop_h, bin=1)
                state.zoom_level = max(_zoom_min, state.zoom_level / 2)
                # Same pixel count as bin=2 (see module docs above), but now covering
                # half the linear sensor extent -- the real FOV is genuinely halved,
                # not just digitally zoomed. fov_ref[0] has to track that, or every
                # consumer (Moon-map disk/crater scale, the normal overlay's effective
                # FOV, the moon-mode auto-trigger threshold) computes against a FOV
                # that's 2x too wide once this crop is active. Always halve here --
                # both prior states (2, or static/accumulate's sentinel 0) are
                # full-sensor, so fov_ref[0] is at the un-halved base value either way.
                fov_ref[0] /= 2
            state.zoom_center_x = 0.5
            state.zoom_center_y = 0.5
            _live_bin[0] = target_bin
            _restart_grab()

        def _update_live_bin() -> None:
            """Call once per frame while streaming to auto-switch bin with zoom level."""
            if (not isinstance(grabber.cam, ZwoAsiCamera)
                    or state.all_sky_mode
                    or state.focus_state != FocusState.OFF):
                return
            threshold = _live_bin_threshold()
            if (_live_bin[0] == 2
                    and threshold > 2 * _zoom_min   # else no stable gap exists -- stay at bin=2
                    and state.zoom_level > threshold):
                _set_live_bin(1)
            elif _live_bin[0] == 1 and state.zoom_level <= _zoom_min:
                _set_live_bin(2)

        def _revert_static_bin() -> None:
            """
            Stacking always uses the configured (static) bin, full sensor --
            undo any live dynamic bin/crop.

            Can't compare _live_bin[0] to static_bin to skip redundant work the
            way _set_live_bin() does: static_bin may itself be 1, which would
            collide with _live_bin[0]==1 meaning "dynamic 50% crop" -- a
            completely different ROI despite the same bin number. So this
            always reconfigures, and always sets the sentinel 0 (never equal to
            a real bin) rather than static_bin, so _set_live_bin() can't
            mistake "already there" either when LIVE mode resumes.
            """
            if not isinstance(grabber.cam, ZwoAsiCamera):
                return
            if _live_bin[0] == 1:
                fov_ref[0] *= 2   # leaving the halved-FOV crop; restore the real FOV
            static_bin = cam_config_ref[0].bin
            _stop_and_reset_grab()
            # Same reasoning as _set_live_bin(): the ROI/shape is changing under
            # the grabber's feet, so cached calibration arrays must be reloaded
            # rather than reused at a stale shape.
            grabber.imDark  = 0
            grabber.imFlat  = 0
            grabber.imDPC   = 0
            grabber.current_dark = ""
            grabber.current_dark_flip = 0
            grabber.cam.set_roi(x=0, y=0, width=None, height=None, bin=static_bin)
            _live_bin[0] = 0
            _restart_grab()

        last_surface: pygame.Surface | None = None
        frame_count   = 0
        fps_display   = 0.0
        t_last_frame  = time.monotonic()
        prev_mode     = state.mode
        _cal_ok       = True

        cursor_pos  = (win_w // 2, win_h // 2)

        alert_timer   = 0.0
        alert_message = ""
        alert_color   = RED
        _cam_stalled  = False  # tracks whether the current stall episode has already been logged
        ov_table: list[dict] = []

        # Overlay cache — recomputed only when inputs change or menu closes
        _ov_surf: pygame.Surface | None = None
        _ov_key:  tuple                 = ()

        # Proximity auto-reveal: seconds remaining visible, per edge, decremented
        # every frame and refreshed to EDGE_REVEAL_HOLD when the cursor is inside
        # that edge's reveal zone (see _edge_reveal_zone). Zones are fixed for the
        # life of the window since it isn't resizable at runtime.
        _edge_reveal: dict[str, float] = {"top": 0.0, "right": 0.0, "bottom": 0.0, "left": 0.0}
        _edge_reveal_zones = {
            edge: _edge_reveal_zone(win_w, win_h, edge)
            for edge in ("top", "right", "bottom", "left")
        }

        running = True
        while running:
            dt = clock.tick(TARGET_FPS) / 1000.0
            dispatcher.update(dt)
            if alert_timer > 0:
                alert_timer -= dt
            if _save_flash_timer[0] > 0:
                _save_flash_timer[0] = max(0.0, _save_flash_timer[0] - dt)

            if _grab_thread is not None:
                _stall_elapsed = time.monotonic() - _worker_heartbeat[0]
                if _stall_elapsed > GRAB_STALL_THRESHOLD_S:
                    if not _cam_stalled:
                        _cam_stalled = True
                        logging.warning(
                            "Grab worker unresponsive for %.0fs; camera may be hung", _stall_elapsed)
                    alert_message = f"Camera not responding ({_stall_elapsed:.0f}s)"
                    alert_color   = RED
                    alert_timer   = ALERT_DURATION  # re-armed every frame while stalled
                elif _cam_stalled:
                    _cam_stalled = False
                    logging.info("Grab worker responsive again after stall")

            for _edge, _zone in _edge_reveal_zones.items():
                if _edge_reveal[_edge] > 0:
                    _edge_reveal[_edge] = max(0.0, _edge_reveal[_edge] - dt)
                if _zone.collidepoint(cursor_pos):
                    _edge_reveal[_edge] = EDGE_REVEAL_HOLD

            # -- events -------------------------------------------------------
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == _MOUNT_CONNECT_DONE:
                    state.mount_connecting = False
                    if event.error:
                        logging.warning("Mount connect failed: %s", event.error)
                        _mount_connect_failed[0] = True
                        alert_message = f"Mount connect failed: {event.error}"
                        alert_color   = RED
                        alert_timer   = ALERT_DURATION
                    else:
                        mount_holder[0] = event.mount
                        state.mount_connected = True
                        state.mount_tracking  = event.tracking
                        _mount_connect_failed[0] = False
                        if not event.tracking:
                            logging.info("Mount connected but not tracking — overlay will use north horizon")
                        if event.site is not None:
                            lat, lon = event.site
                            logging.info(
                                "Using mount-reported site location: lat=%.4f lon=%.4f", lat, lon)
                        else:
                            logging.info(
                                "Mount did not report a site location; using configuration.yaml "
                                "(lat=%.4f lon=%.4f)", lat, lon)

                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_q, pygame.K_ESCAPE):
                        if state.active_menu:
                            _close_menu()
                        elif state.focus_state != FocusState.OFF:
                            _exit_focus()
                        else:
                            running = False
                    elif state.focus_state != FocusState.OFF:
                        _exit_focus()
                    elif event.key == pygame.K_r and recorder is not None:
                        if state.recording:
                            state.recording = False
                            recorder.stop()
                        else:
                            state.recording = True
                            recorder.start()
                    elif event.key == pygame.K_s:
                        _on_save()

                elif event.type == pygame.MOUSEMOTION:
                    cursor_pos  = event.pos
                    dispatcher.on_mouse_move(*event.pos,
                                              right_held=bool(event.buttons[2]),
                                              left_held=bool(event.buttons[0]))

                elif event.type == pygame.MOUSEBUTTONDOWN:
                    mx, my = event.pos

                    if state.focus_state == FocusState.ACTIVE and event.button == 1:
                        _exit_focus()

                    elif event.button == 1:
                        # --- Left-click routing ---
                        active = state.active_menu

                        if active == "menu":
                            idx = _vertical_menu_hit(event.pos, main_menu, "left", layout)
                            if idx is not None:
                                main_menu.set_selection(idx)
                                if main_menu.select():
                                    _close_menu()
                            else:
                                _close_menu()

                        elif active == "controls":
                            hit = _controls_hit(event.pos, layout)
                            if hit is not None:
                                attr, val = hit
                                setattr(state, attr, val)
                                # Don't close controls menu on select — user likely wants to tweak
                            else:
                                _close_menu()

                        elif active == "context":
                            ctx = context_menu_ref[0]
                            if ctx is not None:
                                idx = _context_hit(event.pos, ctx, state.context_menu_pos,
                                                   layout)
                                if idx is not None:
                                    ctx.set_selection(idx)
                                    if ctx.select():
                                        _close_menu()
                                else:
                                    _close_menu()   # clicked outside menu
                            else:
                                _close_menu()

                        else:
                            # No menu open — check the menu icon, then revealed edge buttons
                            if layout["menu_icon"].collidepoint(mx, my):
                                main_menu.reset()
                                _open_menu("menu")
                            else:
                                hit_edge_button = False
                                for _btn in EDGE_BUTTONS:
                                    if (_edge_reveal[_btn.edge] > 0 and _btn.rect is not None
                                            and _btn.rect.collidepoint(mx, my)):
                                        _btn.action_fn()
                                        hit_edge_button = True
                                        break
                                if not hit_edge_button and state.all_sky_mode:
                                    # Left-drag pans the sky map (right-drag pans
                                    # the normal zoomed view instead — see dispatcher).
                                    dispatcher.on_left_button_down(mx, my)

                    elif event.button == 2 and not state.active_menu:
                        # --- Middle-click: toggle Stream / Stack ---
                        if state.mode == ViewMode.LIVE:
                            state.mode = ViewMode.ACCUMULATE
                        else:
                            state.mode = ViewMode.LIVE

                    elif event.button == 3:
                        # --- Right button down: start drag/click tracking ---
                        dispatcher.on_right_button_down(mx, my)
                        if state.active_menu:
                            _close_menu()

                elif event.type == pygame.MOUSEBUTTONUP:
                    if event.button == 1:
                        dispatcher.on_left_button_up()

                    if event.button == 3 and dispatcher.on_right_button_up():
                        if not state.active_menu and state.focus_state == FocusState.ACTIVE:
                            m = Menu()
                            m.add(MenuItem("Exit focus mode", action=_exit_focus))
                            context_menu_ref[0] = m
                            state.context_menu_pos = event.pos
                            _open_menu("context")
                        elif not state.active_menu:
                            mx, my = event.pos
                            lx = mx - img_rect.left
                            ly = my - img_rect.top
                            near = None
                            for entry in ov_table:
                                d2 = (entry["px"] - lx) ** 2 + (entry["py"] - ly) ** 2
                                if d2 < 25 * 25:
                                    near = entry
                                    break

                            def _cursor_to_radec() -> tuple[float, float] | None:
                                """Convert the right-click screen position to RA/Dec."""
                                if mount_holder[0] is None or _mount_pos[0] is None:
                                    return None
                                ra_h, dec_deg_m = _mount_pos[0]
                                alt_m, az_m = radec_to_altaz(ra_h, dec_deg_m, lat, lon)
                                aspect_m = img_rect.height / img_rect.width
                                nx = (mx - img_rect.left) / img_rect.width
                                ny = (my - img_rect.top)  / img_rect.height
                                if state.all_sky_mode:
                                    fov = state.sky_map_fov
                                    d_az  = (state.zoom_center_x - 0.5) * fov
                                    d_alt = -(state.zoom_center_y - 0.5) * fov * aspect_m
                                else:
                                    fov   = fov_ref[0] / state.zoom_level
                                    d_az  = (state.zoom_center_x - 0.5) * fov
                                    d_alt = -(state.zoom_center_y - 0.5) * fov * aspect_m
                                center_alt = alt_m + d_alt
                                center_az  = az_m  + d_az
                                click_az   = center_az  + (nx - 0.5) * fov
                                click_alt  = center_alt - (ny - 0.5) * fov * aspect_m
                                return altaz_to_radec(click_alt, click_az, lat, lon)

                            def _do_slew() -> None:
                                nonlocal alert_timer, alert_message, alert_color
                                coords = _cursor_to_radec()
                                if coords is None:
                                    return
                                try:
                                    mount_holder[0].slew_to(*coords)
                                    alert_message = "Caution: Mount is moving"
                                    alert_color   = AMBER
                                except Exception as exc:
                                    alert_message = f"Slew failed: {exc}"
                                    alert_color   = RED
                                alert_timer = ALERT_DURATION

                            def _do_sync() -> None:
                                nonlocal alert_timer, alert_message, alert_color
                                if mount_holder[0] is None:
                                    return
                                if state.moon_mode:
                                    # Always sync to the Moon's own current position, not
                                    # whichever crater (if any) happened to be near the
                                    # click -- craters have no RA/Dec of their own, see
                                    # compute_moon_overlay()'s table.
                                    ra_h, dec_deg = moon_radec()
                                elif near is not None and "ra_deg" in near:
                                    ra_h    = near["ra_deg"] / 15.0   # degrees → hours
                                    dec_deg = near["dec_deg"]
                                else:
                                    return
                                try:
                                    mount_holder[0].sync(ra_h, dec_deg)
                                    state.mount_tracking = True
                                    alert_message = "Mount synced"
                                    alert_color   = GREEN
                                except Exception as exc:
                                    alert_message = f"Sync failed: {exc}"
                                    alert_color   = RED
                                alert_timer = ALERT_DURATION

                            # _enter_sky_map / _exit_sky_map are defined once, outer
                            # scope, above — also used by the SkyMap edge button.

                            _all_configs: list[tuple[str, int]] = []
                            if config:
                                for _cid in config.camera_ids():
                                    if _cid in cam_pool:
                                        for _n in config.config_names(_cid):
                                            _all_configs.append((_n, _cid))
                            _cam_sel_items: list[MenuItem] = [
                                MenuItem(n, action=lambda n=n, cid=cid: _switch_cam_config(n, cid))
                                for n, cid in _all_configs
                            ]
                            if state.mount_connected:
                                _cam_sel_items.append(
                                    MenuItem("SkyMap", action=_enter_sky_map))

                            if state.all_sky_mode:
                                context_menu_ref[0] = _build_context_menu(
                                    near_object     = near is not None,
                                    object_name     = near["name"] if near else "",
                                    on_focus        = lambda: _focus_here(*_screen_to_sensor_norm(mx, my, img_rect, state)),
                                    on_slew         = _do_slew,
                                    on_sync         = _do_sync,
                                    on_sky_map      = None,
                                    mount_connected = state.mount_connected,
                                    in_sky_map      = True,
                                    on_exit_sky_map = _exit_sky_map,
                                )
                            else:
                                context_menu_ref[0] = _build_context_menu(
                                    near_object       = near is not None,
                                    object_name       = near["name"] if near else "",
                                    on_focus          = lambda: _focus_here(*_screen_to_sensor_norm(mx, my, img_rect, state)),
                                    on_slew           = _do_slew,
                                    on_sync           = _do_sync,
                                    on_sky_map        = _enter_sky_map,
                                    mount_connected   = state.mount_connected,
                                    cam_select_items  = _cam_sel_items,
                                    moon_mode         = state.moon_mode,
                                )
                            state.context_menu_pos = event.pos
                            _open_menu("context")

                elif event.type == pygame.MOUSEWHEEL:
                    if state.focus_state == FocusState.OFF:
                        if state.active_menu in (None, "controls"):
                            dispatcher.on_scroll(event.y)   # zoom, always about current center
                        elif state.active_menu == "menu":
                            main_menu.scroll(-event.y)

            # -- mode change --------------------------------------------------
            if state.mode != prev_mode:
                state.paused = False
                if state.mode == ViewMode.LIVE:
                    ae.reset()
                    if state.recording and recorder is not None:
                        state.recording = False
                        recorder.stop()
                    _set_live_bin(2)   # reset point; _update_live_bin() re-derives the right bin below
                elif state.mode == ViewMode.ACCUMULATE:
                    stacker.reset()
                    stack_seq.reset()
                    _revert_static_bin()
                prev_mode = state.mode

            # -- exposure control ---------------------------------------------
            if state.mode == ViewMode.LIVE:
                _update_live_bin()
                if state.stream_exposure is not None:
                    _exposure_ref[0] = int(state.stream_exposure * 1_000_000)
                else:
                    _exposure_ref[0] = int(ae.current * 1_000_000)
            else:
                if state.stack_exposure is not None:
                    _exposure_ref[0] = int(state.stack_exposure * 1_000_000)
                else:
                    _exposure_ref[0] = int(stack_seq.current * 1_000_000)

            # -- grab frame ---------------------------------------------------
            with _frame_lock:
                result = _latest_frame[0]
                _latest_frame[0] = None

            _stack_dirty = False   # set True when a new frame is added to the stacker

            if result is not None and result.status == GrabStatus.SUCCESS and not state.paused:
                now = time.monotonic()
                fps_display  = 1.0 / max(now - t_last_frame, 1e-6)
                t_last_frame = now
                frame_count += 1
                fdata = result.frame.data

                # Update image rect from actual frame dimensions
                fh, fw = fdata.shape[:2]
                if fw != cam_w_ref[0] or fh != cam_h_ref[0]:
                    cam_w_ref[0] = fw
                    cam_h_ref[0] = fh
                    img_rect = _image_rect(fw, fh, layout["central"])
                    dispatcher.set_img_rect(img_rect)

                if state.focus_state == FocusState.OFF:
                    _cal_ok = result.calibrated

                # Skip expensive display processing while a menu is open —
                # last_surface stays frozen behind the opaque panel.
                if not state.active_menu:
                    if state.focus_state == FocusState.ACTIVE:
                        if _focus_hardware_roi:
                            data8 = stretch_to_uint8(fdata)
                        else:
                            h, w = fdata.shape[:2]
                            cx = int(state.focus_center_x * w)
                            cy = int(state.focus_center_y * h)
                            x1, y1 = max(0, cx - FOCUS_ROI_HALF), max(0, cy - FOCUS_ROI_HALF)
                            x2, y2 = min(w, cx + FOCUS_ROI_HALF), min(h, cy + FOCUS_ROI_HALF)
                            data8 = stretch_to_uint8(fdata[y1:y2, x1:x2])
                        last_surface = pygame.transform.smoothscale(
                            to_surface(data8), (img_rect.width, img_rect.height))
                        _save_frame_ref[0] = data8

                    elif state.mode == ViewMode.LIVE:
                        ae.update(fdata)
                        data8 = stretch_to_uint8(fdata, brightness=state.brightness)
                        last_surface = pygame.transform.smoothscale(
                            to_surface(data8), (img_rect.width, img_rect.height))
                        _save_frame_ref[0] = data8

                else:
                    # Menu open: still run AE so exposure stays current
                    if state.mode == ViewMode.LIVE:
                        ae.update(fdata)

                if state.mode == ViewMode.ACCUMULATE:
                    actual_exp_s = result.frame.meta.exposure_seconds
                    accepted = stacker.add_frame(fdata, actual_exp_s)
                    _stack_dirty = True
                    if state.stack_exposure is None and accepted:
                        stack_seq.advance()

            if state.mode == ViewMode.ACCUMULATE and _stack_dirty and not state.active_menu:
                stacker.process_stack(sky_sub_scale=state.sky_subtraction)

            if state.mode == ViewMode.ACCUMULATE and not state.active_menu:
                display8 = stacker.get_display_frame(brightness=state.brightness)
                if display8 is not None:
                    last_surface = pygame.transform.smoothscale(
                        to_surface(display8), (img_rect.width, img_rect.height))
                    _save_frame_ref[0] = display8

            # -- render -------------------------------------------------------
            screen.fill(BLACK)

            # Central region background
            pygame.draw.rect(screen, BLACK, layout["central"])

            if state.all_sky_mode:
                pass  # black background; sky overlay renders below
            elif last_surface is not None:
                screen.blit(_apply_zoom_pan(last_surface, state), img_rect.topleft)
            else:
                f = _font(14)
                msg = ("No camera connected"
                       if isinstance(cam, NullCamera)
                       else "Waiting for first frame...")
                label = f.render(msg, True, DIM)
                cx = layout["central"].centerx - label.get_width() // 2
                cy = layout["central"].centery - label.get_height() // 2
                screen.blit(label, (cx, cy))

            # Auto-enable Moon mode: Overlay on, scope centered on the Moon,
            # and the Moon large enough on screen to be worth labeling.
            if (state.overlay_active and not state.all_sky_mode
                    and mount_holder[0] is not None and _mount_pos[0] is not None):
                ra_h, dec_deg = _mount_pos[0]
                scope_alt, scope_az = radec_to_altaz(ra_h, dec_deg, lat, lon)
                moon_ra_h, moon_dec_deg = moon_radec()
                moon_alt, moon_az = radec_to_altaz(moon_ra_h, moon_dec_deg, lat, lon)
                sep = angular_separation_deg(scope_alt, scope_az, moon_alt, moon_az)
                moon_fov_fraction = (2 * MOON_ANGULAR_RADIUS_DEG) / (fov_ref[0] / state.zoom_level)
                state.moon_mode = (sep <= MOON_MODE_SEPARATION_DEG
                                    and moon_fov_fraction >= MOON_MODE_MIN_FOV_FRACTION)
            else:
                state.moon_mode = False

            # Sky / Moon overlay
            if state.overlay_active:
                # Build a cache key from all overlay inputs.
                # compute_overlay is expensive; skip it when the key hasn't
                # changed (mount barely moves between frames) and always skip
                # it when a menu is open (overlay is hidden behind the panel).
                try:
                    if state.all_sky_mode and mount_holder[0] is not None and _mount_pos[0] is not None:
                        ra_h, dec_deg = _mount_pos[0]
                        alt_deg, az_deg = radec_to_altaz(ra_h, dec_deg, lat, lon)
                        aspect = img_rect.height / img_rect.width
                        new_key = (
                            "sky",
                            round(alt_deg, 2), round(az_deg, 2),
                            round(state.sky_map_fov, 2),
                            round(state.zoom_center_x, 4),
                            round(state.zoom_center_y, 4),
                            img_rect.width, img_rect.height,
                        )
                        if new_key != _ov_key and not state.active_menu:
                            d_az  = (state.zoom_center_x - 0.5) * state.sky_map_fov
                            d_alt = -(state.zoom_center_y - 0.5) * state.sky_map_fov * aspect
                            ov_arr, ov_table = compute_overlay(
                                catalog + _solar_system_catalog_entries(),
                                fov_deg     = state.sky_map_fov,
                                alt_deg     = alt_deg + d_alt,
                                az_deg      = az_deg + d_az,
                                image_shape = (img_rect.height, img_rect.width),
                                lat_deg     = lat,
                                lon_deg     = lon,
                                style       = overlay_style,
                                constellation_lines = constellation_lines,
                                cam_fov_h_deg = state.sky_map_cam_fov_h,
                                cam_fov_v_deg = state.sky_map_cam_fov_v,
                                cam_alt_deg   = alt_deg,
                                cam_az_deg    = az_deg,
                            )
                            _ov_surf = pygame.image.frombuffer(
                                ov_arr.tobytes(), (img_rect.width, img_rect.height), "RGBA")
                            _ov_key = new_key

                    elif state.moon_mode:
                        cw, ch = img_rect.width, img_rect.height
                        moon_r_src = (MOON_ANGULAR_RADIUS_DEG / fov_ref[0]) * cw
                        moon_r_px  = moon_r_src * state.zoom_level
                        # Pixel offset of the Moon's true position from where the
                        # scope is actually pointing -- scope_alt/az and moon_alt/az
                        # come from the auto-mode-trigger check above. Without this,
                        # the disk was always drawn dead-center regardless of any
                        # real pointing error (bounded small by MOON_MODE_SEPARATION_DEG,
                        # so a flat tangent-plane approximation is accurate here).
                        scale = moon_r_px / MOON_ANGULAR_RADIUS_DEG   # pixels per degree
                        d_alt = moon_alt - scope_alt
                        d_az  = ((moon_az - scope_az + 180.0) % 360.0 - 180.0) * math.cos(math.radians(scope_alt))
                        off_x_px = d_az * scale
                        off_y_px = -d_alt * scale
                        new_key = (
                            "moon",
                            round(state.zoom_level, 4),
                            round(state.zoom_center_x, 4),
                            round(state.zoom_center_y, 4),
                            round(off_x_px, 1),
                            round(off_y_px, 1),
                            cw, ch,
                        )
                        if new_key != _ov_key and not state.active_menu:
                            moon_cx = (0.5 - state.zoom_center_x) * state.zoom_level * cw + cw / 2 + off_x_px
                            moon_cy = (0.5 - state.zoom_center_y) * state.zoom_level * ch + ch / 2 + off_y_px
                            ov_arr, ov_table = compute_moon_overlay(
                                moon_catalog,
                                moon_cx         = moon_cx,
                                moon_cy         = moon_cy,
                                moon_r          = moon_r_px,
                                image_shape     = (ch, cw),
                                min_diameter_km = max(0.0, 20.0 * (50.0 / max(moon_r_px, 1))),
                            )
                            _ov_surf = pygame.image.frombuffer(
                                ov_arr.tobytes(), (img_rect.width, img_rect.height), "RGBA")
                            _ov_key = new_key

                    elif mount_holder[0] is not None and _mount_pos[0] is not None:
                        ra_h, dec_deg = _mount_pos[0]
                        alt_deg, az_deg = radec_to_altaz(ra_h, dec_deg, lat, lon)
                        eff_fov = fov_ref[0] / state.zoom_level
                        aspect  = img_rect.height / img_rect.width
                        new_key = (
                            "normal",
                            round(alt_deg, 2), round(az_deg, 2),
                            round(eff_fov, 3),
                            round(state.zoom_center_x, 4),
                            round(state.zoom_center_y, 4),
                            img_rect.width, img_rect.height,
                        )
                        if new_key != _ov_key and not state.active_menu:
                            d_az  = (state.zoom_center_x - 0.5) * eff_fov
                            d_alt = -(state.zoom_center_y - 0.5) * eff_fov * aspect
                            ov_arr, ov_table = compute_overlay(
                                catalog + _solar_system_catalog_entries(),
                                fov_deg     = eff_fov,
                                alt_deg     = alt_deg + d_alt,
                                az_deg      = az_deg + d_az,
                                image_shape = (img_rect.height, img_rect.width),
                                lat_deg     = lat,
                                lon_deg     = lon,
                                style       = overlay_style,
                                constellation_lines = constellation_lines,
                            )
                            _ov_surf = pygame.image.frombuffer(
                                ov_arr.tobytes(), (img_rect.width, img_rect.height), "RGBA")
                            _ov_key = new_key

                    else:
                        _ov_surf = None

                except Exception as exc:
                    logging.warning("Overlay error: %s", exc)

                if _ov_surf is not None:
                    screen.blit(_ov_surf, img_rect.topleft)
                _render_constellation_labels(screen, ov_table, img_rect)
                _render_hover_label(screen, ov_table, *cursor_pos, img_rect=img_rect)

                if state.moon_mode:
                    _render_moon_scale_bar(screen, win_w, win_h, img_rect.width, moon_r_px)

            # Menus
            if state.active_menu == "menu":
                _render_vertical_menu(screen, main_menu, "left", layout, cursor_pos)
            elif state.active_menu == "controls":
                _render_controls_menu(screen, layout, state, cursor_pos)
            elif state.active_menu == "context" and context_menu_ref[0] is not None:
                _render_context_menu(screen, context_menu_ref[0],
                                     state.context_menu_pos, cursor_pos,
                                     layout)

            # Alert overlay
            if alert_timer > 0:
                _render_alert(screen, alert_message, win_w, win_h, color=alert_color)

            # -- lower-left status stack (drawn last, low-contrast, easy to ignore) --
            status_lines: list[str] = []
            if state.recording:
                status_lines.append("● REC")
            if not _cam_configured and demo_target is None:
                status_lines.append("Unconfigured")
            if not _cal_ok:
                status_lines.append("Uncalibrated")

            if state.focus_state == FocusState.ACTIVE:
                status_lines.append(f"exp={ae.current:.4g}s")
                status_lines.append(f"fps={fps_display:.1f}")
            elif state.mode == ViewMode.ACCUMULATE:
                status_lines += [
                    f"exp={stack_seq.current:.4g}s",
                    f"t={stacker.t_accum:.1f}s",
                    f"frames={stacker.frame_count} skipped={stacker.skipped_count}",
                    f"hfov={fov_ref[0] / state.zoom_level:.1f}°",
                    cam_config_ref[0].telescope_description,
                ]
            else:
                status_lines += [
                    f"exp={ae.current:.4g}s",
                    f"fps={fps_display:.1f}",
                    f"frames={frame_count}",
                    f"hfov={fov_ref[0] / state.zoom_level:.1f}°",
                    cam_config_ref[0].telescope_description,
                ]
            if _pi_temp_c[0] is not None:
                status_lines.append(f"temp={_pi_temp_c[0]:.0f}°C")

            _render_status_stack(screen, win_h, status_lines)
            _render_menu_icon(screen, layout["menu_icon"], active=state.active_menu == "menu")
            if not state.active_menu:
                _render_edge_buttons(screen, EDGE_BUTTONS, _edge_reveal, cursor_pos)

            cursor_visible = (
                state.active_menu is not None
                or state.focus_state == FocusState.OFF
            )
            pygame.mouse.set_visible(cursor_visible)

            pygame.display.flip()

        _stop_grab.set()
        if _grab_thread is not None:
            _grab_thread.join(timeout=5.0)

        if _is_pi and _hotspot_started[0]:
            subprocess.run(["sudo", "/usr/local/bin/astro-hotspot-stop"],
                           check=False, timeout=5.0)

        for _ec in _extra_cams:
            try:
                _ec.disconnect()
            except Exception:
                pass

    pygame.quit()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        force=True,   # override any handler a third-party import already attached
                      # to the root logger -- otherwise basicConfig() silently
                      # no-ops and INFO-level logs (and our configured format)
                      # never appear, only WARNING+ via Python's bare last-resort handler
    )
    main()
