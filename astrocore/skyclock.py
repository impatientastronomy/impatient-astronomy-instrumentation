"""
The clock used by all sky calculations (coordinates, Moon, planets, overlay).

Normally this is the real UTC time. ``--demo`` freezes it so the sky overlay
and SkyMap look identical whenever the demo is run, matching a fixed,
pre-recorded demo image.

Frame timestamps and file names are *not* affected; they keep using the real
clock.
"""

from __future__ import annotations

from datetime import datetime, timezone

_frozen: datetime | None = None


def now() -> datetime:
    """Current sky time (UTC): the frozen time if set, else the real time."""
    return _frozen if _frozen is not None else datetime.now(tz=timezone.utc)


def freeze(t: datetime) -> None:
    """Make every later sky calculation use ``t`` (timezone-aware) instead of now."""
    if t.tzinfo is None:
        raise ValueError("freeze() needs a timezone-aware datetime")
    global _frozen
    _frozen = t


def unfreeze() -> None:
    """Return to the real clock."""
    global _frozen
    _frozen = None


def is_frozen() -> bool:
    return _frozen is not None
