"""Versioned JSON datagrams with timestamps in seconds and index tips in image XYZ."""

import json
import math

VERSION = 1
GESTURES = {"pinch", "open_palm", "fist", "thumbs_up", "none"}
EVENTS = {"pinch_start", "pinch_end", "confirm", "clear", "start", "abort", "hand_lost", "jump"}
FIELDS = {"version", "timestamp", "hand_present", "index_tip", "gesture", "events"}


def _finite(value: object) -> bool:
    return type(value) is float and math.isfinite(value) or type(value) is int


def _validate(message: dict) -> None:
    if not isinstance(message, dict) or message.keys() != FIELDS:
        raise ValueError("Invalid hand message fields")
    version, timestamp, present, tip, gesture, events = (
        message[key]
        for key in ("version", "timestamp", "hand_present", "index_tip", "gesture", "events")
    )
    if type(version) is not int or version != VERSION or not _finite(timestamp):
        raise ValueError("Invalid hand message version or timestamp")
    if type(present) is not bool or not isinstance(gesture, str) or gesture not in GESTURES:
        raise ValueError("Invalid hand presence or gesture")
    if present:
        if not isinstance(tip, list) or len(tip) != 3 or not all(map(_finite, tip)):
            raise ValueError("Expected a finite image XYZ index tip")
    elif tip is not None or gesture != "none":
        raise ValueError("Missing hand must have a null tip and gesture none")
    if not isinstance(events, list) or any(
        not isinstance(event, str) or event not in EVENTS for event in events
    ):
        raise ValueError("Invalid hand events")


def encode(message: dict) -> bytes:
    """Validate and encode one UDP payload."""
    _validate(message)
    return json.dumps(message, allow_nan=False).encode()


def decode(payload: bytes) -> dict:
    """Decode and validate one UDP payload."""
    try:
        message = json.loads(payload)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid hand message JSON") from exc
    _validate(message)
    return message
