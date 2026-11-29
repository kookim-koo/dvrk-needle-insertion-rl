"""JSON Lines storage for timestamps (seconds) and normalized image landmarks."""

import json
from collections.abc import Iterator
from typing import TextIO

import numpy as np

from hand_tracker.gestures import LandmarkFrame


def record(stream: TextIO, frame: LandmarkFrame) -> None:
    """Append one landmark frame, including frames with no detection."""
    points = frame.landmarks
    stream.write(
        json.dumps(
            {
                "timestamp": frame.timestamp,
                "landmarks": None if points is None else points.tolist(),
                "handedness": frame.handedness,
            },
            allow_nan=False,
        )
        + "\n"
    )


def replay(stream: TextIO) -> Iterator[LandmarkFrame]:
    """Yield recorded frames with their original seconds and image XYZ coordinates."""
    for line in stream:
        data = json.loads(line)
        points = data["landmarks"]
        yield LandmarkFrame(
            data["timestamp"], None if points is None else np.asarray(points), data["handedness"]
        )
