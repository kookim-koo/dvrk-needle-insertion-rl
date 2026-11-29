"""Classify MediaPipe image landmarks and track timestamped gesture events."""

from dataclasses import dataclass

import numpy as np

from common.task_spec import HandSpec

DEFAULT_SPEC = HandSpec()
WRIST, THUMB_JOINT, THUMB_TIP, INDEX_TIP, MIDDLE_MCP = 0, 3, 4, 8, 9
FINGER_JOINTS = [6, 10, 14, 18]
FINGER_TIPS = [8, 12, 16, 20]


@dataclass
class LandmarkFrame:
    """Timestamp in seconds and optional (21, 3) normalized MediaPipe image landmarks."""

    timestamp: float
    landmarks: np.ndarray | None
    handedness: str | None = None


def classify(frame: LandmarkFrame, spec: HandSpec = DEFAULT_SPEC) -> str:
    """Classify one frame using distances in wrist-to-middle-MCP lengths."""
    points = frame.landmarks
    if points is None:
        return "none"
    palm = np.linalg.norm(points[MIDDLE_MCP] - points[WRIST])
    if palm == 0:
        return "none"
    relative = (points - points[WRIST]) / palm
    reach = np.linalg.norm(relative, axis=1)
    extended = reach[FINGER_TIPS] - reach[FINGER_JOINTS] > spec.extension_distance
    if np.linalg.norm(relative[THUMB_TIP] - relative[INDEX_TIP]) <= spec.pinch_distance:
        return "pinch"
    if extended.all():
        return "open_palm"
    if not extended.any():
        if relative[THUMB_JOINT, 1] - relative[THUMB_TIP, 1] > spec.thumb_up_distance:
            return "thumbs_up"
        return "fist"
    return "none"


class GestureTracker:
    """Track holds in seconds, raw XY jumps and smoothed XYZ in normalized image units."""

    def __init__(self, spec: HandSpec = DEFAULT_SPEC) -> None:
        self.spec = spec
        self._holds = {
            "open_palm": (("confirm", spec.confirm_hold_s),),
            "fist": (("abort", spec.abort_hold_s), ("clear", spec.clear_hold_s)),
            "thumbs_up": (("start", spec.start_hold_s),),
        }
        self._gesture = "none"
        self._since = 0.0
        self._fired: set[str] = set()
        self._missing_since: float | None = None
        self._lost = False
        self._raw_image: np.ndarray | None = None
        self._tip_image: np.ndarray | None = None
        self.hold_progress = 0.0

    def update(self, frame: LandmarkFrame) -> tuple[str, tuple[float, ...] | None, list[str]]:
        """Return gesture, smoothed index tip in image XYZ, and this frame's events."""
        now = frame.timestamp
        present = frame.landmarks is not None
        events: list[str] = []
        if not present and self._missing_since is None:
            self._missing_since = now
        if (
            self._missing_since is not None
            and now >= self._missing_since + self.spec.lost_timeout_s
        ):
            if not self._lost:
                if self._gesture == "pinch":
                    events.append("pinch_end")
                events.append("hand_lost")
                self._lost = True
                self._gesture = "none"
                self._tip_image = None
                self.hold_progress = 0.0
        if frame.landmarks is None:
            self._raw_image = None
            return "none", None, events
        self._missing_since = None
        self._lost = False

        gesture = classify(frame, self.spec)
        if gesture != self._gesture:
            if self._gesture == "pinch":
                events.append("pinch_end")
            if gesture == "pinch":
                events.append("pinch_start")
            self._gesture, self._since = gesture, now
            self._fired.clear()

        self.hold_progress = 0.0
        for event, duration in self._holds.get(gesture, ()):
            if now >= self._since + duration and event not in self._fired:
                self._fired.add(event)
                events.append(event)
            self.hold_progress = min(1.0, (now - self._since) / duration)

        raw_image = frame.landmarks[INDEX_TIP].copy()
        if self._raw_image is not None:
            if np.linalg.norm(raw_image[:2] - self._raw_image[:2]) > self.spec.jump_distance_image:
                events.append("jump")
                self._tip_image = None
        self._raw_image = raw_image
        alpha = self.spec.smoothing_factor
        if self._tip_image is None:
            self._tip_image = raw_image
        else:
            self._tip_image = alpha * raw_image + (1 - alpha) * self._tip_image
        return gesture, tuple(map(float, self._tip_image)), events
