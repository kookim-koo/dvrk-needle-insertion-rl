import io
import json
from pathlib import Path

import numpy as np
import pytest

from common.task_spec import HandSpec
from hand_tracker.gestures import INDEX_TIP, GestureTracker, LandmarkFrame, classify
from hand_tracker.recording import record, replay

HANDS = json.loads((Path(__file__).parent / "fixtures/hand/gestures.json").read_text())


def frame(gesture, timestamp):
    return LandmarkFrame(timestamp, np.array(HANDS[gesture]), "Right")


@pytest.mark.parametrize("gesture", HANDS)
@pytest.mark.parametrize(("scale", "side"), [(1, 1), (1, -1), (0.5, 1), (0.5, -1)])
def test_classification(gesture, scale, side):
    sample = frame(gesture, 0)
    sample.landmarks = 0.5 + (sample.landmarks - 0.5) * scale * [side, 1, 1]
    sample.handedness = "Right" if side == 1 else "Left"
    assert classify(sample) == gesture


@pytest.mark.parametrize(
    ("gesture", "first", "rest"),
    [
        ("open_palm", "confirm", []),
        ("thumbs_up", "start", []),
        ("fist", "abort", ["clear"]),
    ],
)
def test_hold_and_short_dropout(gesture, first, rest):
    tracker = GestureTracker()
    duration = 0.5 if gesture == "fist" else 1.0
    assert tracker.update(frame(gesture, 0))[2] == []
    assert tracker.update(frame(gesture, duration - 0.2))[2] == []
    assert tracker.update(LandmarkFrame(duration - 0.1, None))[2] == []
    assert tracker.update(frame(gesture, duration))[2] == [first]
    assert tracker.update(frame(gesture, 1.0))[2] == rest
    assert tracker.update(frame(gesture, 2.0))[2] == []


def test_loss_resets_hold_and_fires_once():
    tracker = GestureTracker()
    tracker.update(frame("thumbs_up", 0))
    assert tracker.update(LandmarkFrame(0.5, None))[2] == []
    assert tracker.update(LandmarkFrame(0.8, None))[2] == ["hand_lost"]
    assert tracker.update(LandmarkFrame(0.9, None))[2] == []
    assert tracker.update(frame("thumbs_up", 1))[2] == []
    assert tracker.update(frame("thumbs_up", 2))[2] == ["start"]


@pytest.mark.parametrize("distance", [0.24, 0.25, 0.26])
def test_jump_and_smoothing(distance):
    spec = HandSpec(jump_distance_image=0.25)
    tracker = GestureTracker(spec)
    sample = frame("pinch", 0)
    sample.landmarks[:, 0] -= sample.landmarks[INDEX_TIP, 0]
    _, initial, events = tracker.update(sample)
    assert events == ["pinch_start"]
    sample = LandmarkFrame(0.1, sample.landmarks + [distance, 0, 0], "Right")
    _, tip, events = tracker.update(sample)
    assert events == (["jump"] if distance > spec.jump_distance_image else [])
    alpha = 1 if events else spec.smoothing_factor
    assert tip == pytest.approx(np.array(initial) + [alpha * distance, 0, 0])


def test_recording_replays_identical_events():
    samples = [
        frame("pinch", 0),
        frame("open_palm", 0.1),
        LandmarkFrame(0.2, None),
        frame("open_palm", 0.3),
        frame("open_palm", 1.1),
    ]
    stream = io.StringIO()
    tracker = GestureTracker()
    expected = []
    for sample in samples:
        record(stream, sample)
        expected.append(tracker.update(sample))
    stream.seek(0)
    tracker = GestureTracker()
    assert [tracker.update(sample) for sample in replay(stream)] == expected
    assert [result[2] for result in expected] == [
        ["pinch_start"],
        ["pinch_end", "jump"],
        [],
        [],
        ["confirm"],
    ]
