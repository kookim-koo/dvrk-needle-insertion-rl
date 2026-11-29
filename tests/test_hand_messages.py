import json

import pytest

from hand_tracker.messages import decode, encode

MESSAGE = {
    "version": 1,
    "timestamp": 1.2,
    "hand_present": True,
    "index_tip": [0.2, 0.3, -0.1],
    "gesture": "pinch",
    "events": ["pinch_start"],
}


@pytest.mark.parametrize(
    "message",
    [
        MESSAGE,
        dict(MESSAGE, hand_present=False, index_tip=None, gesture="none", events=["hand_lost"]),
    ],
)
def test_round_trip(message):
    assert decode(encode(message)) == message


@pytest.mark.parametrize(
    "changes",
    [
        {"version": 2},
        {"version": True},
        {"timestamp": float("nan")},
        {"hand_present": 1},
        {"hand_present": False},
        {"index_tip": [0, 1]},
        {"index_tip": [0, 1, float("inf")]},
        {"gesture": []},
        {"events": ["unknown"]},
        {"events": "pinch_start"},
        {"extra": None},
    ],
)
def test_invalid_message(changes):
    message = MESSAGE | changes
    with pytest.raises(ValueError):
        encode(message)
    with pytest.raises(ValueError):
        decode(json.dumps(message).encode())


def test_invalid_json():
    with pytest.raises(ValueError):
        decode(b"{")
