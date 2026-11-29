"""Send webcam or recorded hand frames over UDP."""

import argparse
import socket
import time
from collections.abc import Iterator
from contextlib import ExitStack

import cv2
import mediapipe as mp
import numpy as np

from hand_tracker.gestures import GestureTracker, LandmarkFrame
from hand_tracker.messages import VERSION, encode
from hand_tracker.recording import record, replay


def _camera(device: int) -> Iterator[tuple[LandmarkFrame, np.ndarray, object]]:
    capture = cv2.VideoCapture(device)
    try:
        with mp.solutions.hands.Hands(max_num_hands=1) as hands:
            while True:
                ok, image = capture.read()
                if not ok:
                    raise RuntimeError(f"Could not read camera {device}")
                timestamp = time.monotonic()
                image = cv2.flip(image, 1)
                result = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                if result.multi_hand_landmarks:
                    hand = result.multi_hand_landmarks[0]
                    points = np.array([(p.x, p.y, p.z) for p in hand.landmark])
                    label = result.multi_handedness[0].classification[0].label
                    yield LandmarkFrame(timestamp, points, label), image, hand
                else:
                    yield LandmarkFrame(timestamp, None), image, None
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    """Track normalized image landmarks and send one datagram per frame."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--camera", type=int, default=0)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--record")
    source.add_argument("--replay")
    args = parser.parse_args()
    tracker = GestureTracker()
    stroke: list[list[tuple[int, int]]] = []
    with ExitStack() as stack:
        udp = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
        output = stack.enter_context(open(args.record, "w")) if args.record else None
        if args.replay:
            frames = (
                (frame, None, None) for frame in replay(stack.enter_context(open(args.replay)))
            )
        else:
            camera = _camera(args.camera)
            stack.callback(camera.close)
            frames = camera
        for frame, image, hand in frames:
            if output is not None:
                record(output, frame)
            gesture, tip_image, events = tracker.update(frame)
            udp.sendto(
                encode(
                    {
                        "version": VERSION,
                        "timestamp": frame.timestamp,
                        "hand_present": frame.landmarks is not None,
                        "index_tip": None if tip_image is None else list(tip_image),
                        "gesture": gesture,
                        "events": events,
                    }
                ),
                (args.host, args.port),
            )
            if image is None:
                continue
            if hand is not None:
                mp.solutions.drawing_utils.draw_landmarks(
                    image, hand, mp.solutions.hands.HAND_CONNECTIONS
                )
            if "pinch_start" in events or "clear" in events:
                stroke.clear()
            if gesture == "pinch" and tip_image is not None:
                if not stroke or "jump" in events:
                    stroke.append([])
                if "jump" not in events:
                    height, width = image.shape[:2]
                    stroke[-1].append((int(tip_image[0] * width), int(tip_image[1] * height)))
            for segment in stroke:
                for first, second in zip(segment, segment[1:], strict=False):
                    cv2.line(image, first, second, (0, 255, 0), 2)
            cv2.putText(
                image,
                f"{gesture} {tracker.hold_progress:.0%}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.imshow("Hand tracker", image)
            if cv2.waitKey(1) in (ord("q"), 27):
                break


if __name__ == "__main__":
    main()
