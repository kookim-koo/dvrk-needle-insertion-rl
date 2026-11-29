# Hand tracker on macOS

From the repository root, create a separate Python 3.11 virtual environment for the
webcam (MediaPipe 0.10.21 needs an older NumPy and protobuf than the training stack, so do
not install it into `.venv`):

```sh
python3.11 -m venv .venv-hand
.venv-hand/bin/pip install -r requirements/hand.txt
.venv-hand/bin/python -m hand_tracker.live --host 127.0.0.1 --port 5005
```

Allow camera access for your terminal in macOS Privacy & Security. Use `--camera`
to select another device. Pinch and move to draw, then release to lift the pen.
Hold an open palm, fist or thumbs-up to see the hold progress. Press Q or Esc to exit.

Add `--record hand.jsonl` to save landmark frames. Use `--replay hand.jsonl` to
send the same frames to the configured UDP destination without opening a camera.
Replay sends frames as fast as possible using the original timestamps for gesture timing.

Checked on the Mac webcam on 2026-11-22 with the default thresholds. Hold the
thumbs-up with the thumb pointing straight up; a tilted thumb reads as a fist.
