# T-13: Hand tracker and gesture classifier

Branch: `codex/T-13-hand-tracker`. Stage 3. Plan sections 5, 5a, 11. No dependency on open
work orders.

## Goal
Turn webcam hand landmarks into the inputs of the procedure (plan section 5a): hand position,
pinch clutch, the gestures open palm, fist and thumbs-up with hold times, and drawn strokes,
sent over UDP. Everything except the live webcam script is testable without a webcam.

## Files
- `hand_tracker/__init__.py`, `hand_tracker/gestures.py` (pure, NumPy only),
  `hand_tracker/messages.py` (UDP JSON schema, encode/decode), `hand_tracker/recording.py`
  (JSON Lines record and replay of landmark frames), `hand_tracker/live.py` (OpenCV +
  MediaPipe, webcam; the only module that imports them), `hand_tracker/README.md` (Korean
  is fine: how to run on the Mac)
- `common/task_spec.py`: new standalone `HandSpec` dataclass (like `PSMSpec`; not a
  `TaskSpec` field, so `spec_hash` is unchanged)
- `tests/test_gestures.py`, `tests/test_hand_messages.py`, small synthetic fixtures under
  `tests/fixtures/hand/`

## Requirements
1. Input frame: 21 MediaPipe landmarks in normalized image coordinates `(x, y, z)`,
   handedness and a timestamp in seconds. Distances are normalized by the hand size
   (wrist to middle-finger MCP), so thresholds do not depend on the distance to the camera.
2. Per-frame classification into exactly one of `pinch`, `open_palm`, `fist`, `thumbs_up`,
   `none`, from finger extension and the thumb-index distance. Thumbs-up must not be
   confused with pinch (thumb tip away from the index tip, other fingers curled).
3. A `GestureTracker` with hold timers produces events: `pinch_start`, `pinch_end`,
   `confirm` (open palm held `HandSpec.confirm_hold_s`, 1.0), `clear` (fist held
   `clear_hold_s`, 1.0), `start` (thumbs-up held `start_hold_s`, 1.0), `abort` (fist held
   `abort_hold_s`, 0.5), `hand_lost` (no hand for `lost_timeout_s`, 0.3), and `jump`
   (index tip moved more than the configured image distance in one frame). Each event fires
   once per hold; a short dropout (under `lost_timeout_s`) does not reset a hold. Which
   event matters in which state is the procedure's job (T-24), not the tracker's.
4. Smoothed index-tip position (exponential smoothing, factor in `HandSpec`) in normalized
   image coordinates, reported every frame together with the classified gesture.
5. UDP messages: one JSON object per frame with schema version, timestamp, hand present,
   smoothed index tip, gesture, events. `messages.py` validates and round-trips them.
6. `live.py`: webcam loop at the camera rate, draws landmarks, gesture label, hold progress
   and the current stroke on the image; `--record path.jsonl` saves frames; `--replay`
   feeds a recording through the same pipeline. Sends to a host and port given on the
   command line.
7. Gesture logic runs on Python 3.10; no new numbers outside `HandSpec`, all marked
   *(tune)*. MediaPipe and OpenCV are not added to `requirements/ci.txt`.

## Tests
- Synthetic landmark sets for each gesture classify correctly, including at two hand sizes
  and with the hand mirrored (left and right).
- Hold timers: events fire once after the hold time, not before; a dropout shorter than
  `lost_timeout_s` keeps the hold; a longer one emits `hand_lost` and resets it.
- `jump` fires above the threshold only.
- Recording replay produces the same events as live classification of the same frames.
- Message encode/decode round-trips; invalid messages raise `ValueError`.

## Human check
Run `live.py` on the Mac webcam; each gesture is recognized, holds feel right, no
accidental `start` while drawing. Report misfires; thresholds are tuned in `HandSpec`.

## Out of scope
Mapping to the tissue or the robot (T-23, T-24), ROS nodes (T-15).

## Amendments (decided during review)
- 2026-11-22 (human): webcam check passed on the Mac with the default `HandSpec`
  thresholds. The thumbs-up must point straight up; a tilted thumb is classified as a fist.
  The human accepts this as the operating rule instead of retuning.
- 2026-11-22 (reviewer): MediaPipe 0.10.21 conflicts with the training stack (older NumPy
  and protobuf), so the hand tracker uses its own environment `.venv-hand` with
  `requirements/hand.txt`; `requirements/train.txt` no longer lists MediaPipe or OpenCV.
