"""
Head-turn detection from the headset gyroscope.

Turning the head left/right -> one LEFT/RIGHT command. A short calibration learns which
gyro direction is "left" and how fast this user turns their head.
"""

import json
import re
from pathlib import Path

import numpy as np

HEAD_TURN_RATIO = 0.5        # Head turn = this fraction of the calibrated turn speed (lower = more sensitive)
HEAD_MOVE_RATIO = 0.35       # A movement this big (fraction of the trigger threshold) counts as "the head moved"
RETURN_BLOCK_S = 4.0         # After the head moved one way without triggering, ignore the opposite
                             # direction this long: that is the head coming back, not a new turn
HEAD_WINDOW_S = 0.5          # Only look at the latest this many seconds of gyro data
HEAD_SMOOTH_S = 0.05         # Gyro moving-average length
HEAD_CALIBRATION_FILE = Path(__file__).resolve().parent.parent / "head_calibration.json"
GYRO_LABELS = ["Gyro-x", "Gyro-y", "Gyro-z"]


def _smooth(data: np.ndarray, sample_rate: int) -> np.ndarray:
    """Moving average along time (slightly shortens the data, so no edge artifacts)."""
    n = max(1, int(HEAD_SMOOTH_S * sample_rate))
    return np.stack([np.convolve(row, np.ones(n) / n, mode="valid") for row in np.atleast_2d(data)])


def check_gyro(receiver, gyro_indices: tuple, gyro_rows: slice) -> str | None:
    """
    Check that the stream has a working gyroscope.
    gyro_indices: stream channel indices of the gyro; gyro_rows: where they sit in the buffer.
    Returns the stream name, or None (with a printed reason) if the gyro cannot be used.
    """
    # Check that the stream has gyro channels where expected
    try:
        stream_info = receiver.inlet.info(timeout=5.0)
        stream_name = stream_info.name()
        labels = re.findall(r"<label>(.*?)</label>", stream_info.as_xml())
    except Exception as e:
        print(f"[WARN] Could not read the stream's channel list ({e}): head-turn control is off.")
        return None
    gyro_labels = [labels[i] if i < len(labels) else None for i in gyro_indices]
    if gyro_labels != GYRO_LABELS:
        print(f"[WARN] No gyroscope where expected (found {gyro_labels}): head-turn control is off.")
        return None

    # Check that the gyro is actually sending data
    if not receiver.get_buffer()[gyro_rows].any():
        print("[WARN] The gyroscope channels are all 0 (the headset/Cygnus is not sending gyro data): "
              "head-turn control is off.")
        return None
    return stream_name


def setup_head_control(receiver, gyro_indices: tuple, gyro_rows: slice) -> dict | None:
    """
    Load the saved head calibration (made with head/record.py).
    Returns the calibration, or None (with a printed reason) if head-turn control is off.
    """
    stream_name = check_gyro(receiver, gyro_indices, gyro_rows)
    if stream_name is None:
        return None
    # Missing file
    if not HEAD_CALIBRATION_FILE.exists():
        print(f"[WARN] No head calibration ({HEAD_CALIBRATION_FILE.name}): head-turn control is off. "
              "Run:  python head/record.py")
        return None
    # Unreadable file or missing keys
    try:
        saved = json.loads(HEAD_CALIBRATION_FILE.read_text(encoding="utf-8"))
        calibration = {k: saved[k] for k in ("bias", "axis", "turn_speed")}
        saved_stream = saved["stream"]
    except (ValueError, KeyError, TypeError) as e:
        print(f"[WARN] {HEAD_CALIBRATION_FILE.name} is unreadable ({e}): head-turn control is off. "
              "Run:  python head/record.py")
        return None
    # Made with another headset
    if saved_stream != stream_name:
        print(f"[WARN] {HEAD_CALIBRATION_FILE.name} was made with '{saved_stream}', not '{stream_name}': "
              "head-turn control is off. Recalibrate with:  python head/record.py")
        return None
    print("[OK] Head-turn control on (head_calibration.json loaded).")
    return calibration


def fit_head_calibration(still: np.ndarray, left: np.ndarray, right: np.ndarray, sample_rate: int) -> dict:
    """
    Learn which gyro direction is "turn left" and how fast the user turns.
    Each input is (3, samples). Raises ValueError if the recordings don't look usable.
    """
    # Still recording -> gyro offset and noise level
    bias = np.median(still, axis=1, keepdims=True)
    noise = np.linalg.norm(_smooth(still - bias, sample_rate), axis=0).max()

    # Turn recordings -> peak angular velocity vector of the first fast movement
    def first_turn(rec: np.ndarray) -> np.ndarray:
        # Use the FIRST fast movement, in case the head already came back.
        gyro = _smooth(rec - bias, sample_rate)
        speed = np.linalg.norm(gyro, axis=0)
        start = int(np.argmax(speed > 0.5 * speed.max()))
        peak = start + int(np.argmax(speed[start:start + int(0.3 * sample_rate)]))
        return gyro[:, peak]

    v_left, v_right = first_turn(left), first_turn(right)
    n_left, n_right = np.linalg.norm(v_left), np.linalg.norm(v_right)

    # Quality checks: turns clearly above noise, left and right roughly opposite
    if min(n_left, n_right) <= 3 * noise:
        raise ValueError(
            "no clear head turn (turn faster, and keep still in step 1) "
            f"[still={noise:.3g}, left={n_left:.3g}, right={n_right:.3g}; turns must exceed 3x still]")
    if v_left @ v_right > -0.7 * n_left * n_right:
        raise ValueError("left and right turns were not opposite movements")

    # Turn axis (positive = left) and the user's turn speed
    axis = v_left - v_right
    axis /= np.linalg.norm(axis)
    return {
        "bias": bias.ravel().tolist(),
        "axis": axis.tolist(),  # positive along this axis = turning left
        "turn_speed": float(min(v_left @ axis, -(v_right @ axis))),
    }


def detect_head_turn(gyro_data: np.ndarray | None, sample_rate: int, max_age: float,
                     calibration: dict | None) -> tuple[str | None, float, str | None]:
    """
    Return (command, strength, moved):
      command  '3' (LEFT), '4' (RIGHT) or None
      strength current peak turn speed relative to the threshold (>1 = triggers, positive = left)
      moved    direction ('3'/'4') of the FIRST clear head movement in the window, even one too
               slow to trigger, or None. Used to recognize the head coming back afterwards.
    Gyro data older than max_age seconds is ignored.
    """
    if calibration is None or gyro_data is None:
        return None, 0.0, None
    # Latest samples: at most HEAD_WINDOW_S and at most max_age seconds
    n_smooth = max(1, int(HEAD_SMOOTH_S * sample_rate))
    n = int(min(HEAD_WINDOW_S, max_age) * sample_rate)
    if n < n_smooth:
        return None, 0.0, None
    # Project onto the turn axis, smooth, and scale so that 1.0 = trigger threshold
    bias = np.array(calibration["bias"])[:, None]
    yaw = np.array(calibration["axis"]) @ (gyro_data[:, -n:] - bias)
    yaw = _smooth(yaw, sample_rate)[0] / (HEAD_TURN_RATIO * calibration["turn_speed"])

    # Direction of the first clear movement
    strength = float(yaw[np.argmax(np.abs(yaw))])
    moves = np.flatnonzero(np.abs(yaw) >= HEAD_MOVE_RATIO)
    if len(moves) == 0:
        return None, strength, None
    moved = '3' if yaw[moves[0]] > 0 else '4'
    # Direction of the first movement above the trigger threshold
    hits = np.flatnonzero(np.abs(yaw) >= 1.0)
    if len(hits) == 0:
        return None, strength, moved
    # Only the first movement can be a turn: a later opposite one is the head coming back
    # (also when the first movement was too slow to trigger).
    command = '3' if yaw[hits[0]] > 0 else '4'
    return (command if command == moved else None), strength, moved
