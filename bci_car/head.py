"""
Head-turn detection from the headset gyroscope (moved unchanged from starter_car.py).

Turning the head left/right -> one LEFT/RIGHT command. A short calibration learns which
gyro direction is "left" and how fast this user turns their head.
"""

import json
import re
import time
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


def fit_head_calibration(still: np.ndarray, left: np.ndarray, right: np.ndarray, sample_rate: int) -> dict:
    """
    Learn which gyro direction is "turn left" and how fast the user turns.
    Each input is (3, samples). Raises ValueError if the recordings don't look usable.
    """
    bias = np.median(still, axis=1, keepdims=True)
    noise = np.linalg.norm(_smooth(still - bias, sample_rate), axis=0).max()

    def first_turn(rec: np.ndarray) -> np.ndarray:
        # Use the FIRST fast movement, in case the head already came back.
        gyro = _smooth(rec - bias, sample_rate)
        speed = np.linalg.norm(gyro, axis=0)
        start = int(np.argmax(speed > 0.5 * speed.max()))
        peak = start + int(np.argmax(speed[start:start + int(0.3 * sample_rate)]))
        return gyro[:, peak]

    v_left, v_right = first_turn(left), first_turn(right)
    n_left, n_right = np.linalg.norm(v_left), np.linalg.norm(v_right)
    if min(n_left, n_right) <= 3 * noise:
        raise ValueError(
            "no clear head turn (turn faster, and keep still in step 1) "
            f"[still={noise:.3g}, left={n_left:.3g}, right={n_right:.3g}; turns must exceed 3x still]")
    if v_left @ v_right > -0.7 * n_left * n_right:
        raise ValueError("left and right turns were not opposite movements")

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
    n_smooth = max(1, int(HEAD_SMOOTH_S * sample_rate))
    n = int(min(HEAD_WINDOW_S, max_age) * sample_rate)
    if n < n_smooth:
        return None, 0.0, None
    bias = np.array(calibration["bias"])[:, None]
    yaw = np.array(calibration["axis"]) @ (gyro_data[:, -n:] - bias)
    yaw = _smooth(yaw, sample_rate)[0] / (HEAD_TURN_RATIO * calibration["turn_speed"])

    strength = float(yaw[np.argmax(np.abs(yaw))])
    moves = np.flatnonzero(np.abs(yaw) >= HEAD_MOVE_RATIO)
    if len(moves) == 0:
        return None, strength, None
    moved = '3' if yaw[moves[0]] > 0 else '4'
    hits = np.flatnonzero(np.abs(yaw) >= 1.0)
    if len(hits) == 0:
        return None, strength, moved
    # Only the first movement can be a turn: a later opposite one is the head coming back
    # (also when the first movement was too slow to trigger).
    command = '3' if yaw[hits[0]] > 0 else '4'
    return (command if command == moved else None), strength, moved


def _record_gyro(receiver, gyro_rows: slice, seconds: float) -> np.ndarray:
    time.sleep(seconds)
    return receiver.get_buffer()[gyro_rows, -int(seconds * receiver.sample_rate):].astype(np.float64)


def calibrate_head(receiver, gyro_rows: slice, record_s: float) -> dict | None:
    """Guide the user through one left and one right head turn. None if it keeps failing."""
    def countdown(text: str):
        print(f"\n{text}")
        for n in (3, 2, 1):
            print(f"  {n}...", flush=True)
            time.sleep(1.0)

    print("\n=== Head-turn calibration (turn at the speed you will use while driving) ===")
    for attempt in range(1, 4):
        countdown("[1/3] Look straight ahead and keep STILL.")
        print("  >> HOLD STILL", flush=True)
        still = _record_gyro(receiver, gyro_rows, record_s)
        countdown("[2/3] Get ready to turn your head LEFT.")
        print("  >> TURN LEFT NOW!", flush=True)
        left = _record_gyro(receiver, gyro_rows, record_s)
        countdown("[3/3] Face forward again. Get ready to turn your head RIGHT.")
        print("  >> TURN RIGHT NOW!", flush=True)
        right = _record_gyro(receiver, gyro_rows, record_s)
        print("\nFace forward again...", flush=True)
        time.sleep(2.0)
        try:
            return fit_head_calibration(still, left, right, receiver.sample_rate)
        except ValueError as e:
            print(f"[WARN] Calibration attempt {attempt}/3 failed: {e}")
    return None


def setup_head_control(receiver, gyro_indices: tuple, gyro_rows: slice,
                       record_s: float, recalibrate: bool) -> dict | None:
    """
    Load the saved head calibration, or run (and save) a new one.
    gyro_indices: stream channel indices of the gyro; gyro_rows: where they sit in the buffer.
    Returns the calibration, or None if head-turn control is off.
    """
    if getattr(receiver, "mock", False) or getattr(receiver, "replay", False):
        print("[INFO] Mock/replay EEG has no live gyroscope: head-turn control is off.")
        return None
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

    if not receiver.get_buffer()[gyro_rows].any():
        print("[WARN] The gyroscope channels are all 0 (the headset/Cygnus is not sending gyro data): "
              "head-turn control is off.")
        return None

    if not recalibrate and HEAD_CALIBRATION_FILE.exists():
        try:
            saved = json.loads(HEAD_CALIBRATION_FILE.read_text(encoding="utf-8"))
            if saved["stream"] == stream_name:
                print("[OK] Loaded head calibration (use --calibrate-head to redo it).")
                return {k: saved[k] for k in ("bias", "axis", "turn_speed")}
            print("[INFO] Saved head calibration is for another headset, recalibrating.")
        except (ValueError, KeyError, TypeError):
            print("[WARN] Saved head calibration is unreadable, recalibrating.")

    calibration = calibrate_head(receiver, gyro_rows, record_s)
    if calibration is None:
        print("[WARN] Head calibration failed: head-turn control is off.")
        return None
    HEAD_CALIBRATION_FILE.write_text(
        json.dumps({"stream": stream_name, **calibration}, indent=2), encoding="utf-8")
    print(f"[OK] Head calibration saved to {HEAD_CALIBRATION_FILE.name}.")
    return calibration
