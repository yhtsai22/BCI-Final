"""
Head-turn calibration: records the gyroscope while the user keeps still, turns the head
left and turns it right, learns which gyro direction is "left" and how fast this user turns,
and saves head_calibration.json (project root), which starter_car.py loads automatically.

Usage:
    python head/record.py                     # real headset (stream name contains 083703)
    python head/record.py --stream 083703     # a different headset

Takes about 20 s: each of the 3 steps is a 3 s countdown and 2 s of recording.
Turn the head at the speed you will use while driving.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from bci_car import runner
from bci_car.head import HEAD_CALIBRATION_FILE, check_gyro, fit_head_calibration
from starter_car import GYRO_INDICES

RECORD_S = 2.0                          # recording length of each step
GYRO_ROWS = slice(0, len(GYRO_INDICES))  # only the gyro is read here
MAX_ATTEMPTS = 3


# Wait `seconds`, then return the gyro data of that period
def _record_gyro(receiver, seconds: float) -> np.ndarray:
    time.sleep(seconds)
    return receiver.get_buffer()[GYRO_ROWS, -int(seconds * receiver.sample_rate):].astype(np.float64)


def calibrate_head(receiver) -> dict | None:
    """Guide the user through one left and one right head turn. None if it keeps failing."""
    def countdown(text: str):
        print(f"\n{text}")
        for n in (3, 2, 1):
            print(f"  {n}...", flush=True)
            time.sleep(1.0)

    print("\n=== Head-turn calibration (turn at the speed you will use while driving) ===")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        # Record still -> left turn -> right turn
        countdown("[1/3] Look straight ahead and keep STILL.")
        print("  >> HOLD STILL", flush=True)
        still = _record_gyro(receiver, RECORD_S)
        countdown("[2/3] Get ready to turn your head LEFT.")
        print("  >> TURN LEFT NOW!", flush=True)
        left = _record_gyro(receiver, RECORD_S)
        countdown("[3/3] Face forward again. Get ready to turn your head RIGHT.")
        print("  >> TURN RIGHT NOW!", flush=True)
        right = _record_gyro(receiver, RECORD_S)
        print("\nFace forward again...", flush=True)
        time.sleep(2.0)
        try:
            return fit_head_calibration(still, left, right, receiver.sample_rate)
        except ValueError as e:
            print(f"[WARN] Calibration attempt {attempt}/{MAX_ATTEMPTS} failed: {e}")
    return None


def main():
    # Command-line arguments
    parser = argparse.ArgumentParser(description="Head-turn (gyroscope) calibration")
    parser.add_argument("--stream", default="083703", help="LSL stream name keyword (default: 083703)")
    args = parser.parse_args()

    # Connect to our headset, reading only the gyro channels
    receiver = runner.open_receiver(args, GYRO_INDICES, buffer_s=RECORD_S)
    if receiver is None:
        return
    try:
        # Check that the gyroscope is there and sending data
        stream_name = check_gyro(receiver, GYRO_INDICES, GYRO_ROWS)
        if stream_name is None:
            return
        # Calibrate and save
        calibration = calibrate_head(receiver)
        if calibration is None:
            print("[FAIL] Head calibration failed. Try again: keep still in step 1, and turn faster.")
            return
        HEAD_CALIBRATION_FILE.write_text(
            json.dumps({"stream": stream_name, **calibration}, indent=2), encoding="utf-8")
        print(f"[OK] Head calibration saved to {HEAD_CALIBRATION_FILE.name} — starter_car.py will use it.")
    finally:
        receiver.close()


if __name__ == "__main__":
    main()
