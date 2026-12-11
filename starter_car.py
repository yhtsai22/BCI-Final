"""
====================================================================
BCI Mind-Controlled Car Experiment - Stage 0 Starter Skeleton
====================================================================
Description:
  This script provides an open-ended starter template with underlying 
  communications pre-configured:
    1. Automatically resolves and streams LSL EEG data (maintains rolling buffer).
    2. Automatically manages Arduino car serial communication (supports mock mode).
    3. Provides real-time signal diagnostics (displays signal RMS and active command).

  You have full freedom to design your feature extraction pipeline
  (time-domain, frequency-domain, deep learning, etc.) and control logic.
  Implement your algorithm directly in `custom_bci_controller`!

Robot Car Command Mapping:
  - '0' : STOP
  - '1' : FORWARD
  - '2' : BACKWARD
  - '3' : LEFT
  - '4' : RIGHT

Usage:
  1. Offline / Mock Simulation:
     python starter_car.py --mock-car --mock-eeg
  2. Physical Hardware Connection (Auto-detects Bluetooth port & LSL EEG stream):
     python starter_car.py
====================================================================
"""

import argparse
import json
import re
import time
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt, detrend, find_peaks

# Import core communication modules
from core import CarController, LSLReceiver


# ====================================================================
# [Student Algorithm Zone] Implement your BCI algorithm here
# ====================================================================
#
# Strategy: rapid voluntary blinking -> one FORWARD burst (FORWARD_S seconds),
# then STOP and ignore everything for COOLDOWN_S seconds.
# Turning the head left/right (gyroscope) -> one LEFT/RIGHT burst (TURN_S seconds),
# followed by the same cooldown. Only one action runs at a time.
#
# Blinks show up as large, slow (~0.2-0.4 s) deflections on the frontal
# electrodes Fp1/Fp2, in phase on both. So we:
#   1. Average Fp1+Fp2, remove the linear trend, low-pass at 10 Hz.
#   2. Count blink peaks (prominence above threshold, >=150 ms apart).
#   3. Trigger if enough blinks in the window AND the latest blink is recent.
#      Blinks made during the burst or cooldown never count.
#   4. Optionally reject windows above MAX_FRONTAL_P2P_UV (currently disabled).

# Receiver channel layout (indices into the Cygnus stream:
# 0=Fp1, 1=Fp2, 2=T7, 3=T8, 4=O1, 5=O2, 6=Fz, 7=Pz,
# 8=Gyro-x, 9=Gyro-y, 10=Gyro-z, 11=Acc-x, 12=Acc-y, 13=Acc-z)
EEG_INDICES = (0, 1)        # Fp1, Fp2 only
GYRO_INDICES = (8, 9, 10)   # Gyro-x, Gyro-y, Gyro-z
CHANNEL_INDICES = EEG_INDICES + GYRO_INDICES
N_EEG = len(EEG_INDICES)

# --- Tunable parameters (watch the live log values to tune them) ---
BLINK_THRESHOLD_UV = 80.0    # Min peak prominence (uV) of a blink on mean(Fp1, Fp2)
MIN_BLINK_INTERVAL_S = 0.15  # Two peaks closer than this count as one blink
BLINKS_TO_START = 3          # Blinks needed in the window to trigger a forward burst
FORWARD_S = 0.8              # How long the car drives forward per trigger
TURN_S = 0.8                 # How long the car turns left/right per head turn
COOLDOWN_S = 3.0             # After any burst, stay stopped this long
MAX_LAST_BLINK_AGE_S = 0.8   # Latest blink must be this recent to trigger
MAX_FRONTAL_P2P_UV = float("inf")  # Artifact limit, disabled (was 2000.0 to reject electrode pops)
BLINK_POLARITY = 0           # +1: blinks go up, -1: blinks go down, 0: auto-detect
LOWPASS_HZ = 10.0
HEAD_TURN_RATIO = 0.5        # Head turn = this fraction of the calibrated turn speed (lower = more sensitive)
HEAD_WINDOW_S = 0.5          # Only look at the latest this many seconds of gyro data
HEAD_SMOOTH_S = 0.05         # Gyro moving-average length
HEAD_CALIBRATION_FILE = Path(__file__).with_name("head_calibration.json")

# Current action plus time.monotonic() deadlines of its burst and the cooldown after it
_state = {"action": "0", "action_until": float("-inf"), "cooldown_until": float("-inf")}
_head_calibration: dict | None = None  # None = head-turn control off
LAST_DEBUG: dict = {}  # Filled by custom_bci_controller for the console log
_sos_cache: dict = {}


def _lowpass(data: np.ndarray, sample_rate: int) -> np.ndarray:
    """Linear detrend + zero-phase Butterworth low-pass along the time axis."""
    if sample_rate not in _sos_cache:
        _sos_cache[sample_rate] = butter(4, LOWPASS_HZ, btype="low", fs=sample_rate, output="sos")
    return sosfiltfilt(_sos_cache[sample_rate], detrend(data, axis=-1), axis=-1)


def detect_blinks(eeg_data: np.ndarray, sample_rate: int) -> dict:
    """Return blink count, timing and artifact info for one EEG window."""
    filtered = _lowpass(eeg_data.astype(np.float64), sample_rate)
    frontal = filtered.mean(axis=0)  # mean of Fp1, Fp2
    frontal_p2p = float(np.ptp(frontal))

    polarity = BLINK_POLARITY
    if polarity == 0:
        # Blinks are sharp excursions away from a flat baseline, so the
        # side that sticks out further from the median is the blink side.
        med = np.median(frontal)
        polarity = 1 if (frontal.max() - med) >= (med - frontal.min()) else -1

    peaks, _ = find_peaks(
        polarity * frontal,
        prominence=BLINK_THRESHOLD_UV,
        distance=max(1, int(MIN_BLINK_INTERVAL_S * sample_rate)),
    )

    n_samples = frontal.shape[0]
    blink_ages = (n_samples - 1 - peaks) / sample_rate  # seconds ago, latest blink last

    return {
        "blinks": int(len(peaks)),
        "blink_ages": blink_ages,
        "frontal_p2p": frontal_p2p,
        "artifact": frontal_p2p > MAX_FRONTAL_P2P_UV,
    }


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


def detect_head_turn(gyro_data: np.ndarray, sample_rate: int, max_age: float) -> tuple[str | None, float]:
    """
    Return (command, strength): command is '3' (LEFT), '4' (RIGHT) or None; strength is the
    current peak turn speed relative to the threshold (>1 = triggers, positive = left).
    Gyro data older than max_age seconds is ignored.
    """
    if _head_calibration is None or gyro_data is None:
        return None, 0.0
    n_smooth = max(1, int(HEAD_SMOOTH_S * sample_rate))
    n = int(min(HEAD_WINDOW_S, max_age) * sample_rate)
    if n < n_smooth:
        return None, 0.0
    bias = np.array(_head_calibration["bias"])[:, None]
    yaw = np.array(_head_calibration["axis"]) @ (gyro_data[:, -n:] - bias)
    yaw = _smooth(yaw, sample_rate)[0] / (HEAD_TURN_RATIO * _head_calibration["turn_speed"])

    strength = float(yaw[np.argmax(np.abs(yaw))])
    hits = np.flatnonzero(np.abs(yaw) >= 1.0)
    if len(hits) == 0:
        return None, strength
    # The first crossing is the turn itself; a later opposite one is the head coming back.
    return ('3' if yaw[hits[0]] > 0 else '4'), strength


def _start_action(command: str, duration: float, now: float):
    _state["action"] = command
    _state["action_until"] = now + duration
    _state["cooldown_until"] = now + duration + COOLDOWN_S


def custom_bci_controller(eeg_data: np.ndarray, sample_rate: int, gyro_data: np.ndarray | None = None) -> str:
    """
    Process the latest EEG data window and return the robot car control command.

    :param eeg_data: NumPy array of shape (channels, samples), channels ordered
                     as CHANNEL_INDICES -> (Fp1, Fp2).
    :param sample_rate: Sampling rate in Hz (default: 1000)
    :param gyro_data: Optional array of shape (3, samples) -> (Gyro-x, Gyro-y, Gyro-z).
    :return: Command character ('0'=STOP, '1'=FORWARD, '2'=BACKWARD, '3'=LEFT, '4'=RIGHT)
    """
    info = detect_blinks(eeg_data, sample_rate)

    now = time.monotonic()
    # Only use data from after the last cooldown ended; the windows still hold
    # older blinks/turns, which would otherwise re-trigger the car immediately.
    fresh_s = now - _state["cooldown_until"]
    info["yaw"] = detect_head_turn(gyro_data, sample_rate, float("inf"))[1]

    if fresh_s >= 0:
        ages = info["blink_ages"]
        ages = ages[ages < fresh_s]
        # Head turns go first: moving the head also shakes the EEG, which can look like blinks.
        turn, _ = detect_head_turn(gyro_data, sample_rate, fresh_s)
        if turn:
            _start_action(turn, TURN_S, now)
        elif (
            not info["artifact"]
            and len(ages) >= BLINKS_TO_START
            and ages[-1] <= MAX_LAST_BLINK_AGE_S
        ):
            _start_action('1', FORWARD_S, now)

    active = now < _state["action_until"]
    info["phase"] = "GO  " if active else "WAIT" if now < _state["cooldown_until"] else "IDLE"

    LAST_DEBUG.clear()
    LAST_DEBUG.update(info)

    return _state["action"] if active else '0'


# ====================================================================
# Main Execution Pipeline (Hardware communication & I/O loop)
# ====================================================================

def _record_gyro(receiver: LSLReceiver, seconds: float) -> np.ndarray:
    time.sleep(seconds)
    return receiver.get_buffer()[N_EEG:, -int(seconds * receiver.sample_rate):].astype(np.float64)


def calibrate_head(receiver: LSLReceiver, record_s: float) -> dict | None:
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
        still = _record_gyro(receiver, record_s)
        countdown("[2/3] Get ready to turn your head LEFT.")
        print("  >> TURN LEFT NOW!", flush=True)
        left = _record_gyro(receiver, record_s)
        countdown("[3/3] Face forward again. Get ready to turn your head RIGHT.")
        print("  >> TURN RIGHT NOW!", flush=True)
        right = _record_gyro(receiver, record_s)
        print("\nFace forward again...", flush=True)
        time.sleep(2.0)
        try:
            return fit_head_calibration(still, left, right, receiver.sample_rate)
        except ValueError as e:
            print(f"[WARN] Calibration attempt {attempt}/3 failed: {e}")
    return None


def setup_head_control(receiver: LSLReceiver, record_s: float, recalibrate: bool):
    """Load the saved head calibration, or run (and save) a new one."""
    global _head_calibration
    if receiver.mock:
        print("[INFO] Mock EEG has no gyroscope: head-turn control is off.")
        return
    try:
        stream_info = receiver.inlet.info(timeout=5.0)
        stream_name = stream_info.name()
        labels = re.findall(r"<label>(.*?)</label>", stream_info.as_xml())
    except Exception as e:
        print(f"[WARN] Could not read the stream's channel list ({e}): head-turn control is off.")
        return
    gyro_labels = [labels[i] if i < len(labels) else None for i in GYRO_INDICES]
    if gyro_labels != ["Gyro-x", "Gyro-y", "Gyro-z"]:
        print(f"[WARN] No gyroscope where expected (found {gyro_labels}): head-turn control is off.")
        return

    if not receiver.get_buffer()[N_EEG:].any():
        print("[WARN] The gyroscope channels are all 0 (the headset/Cygnus is not sending gyro data): "
              "head-turn control is off.")
        return

    if not recalibrate and HEAD_CALIBRATION_FILE.exists():
        try:
            saved = json.loads(HEAD_CALIBRATION_FILE.read_text(encoding="utf-8"))
            if saved["stream"] == stream_name:
                _head_calibration = {k: saved[k] for k in ("bias", "axis", "turn_speed")}
                print("[OK] Loaded head calibration (use --calibrate-head to redo it).")
                return
            print("[INFO] Saved head calibration is for another headset, recalibrating.")
        except (ValueError, KeyError, TypeError):
            print("[WARN] Saved head calibration is unreadable, recalibrating.")

    _head_calibration = calibrate_head(receiver, record_s)
    if _head_calibration is None:
        print("[WARN] Head calibration failed: head-turn control is off, blinking still works.")
        return
    HEAD_CALIBRATION_FILE.write_text(
        json.dumps({"stream": stream_name, **_head_calibration}, indent=2), encoding="utf-8")
    print(f"[OK] Head calibration saved to {HEAD_CALIBRATION_FILE.name}.")


def main():
    global BLINK_THRESHOLD_UV
    parser = argparse.ArgumentParser(description="BCI Mind-Controlled Car (Stage 0 Starter Skeleton)")
    parser.add_argument("--port", type=str, default=None, help="Car serial port (e.g., COM13)")
    # Several groups' Cygnus headsets stream on the same network, so lock onto ours
    # (device STEEG_DG083703 -> stream "Cygnus-083703-RawEEG") instead of the first one found.
    parser.add_argument("--stream", type=str, default="083703", help="LSL stream name keyword (default: 083703 = our headset)")
    parser.add_argument("--window", type=float, default=2.0, help="Analysis window length in seconds (default: 2.0, fits several rapid blinks)")
    parser.add_argument("--blink-threshold", type=float, default=None, help=f"Blink peak prominence in uV (default: {BLINK_THRESHOLD_UV})")
    parser.add_argument("--slow-steps", type=int, default=3, help="Number of SPEED_DOWN ('6') steps sent at startup to slow the car (default: 3, 0 = keep speed)")
    parser.add_argument("--calibrate-head", action="store_true", help="Redo the head-turn calibration (runs automatically the first time)")
    parser.add_argument("--mock-car", action="store_true", help="Enable simulated car mode (use when no car hardware is available)")
    parser.add_argument("--mock-eeg", action="store_true", help="Enable synthetic EEG mode (use when no EEG headset is available)")
    args = parser.parse_args()

    if args.blink_threshold is not None:
        BLINK_THRESHOLD_UV = args.blink_threshold

    print("=" * 68)
    print(">> BCI Mind-Controlled Car - Stage 0 Starter Skeleton Started")
    print(f">> Configuration: Window={args.window}s")
    print("=" * 68)

    # 1. Initialize robot car controller
    car = CarController(port=args.port, mock=args.mock_car)

    # Slow the car down: each '6' lowers the firmware's linear speed by one step.
    # force=True bypasses the duplicate-command filter; 0.2s gap matches manual_test.py.
    if args.slow_steps > 0:
        print(f"[INFO] Lowering car speed by {args.slow_steps} step(s)...")
        for _ in range(args.slow_steps):
            car.send_command('6', force=True)
            time.sleep(0.2)
        car.send_command('0', force=True)

    # 2. Initialize LSL receiver (Fp1, Fp2 for blink detection + gyroscope for head turns)
    sample_rate = 1000
    buffer_s = max(args.window, 2.0)  # head calibration records 2 s at a time
    receiver = LSLReceiver(
        stream_name=args.stream,
        channel_count=len(CHANNEL_INDICES),
        channel_indices=CHANNEL_INDICES,
        sample_rate=sample_rate,
        buffer_seconds=buffer_s,
        mock=args.mock_eeg
    )

    # LSLReceiver falls back to ANY headset on the network if ours is missing, which
    # would let another group drive the car, so refuse to continue in that case.
    if not receiver.mock:
        stream_name = receiver.inlet.info(timeout=5.0).name()
        if args.stream.lower() not in stream_name.lower():
            print(f"\n[FAIL] Headset '{args.stream}' not found; '{stream_name}' belongs to another headset. Stopping.")
            print("[HINT] Start streaming in Cygnus, or pick your headset, e.g. --stream 083703")
            car.stop()
            car.close()
            receiver.close()
            return

    print(f"\n[INFO] Waiting for data buffer to fill ({buffer_s}s)...")
    while not receiver.is_ready():
        time.sleep(0.2)
    setup_head_control(receiver, record_s=2.0, recalibrate=args.calibrate_head)
    print("[OK] System ready! Streaming EEG data...\n")

    try:
        while True:
            # Retrieve latest data buffer (channels, samples)
            buffer = receiver.get_buffer()
            eeg_buffer = buffer[:N_EEG, -int(args.window * receiver.sample_rate):]
            gyro_buffer = buffer[N_EEG:]

            # Signal quality metric (Root Mean Square amplitude)
            rms = np.sqrt(np.mean(eeg_buffer ** 2))

            # Execute student custom controller
            command = custom_bci_controller(eeg_buffer, receiver.sample_rate, gyro_buffer)

            # Real-time console diagnostics
            cmd_desc = {'0': 'STOP', '1': 'FORWARD', '2': 'BACKWARD', '3': 'LEFT', '4': 'RIGHT'}.get(command, command)
            d = LAST_DEBUG
            log_str = (
                f"\r[{time.strftime('%H:%M:%S')}] "
                f"RMS: {rms:7.1f}uV | Fp p2p: {d.get('frontal_p2p', 0):7.1f} | "
                f"Blinks: {d.get('blinks', 0)}{' ART' if d.get('artifact') else '    '} | "
                f"Head: {d.get('yaw', 0) * 100:+5.0f}% | {d.get('phase', '')} | "
                f"Command: '{command}' ({cmd_desc})   "
            )
            print(log_str, end="", flush=True)

            # Send command to car
            car.send_command(command)

            # Main loop rate (200ms update interval), waking early if needed so
            # the burst ends on time
            remaining = _state["action_until"] - time.monotonic()
            time.sleep(min(0.2, remaining) if remaining > 0 else 0.2)

    except KeyboardInterrupt:
        print("\n\n[INFO] Interrupted by user. Safely shutting down...")
    finally:
        car.stop()
        car.close()
        receiver.close()
        print("[INFO] Program terminated successfully.")


if __name__ == "__main__":
    main()
