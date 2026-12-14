"""
====================================================================
BCI Mind-Controlled Car - HYBRID version (alpha EEG + head turns)
====================================================================
Controls:
  - FORWARD : close the eyes. While the alpha rhythm (8-13 Hz over O1/O2) stays high,
              the car keeps driving forward. Open the eyes -> STOP.          [EEG]
  - LEFT    : turn the head to the left  -> one LEFT burst  (gyroscope)      [movement]
  - RIGHT   : turn the head to the right -> one RIGHT burst (gyroscope)      [movement]
  - STOP    : anything else.
The driver keeps the eyes closed and a teammate calls out what to do.

Setup (once per person / headset):
  1. python alpha/record.py          eyes open/closed calibration -> alpha_calibration.json
  2. python starter_car.py           head-turn calibration runs the first time

Usage:
  python starter_car.py                              real car + headset
  python starter_car.py --mock-car                   headset only, no car
  python starter_car.py --mock-car --mock-eeg        no hardware at all
  python starter_car.py --replay alpha/recordings/<folder>   test on a recording
  python starter_car.py --calibrate-head             redo the head-turn calibration

The pure-EEG version (SSVEP) is starter_car_eeg.py.
====================================================================
"""

import argparse

import numpy as np

from bci_car import runner
from bci_car.alpha import AlphaDetector, load_alpha_calibration
from bci_car.head import detect_head_turn, setup_head_control

# ====================================================================
# [Student Algorithm Zone]
# ====================================================================

# Receiver channel layout (indices into the Cygnus stream:
# 0=Fp1, 1=Fp2, 2=T7, 3=T8, 4=O1, 5=O2, 6=Fz, 7=Pz,
# 8=Gyro-x, 9=Gyro-y, 10=Gyro-z, 11=Acc-x, 12=Acc-y, 13=Acc-z)
EEG_NAMES = ("Fp1", "Fp2", "O1", "O2", "Pz")
EEG_INDICES = (0, 1, 4, 5, 7)
GYRO_INDICES = (8, 9, 10)
CHANNEL_INDICES = EEG_INDICES + GYRO_INDICES
N_EEG = len(EEG_INDICES)
GYRO_ROWS = slice(N_EEG, N_EEG + len(GYRO_INDICES))

# --- Tunable parameters ---
TURN_S = 0.8                 # How long the car turns left/right per head turn
TURN_COOLDOWN_S = 3.0        # After a turn, ignore head movement this long (the head coming back)
ALPHA_FREEZE_S = 0.5         # After a turn burst, ignore alpha this long (movement pollutes O1/O2)

_state = {"action": "0", "action_until": float("-inf"), "cooldown_until": float("-inf")}
_alpha: AlphaDetector | None = None      # None = alpha control off
_head_calibration: dict | None = None    # None = head-turn control off


def custom_bci_controller(eeg_data: np.ndarray, sample_rate: int, gyro_data: np.ndarray | None,
                          now: float) -> tuple[str, str]:
    """
    :param eeg_data: (channels, samples), channels ordered as EEG_NAMES
    :param gyro_data: (3, samples) -> (Gyro-x, Gyro-y, Gyro-z), or None
    :param now: current time in seconds (monotonic)
    :return: (command, status text for the console)
             command: '0'=STOP, '1'=FORWARD, '3'=LEFT, '4'=RIGHT
    """
    # 1. Head turn -> LEFT/RIGHT burst. Only look at gyro data from after the cooldown,
    #    so the head coming back to the middle does not trigger the opposite turn.
    fresh_s = now - _state["cooldown_until"]
    turn, yaw = detect_head_turn(gyro_data, sample_rate, float("inf"), _head_calibration)
    if fresh_s >= 0:
        turn, _ = detect_head_turn(gyro_data, sample_rate, fresh_s, _head_calibration)
        if turn:
            _state["action"] = turn
            _state["action_until"] = now + TURN_S
            _state["cooldown_until"] = now + TURN_S + TURN_COOLDOWN_S
    turning = now < _state["action_until"]

    # 2. Alpha -> FORWARD while the eyes stay closed (not during / right after a turn).
    eyes_closed = False
    if _alpha is not None:
        if now >= _state["action_until"] + ALPHA_FREEZE_S:
            _alpha.update(eeg_data, sample_rate, now)
        eyes_closed = _alpha.closed

    if turning:
        command, phase = _state["action"], "TURN"
    elif eyes_closed:
        command, phase = '1', "GO  "
    else:
        command, phase = '0', "IDLE"

    if _alpha is not None:
        alpha_txt = (f"Alpha {_alpha.value:+.2f}/{_alpha.on:+.2f}"
                     f"{' CLOSED' if eyes_closed else ' open  '}{' ART' if _alpha.artifact else '    '}")
    else:
        alpha_txt = "Alpha OFF"
    return command, f"{alpha_txt} | Head {yaw * 100:+5.0f}% | {phase}"


# ====================================================================
# Main
# ====================================================================

def main():
    global _alpha, _head_calibration
    parser = argparse.ArgumentParser(description="BCI car - hybrid version (alpha + head turns)")
    runner.add_common_args(parser)
    parser.add_argument("--calibrate-head", action="store_true",
                        help="Redo the head-turn calibration (runs automatically the first time)")
    parser.add_argument("--no-alpha", action="store_true", help="Turn alpha (forward) control off")
    args = parser.parse_args()

    print("=" * 68)
    print(">> BCI Car - HYBRID: eyes closed (alpha) = forward, head turn = left/right")
    print("=" * 68)

    car = runner.open_car(args)
    receiver = runner.open_receiver(args, CHANNEL_INDICES, buffer_s=2.0)
    if receiver is None:
        car.stop()
        car.close()
        return

    if not args.no_alpha:
        cal = load_alpha_calibration(receiver.stream_name)
        if cal is not None:
            rows = [EEG_NAMES.index(c) for c in cal["channels"] if c in EEG_NAMES]
            if len(rows) == len(cal["channels"]):
                _alpha = AlphaDetector(cal, rows)
                print(f"[OK] Alpha control on: {'+'.join(cal['channels'])}, "
                      f"{cal['band'][0]:.1f}-{cal['band'][1]:.1f} Hz, verdict '{cal['verdict']}'.")
            else:
                print(f"[WARN] Alpha calibration uses channels {cal['channels']} that are not read "
                      f"here ({EEG_NAMES}).")
        if _alpha is None:
            print("[WARN] Alpha control is OFF: the car cannot drive forward.")

    _head_calibration = setup_head_control(receiver, GYRO_INDICES, GYRO_ROWS, record_s=2.0,
                                           recalibrate=args.calibrate_head)

    def step(buffer, fs, now):
        return custom_bci_controller(buffer[:N_EEG], fs, buffer[GYRO_ROWS], now)

    runner.run(car, receiver, step)


if __name__ == "__main__":
    main()
