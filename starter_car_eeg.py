"""
====================================================================
BCI Mind-Controlled Car - PURE EEG version (SSVEP + alpha)
====================================================================
Controls (all EEG, no artifacts, no gyroscope):
  - FORWARD : look at the top box once -> the car keeps driving forward (latched),
              the eyes can rest on the centre +.
  - LEFT    : look at the left box  -> turns while you look, then back to forward.
  - RIGHT   : look at the right box -> turns while you look, then back to forward.
  - STOP    : close the eyes (alpha rhythm) -> stop and clear the forward latch.

Setup (once per person / headset):
  1. python ssvep/record.py --freqs "6.5,7.5,14,16,17,19"   pick 3 strong frequencies
  2. python alpha/record.py                                  eyes-closed stop
  3. python ssvep/calibrate_drive.py --freqs F L R           -> ssvep_drive_calibration.json
     (--quick on site: ~1.5 min)

Usage:
  python starter_car_eeg.py                         real car + headset (opens the box window)
  python starter_car_eeg.py --mock-car              headset only
  python starter_car_eeg.py --fullscreen            box window fullscreen
  python starter_car_eeg.py --replay ssvep/drive_recordings/<folder>   test on a recording

The hybrid version (alpha + head turns) is on branch feature/hybrid-alpha-head.
====================================================================
"""

import argparse

import numpy as np

from bci_car import runner
from bci_car.alpha import AlphaDetector, load_alpha_calibration
from bci_car.ssvep_drive import (DriveStateMachine, SsvepDetector, StimulusProcess,
                                 load_ssvep_calibration)

# ====================================================================
# [Student Algorithm Zone]
# ====================================================================

# Stream indices: 0=Fp1, 1=Fp2, 2=T7, 3=T8, 4=O1, 5=O2, 6=Fz, 7=Pz
EEG_NAMES = ("O1", "O2", "Pz")
CHANNEL_INDICES = (4, 5, 7)

_ssvep: SsvepDetector | None = None
_alpha: AlphaDetector | None = None
_drive = DriveStateMachine()


def custom_bci_controller(eeg_data: np.ndarray, sample_rate: int, now: float) -> tuple[str, str]:
    """
    :param eeg_data: (channels, samples), channels ordered as EEG_NAMES
    :return: (command, status text) command: '0'=STOP, '1'=FORWARD, '3'=LEFT, '4'=RIGHT
    """
    eyes_closed = _alpha.update(eeg_data, sample_rate, now) if _alpha is not None else False
    candidate = None if eyes_closed else _ssvep.update(eeg_data, sample_rate)
    command, phase = _drive.update(candidate, eyes_closed, now)

    z = " ".join(f"{k[0].upper()}{v:+5.1f}" for k, v in zip(("fwd", "left", "right"), _ssvep.z))
    alpha_txt = (f"Alpha {_alpha.value:+.2f}{'*' if eyes_closed else ' '}" if _alpha is not None
                 else "Alpha OFF")
    art = " ART" if _ssvep.artifact else "    "
    return command, f"z[{z}] thr {_ssvep.z_threshold:.1f}{art} | {alpha_txt} | {phase:<18}"


# ====================================================================
# Main
# ====================================================================

def main():
    global _ssvep, _alpha
    parser = argparse.ArgumentParser(description="BCI car - pure EEG version (SSVEP + alpha)")
    runner.add_common_args(parser)
    parser.add_argument("--no-display", action="store_true",
                        help="Do not open the box window (open ssvep/drive_display.py yourself)")
    parser.add_argument("--fullscreen", action="store_true", help="Box window fullscreen")
    parser.add_argument("--no-alpha-stop", action="store_true",
                        help="Run without the eyes-closed stop (NOT recommended)")
    args = parser.parse_args()

    print("=" * 68)
    print(">> BCI Car - PURE EEG: SSVEP boxes = forward(latched)/left/right, eyes closed = stop")
    print("=" * 68)

    car = runner.open_car(args)
    receiver = runner.open_receiver(args, CHANNEL_INDICES, buffer_s=2.5)
    if receiver is None:
        car.stop()
        car.close()
        return

    def rows_of(cal):
        if not all(c in EEG_NAMES for c in cal["channels"]):
            print(f"[FAIL] Calibration uses channels {cal['channels']}; this program reads {EEG_NAMES}.")
            return None
        return [EEG_NAMES.index(c) for c in cal["channels"]]

    cal = load_ssvep_calibration(receiver.stream_name)
    rows = rows_of(cal) if cal else None
    if rows is None:
        car.close()
        receiver.close()
        return
    _ssvep = SsvepDetector(cal, rows)
    print(f"[OK] SSVEP: forward {cal['freqs'][0]:g} Hz, left {cal['freqs'][1]:g} Hz, "
          f"right {cal['freqs'][2]:g} Hz, window {cal['window_s']:g} s, verdict '{cal['verdict']}'.")

    if not args.no_alpha_stop:
        acal = load_alpha_calibration(receiver.stream_name)
        arows = rows_of(acal) if acal else None
        if arows is None:
            print("[FAIL] The eyes-closed STOP needs alpha_calibration.json (python alpha/record.py), "
                  "or start with --no-alpha-stop.")
            car.close()
            receiver.close()
            return
        _alpha = AlphaDetector(acal, arows)
        print(f"[OK] Eyes-closed stop: {'+'.join(acal['channels'])}, verdict '{acal['verdict']}'.")
    else:
        print("[WARN] No eyes-closed stop: the only way to stop is Ctrl+C.")

    display = None
    if not args.no_display and not args.replay:
        display = StimulusProcess(cal["freqs"], cal.get("contrast", 0.7), args.fullscreen)
        print("[OK] Box window opened (F11 = fullscreen).")

    try:
        runner.run(car, receiver,
                   lambda buffer, fs, now: custom_bci_controller(buffer, fs, now),
                   on_command=display.show_command if display else None)
    finally:
        if display:
            display.close()


if __name__ == "__main__":
    main()
