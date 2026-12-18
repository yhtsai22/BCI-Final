"""
====================================================================
BCI Mind-Controlled Car - HYBRID version (alpha EEG + head turns)
====================================================================
Controls:
  - FORWARD : close the eyes. Once the alpha rhythm (8-13 Hz over O1/O2) has stayed high
              for ON_HOLD_S (0.8 s), the car drives ONE forward burst (FORWARD_S). For the
              next one, open the eyes and close them again.                [EEG]
  - LEFT    : turn the head to the left  -> one LEFT burst  (gyroscope)      [movement]
  - RIGHT   : turn the head to the right -> one RIGHT burst (gyroscope)      [movement]
  - STOP    : anything else.
The driver keeps the eyes closed and a teammate calls out what to do.

Setup (once per person / headset):
  1. python alpha/record.py          eyes open/closed calibration -> alpha_calibration.json
  2. python head/record.py           head-turn calibration        -> head_calibration.json

Usage:
  python starter_car.py                              real car + headset
====================================================================
"""

import argparse
import threading

import numpy as np

from bci_car import runner
from bci_car.alpha import AlphaDetector, load_alpha_calibration
from bci_car.head import HEAD_WINDOW_S, RETURN_BLOCK_S, detect_head_turn, setup_head_control

# ====================================================================
# [Student Algorithm Zone]
# ====================================================================

# Channels read from the stream
# Receiver channel layout (indices into the Cygnus stream:
# 0=Fp1, 1=Fp2, 2=T7, 3=T8, 4=O1, 5=O2, 6=Fz, 7=Pz,
# 8=Gyro-x, 9=Gyro-y, 10=Gyro-z, 11=Acc-x, 12=Acc-y, 13=Acc-z)
EEG_NAMES = ("Fp1", "Fp2", "O1", "O2", "Pz")
EEG_INDICES = (0, 1, 4, 5, 7)
GYRO_INDICES = (8, 9, 10)
CHANNEL_INDICES = EEG_INDICES + GYRO_INDICES
N_EEG = len(EEG_INDICES)                              # buffer rows 0..N_EEG-1 are EEG
GYRO_ROWS = slice(N_EEG, N_EEG + len(GYRO_INDICES))   # the next 3 rows are the gyroscope

# --- Tunable parameters ---
# How long the car turns per head turn. Left and right differ because the car has no angle
# feedback and its motors are not identical: tune each separately.
TURN_LEFT_S = 0.8 / 4
TURN_RIGHT_S = 0.8 / 4
TURN_COOLDOWN_S = 1.0        # After a turn, ignore head movement this long (the head coming back)
ALPHA_FREEZE_S = 0.5         # After a turn burst, ignore alpha this long (movement pollutes O1/O2)
FORWARD_S = 0.5              # How long the car drives forward per eye closure
# Eyes closed for ON_HOLD_S (bci_car/alpha.py, 0.8 s) -> ONE forward burst of FORWARD_S.
# Keeping the eyes closed does not drive further: open them and close them again for the next one.

# Controller state kept between loop ticks (current burst, cooldown, blocked direction)
_state = {"action": "0", "action_until": float("-inf"), "turn_until": float("-inf"),
          "cooldown_until": float("-inf"), "was_closed": False,
          "block_dir": None, "block_until": float("-inf"), "beep_pending": False}
OPPOSITE = {'3': '4', '4': '3'}


def beep():
    """Short beep in the background (winsound.Beep blocks, which would stall the control loop)."""
    def play():
        try:
            import winsound  # Windows: a real tone, easy to hear in a noisy room
            winsound.Beep(1000, 150)
        except ImportError:
            print("\a", end="", flush=True)
    threading.Thread(target=play, daemon=True).start()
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
    # 1. Head turn -> LEFT/RIGHT burst. The head coming back to the middle must not trigger
    #    the opposite turn:
    #    - after a turn, no new turn for TURN_COOLDOWN_S (gyro data from then is ignored);
    #    - after a turn, or a movement too slow to trigger, the opposite direction is blocked
    #      until the head has come back (or RETURN_BLOCK_S after the cooldown has passed),
    #      so holding the head turned longer than the cooldown does not trigger on the way back.
    fresh_s = now - _state["cooldown_until"]   # time since the cooldown ended (< 0 = still cooling down)
    _, yaw, moved_any = detect_head_turn(gyro_data, sample_rate, float("inf"), _head_calibration)
    blocked = now < _state["block_until"]
    returning = False
    if fresh_s < 0:
        # Cooldown: no turns, but watch for the head coming back so the block can be lifted.
        if blocked and moved_any is not None and moved_any == _state["block_dir"]:
            returning = True
            _state["block_until"] = now + HEAD_WINDOW_S
    else:
        # After the cooldown: only gyro data newer than the cooldown can start a turn
        turn, _, moved = detect_head_turn(gyro_data, sample_rate, fresh_s, _head_calibration)
        if blocked and moved is not None and moved == _state["block_dir"]:
            # The head coming back: ignore it, and lift the block once it has left the window.
            returning = True
            _state["block_until"] = now + HEAD_WINDOW_S
        elif turn:  # a turn also cuts a forward burst short
            _state["action"] = turn
            turn_s = TURN_LEFT_S if turn == '3' else TURN_RIGHT_S
            _state["action_until"] = _state["turn_until"] = now + turn_s
            _state["cooldown_until"] = now + turn_s + TURN_COOLDOWN_S
            _state["block_dir"] = OPPOSITE[turn]
            _state["block_until"] = _state["cooldown_until"] + RETURN_BLOCK_S
            _state["beep_pending"] = True
        elif moved is not None:  # moved, but too slowly to count as a turn
            _state["block_dir"] = OPPOSITE[moved]
            _state["block_until"] = now + RETURN_BLOCK_S
    turning = now < _state["turn_until"]
    # Beep once when the cooldown ends: the driver can turn the head again
    if _state["beep_pending"] and now >= _state["cooldown_until"]:
        _state["beep_pending"] = False
        beep()

    # 2. Alpha -> ONE forward burst each time the eyes switch from open to closed
    #    (alpha is not updated during / right after a turn).
    eyes_closed = False
    if _alpha is not None:
        if now >= _state["turn_until"] + ALPHA_FREEZE_S:
            _alpha.update(eeg_data, sample_rate, now)
        eyes_closed = _alpha.closed
    if eyes_closed and not _state["was_closed"] and not turning:
        _state["action"] = '1'
        _state["action_until"] = now + FORWARD_S
    _state["was_closed"] = eyes_closed

    # 3. Command: keep sending the burst until it ends, then STOP
    if now < _state["action_until"]:
        command = _state["action"]
        phase = "GO  " if command == '1' else "TURN"
    else:
        command = '0'
        phase = "WAIT" if eyes_closed else "IDLE"  # WAIT = burst done, open the eyes to re-arm

    # 4. Status text for the console
    if _alpha is not None:
        alpha_txt = (f"Alpha {_alpha.value:+.2f}/{_alpha.on:+.2f}"
                     f"{' CLOSED' if eyes_closed else ' open  '}{' ART' if _alpha.artifact else '    '}")
    else:
        alpha_txt = "Alpha OFF"
    head_txt = f"Head {yaw * 100:+5.0f}%{' RET' if returning else '    '}"  # RET = head coming back, ignored
    return command, f"{alpha_txt} | {head_txt} | {phase}"


# ====================================================================
# Main
# ====================================================================

def main():
    global _alpha, _head_calibration

    # Command-line arguments
    parser = argparse.ArgumentParser(description="BCI car - hybrid version (alpha + head turns)")
    runner.add_common_args(parser)
    parser.add_argument("--no-alpha", action="store_true", help="Turn alpha (forward) control off")
    args = parser.parse_args()

    print("=" * 68)
    print(">> BCI Car - HYBRID: eyes closed (alpha) = forward, head turn = left/right")
    print("=" * 68)

    # Connect the car and the EEG stream (stop if our headset is not found)
    car = runner.open_car(args)
    receiver = runner.open_receiver(args, CHANNEL_INDICES, buffer_s=2.0)
    if receiver is None:
        car.stop()
        car.close()
        return

    # Load the alpha calibration and build the eyes-closed detector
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

    # Load the head-turn calibration
    _head_calibration = setup_head_control(receiver, GYRO_INDICES, GYRO_ROWS)

    # Split the buffer into EEG / gyro rows for the controller
    def step(buffer, fs, now):
        return custom_bci_controller(buffer[:N_EEG], fs, buffer[GYRO_ROWS], now)

    # Wake up exactly when a burst ends so short bursts are not stretched to the 0.2 s loop tick.
    runner.run(car, receiver, step, wake_at=lambda: _state["action_until"])


if __name__ == "__main__":
    main()
