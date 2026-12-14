"""
SSVEP driving: three flickering boxes (forward / left / right), shared by the calibration
(ssvep/calibrate_drive.py) and the controller (starter_car_eeg.py), so the features and
decision rule offline are exactly the ones used while driving.

Per update (every 0.2 s), on the latest window of O1/O2/Pz:
  1. 3-45 Hz band-pass; windows with a swing > MAX_P2P_UV are movement noise -> no decision.
  2. CCA correlation with sine/cosine references at each box frequency (+ 2nd harmonic).
  3. z = (corr - rest mean) / rest std, using statistics from looking at the centre (rest).
     This stops a frequency that is always a bit strong in this person from winning.
  4. The best box is the candidate if its z >= z_threshold and it beats the second by
     >= margin.

DriveStateMachine turns candidates into commands:
  - a candidate must repeat CONFIRM_N times in a row (0.6 s) to count;
  - FORWARD latches: the car keeps going after the eyes leave the box (less tiring);
  - LEFT/RIGHT last while the box is looked at, ending RELEASE_S after the gaze leaves,
    then the car returns to FORWARD if latched, else STOP;
  - closing the eyes (alpha) = STOP and clears the latch.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt

from ssvep.scoring import cca_corr

ROOT = Path(__file__).resolve().parent.parent
SSVEP_CALIBRATION_FILE = ROOT / "ssvep_drive_calibration.json"
DISPLAY_SCRIPT = ROOT / "ssvep" / "drive_display.py"
TARGETS = ("forward", "left", "right")
COMMAND_OF = {"forward": "1", "left": "3", "right": "4"}
BAND_HZ = (3.0, 45.0)
MAX_P2P_UV = 200.0
CONFIRM_N = 3       # same candidate this many updates in a row -> confirmed
RELEASE_S = 0.4     # a turn ends this long after its box stops being detected

_sos_cache: dict = {}


def _sos(fs: float):
    key = round(fs)
    if key not in _sos_cache:
        _sos_cache[key] = butter(4, BAND_HZ, btype="band", fs=fs, output="sos")
    return _sos_cache[key]


def ssvep_corrs(window: np.ndarray, fs: float, freqs) -> np.ndarray | None:
    """CCA correlation per frequency for one raw window (channels, samples); None = too noisy."""
    y = sosfiltfilt(_sos(fs), detrend(np.asarray(window, dtype=np.float64), axis=1), axis=1)
    if np.ptp(y, axis=1).max() > MAX_P2P_UV:
        return None
    return np.array([cca_corr(y, f, fs) for f in freqs])


def decide(z: np.ndarray, z_threshold: float, margin: float) -> int | None:
    """Index of the accepted box, or None."""
    order = np.argsort(z)[::-1]
    best, second = order[0], order[1]
    if z[best] >= z_threshold and z[best] - z[second] >= margin:
        return int(best)
    return None


class SsvepDetector:
    def __init__(self, calibration: dict, channel_rows: list[int]):
        self.freqs = calibration["freqs"]
        self.window_s = calibration["window_s"]
        self.rest_mean = np.array(calibration["rest_mean"])
        self.rest_std = np.array(calibration["rest_std"])
        self.z_threshold = calibration["z_threshold"]
        self.margin = calibration["margin"]
        self.rows = channel_rows
        self.z = np.zeros(len(self.freqs))
        self.artifact = False

    def update(self, eeg: np.ndarray, fs: float) -> str | None:
        window = eeg[self.rows, -int(self.window_s * fs):]
        corrs = ssvep_corrs(window, fs, self.freqs)
        self.artifact = corrs is None
        if corrs is None:
            return None
        self.z = (corrs - self.rest_mean) / self.rest_std
        k = decide(self.z, self.z_threshold, self.margin)
        return None if k is None else TARGETS[k]


class DriveStateMachine:
    def __init__(self, confirm_n: int = CONFIRM_N, release_s: float = RELEASE_S):
        self.confirm_n = confirm_n
        self.release_s = release_s
        self.latched = False
        self.turning = None
        self._turn_seen = float("-inf")
        self._streak_label = None
        self._streak = 0

    def update(self, candidate: str | None, eyes_closed: bool, now: float) -> tuple[str, str]:
        """Returns (command, phase text)."""
        if eyes_closed:
            self.latched, self.turning = False, None
            self._streak_label, self._streak = None, 0
            return "0", "EYES CLOSED -> STOP"

        if candidate is not None and candidate == self._streak_label:
            self._streak += 1
        else:
            self._streak_label, self._streak = candidate, int(candidate is not None)
        confirmed = self._streak_label if self._streak >= self.confirm_n else None

        if self.turning is not None:
            if candidate == self.turning:
                self._turn_seen = now
            elif now - self._turn_seen >= self.release_s:
                self.turning = None
        if confirmed in ("left", "right"):
            if self.turning != confirmed:
                self.turning = confirmed
            self._turn_seen = now
        elif confirmed == "forward":
            self.latched, self.turning = True, None

        if self.turning is not None:
            return COMMAND_OF[self.turning], f"TURN {self.turning.upper()}"
        if self.latched:
            return "1", "FORWARD (latched)"
        return "0", "STOP"


def load_ssvep_calibration(stream_name: str | None, path: Path = SSVEP_CALIBRATION_FILE) -> dict | None:
    if not path.exists():
        print(f"[FAIL] No SSVEP calibration ({path.name}). Run:  python ssvep/calibrate_drive.py")
        return None
    try:
        cal = json.loads(path.read_text(encoding="utf-8"))
        for key in ("freqs", "channels", "window_s", "rest_mean", "rest_std", "z_threshold",
                    "margin", "verdict"):
            cal[key]
    except (ValueError, KeyError, TypeError) as e:
        print(f"[FAIL] {path.name} is unreadable ({e}). Run:  python ssvep/calibrate_drive.py")
        return None
    if stream_name is not None and cal.get("stream") and cal["stream"] != stream_name:
        print(f"[FAIL] {path.name} was made with '{cal['stream']}', not '{stream_name}'. "
              "Recalibrate with:  python ssvep/calibrate_drive.py")
        return None
    if cal["verdict"] == "unsuitable" and not cal.get("forced"):
        print(f"[FAIL] {path.name} says SSVEP control is unsuitable for this user "
              "(use the hybrid version, or recalibrate).")
        return None
    return cal


class StimulusProcess:
    """The flicker window, run as its own process so the main loop can never make it stutter."""

    def __init__(self, freqs, contrast: float, fullscreen: bool):
        cmd = [sys.executable, str(DISPLAY_SCRIPT), "--freqs", *[f"{f:g}" for f in freqs],
               "--contrast", f"{contrast:g}"]
        if fullscreen:
            cmd.append("--fullscreen")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, text=True)
        self.last = None

    def show_command(self, command: str):
        if command == self.last or self.proc.poll() is not None:
            return
        self.last = command
        try:
            self.proc.stdin.write(command + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass

    def close(self):
        try:
            self.proc.stdin.write("quit\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()
