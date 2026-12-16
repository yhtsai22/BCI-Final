"""
Alpha rhythm (eyes closed) detection, shared by the calibration (alpha/analyze.py) and the
car controllers, so the feature computed offline is exactly the one used while driving.

Closing the eyes makes the 8-13 Hz alpha rhythm over the visual cortex (O1, O2, Pz) grow
several times stronger. The feature is the RELATIVE alpha power:

    log10( power in the alpha band / power in 4-30 Hz )

averaged over the chosen channels. Being a ratio, it does not care much about the overall
signal size, which changes a lot with dry-electrode contact.
"""

import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt

ALPHA_CALIBRATION_FILE = Path(__file__).resolve().parent.parent / "alpha_calibration.json"
TOTAL_BAND_HZ = (4.0, 30.0)     # denominator band of the feature
ARTIFACT_BAND_HZ = (3.0, 45.0)  # band used to judge movement noise
MAX_P2P_UV = 200.0              # larger swing in a window = movement noise, ignore that window
ON_HOLD_S = 0.8                 # feature must stay above "on" this long to count as eyes closed
OFF_HOLD_S = 0.4                # ... and below "off" this long to count as eyes open again

_sos_cache: dict = {}           # band-pass filter coefficients, one per sample rate


# 3-45 Hz 4th-order Butterworth band-pass, built once per sample rate
def _band_sos(fs: float):
    key = round(fs)
    if key not in _sos_cache:
        _sos_cache[key] = butter(4, ARTIFACT_BAND_HZ, btype="band", fs=fs, output="sos")
    return _sos_cache[key]


def peak_to_peak(window: np.ndarray, fs: float) -> float:
    """Largest peak-to-peak swing over channels after a 3-45 Hz band-pass (uV)."""
    y = sosfiltfilt(_band_sos(fs), detrend(window, axis=-1), axis=-1)
    return float(np.ptp(y, axis=-1).max())


def spectrum(window: np.ndarray, fs: float):
    """Hann-windowed power spectrum per channel: freqs (f,), power (channels, f)."""
    x = detrend(np.atleast_2d(window).astype(np.float64), axis=-1)
    n = x.shape[-1]
    n_fft = max(n, int(4 * fs))  # zero-pad to 0.25 Hz bins so narrow bands are smooth
    power = np.abs(np.fft.rfft(x * np.hanning(n), n_fft, axis=-1)) ** 2
    return np.fft.rfftfreq(n_fft, 1 / fs), power


def alpha_feature(window: np.ndarray, fs: float, band) -> float:
    """log10(alpha band power / 4-30 Hz power), averaged over channels."""
    freqs, power = spectrum(window, fs)
    in_band = (freqs >= band[0]) & (freqs <= band[1])
    in_total = (freqs >= TOTAL_BAND_HZ[0]) & (freqs <= TOTAL_BAND_HZ[1])
    ratio = power[:, in_band].sum(axis=1) / np.maximum(power[:, in_total].sum(axis=1), 1e-12)
    return float(np.mean(np.log10(np.maximum(ratio, 1e-12))))


class AlphaDetector:
    """
    Eyes-closed detector with hysteresis: the feature has to stay above `on` for ON_HOLD_S
    to switch to "closed", and below `off` for OFF_HOLD_S to switch back to "open".
    Windows with movement noise leave the state unchanged.
    """

    def __init__(self, calibration: dict, channel_rows: list[int]):
        # Settings from the calibration file
        self.band = calibration["band"]
        self.window_s = calibration["window_s"]
        self.on = calibration["threshold_on"]
        self.off = calibration["threshold_off"]
        self.rows = channel_rows
        # Current state
        self.closed = False
        self.value = float("nan")
        self.artifact = False
        self._since = None  # when the feature first crossed towards the other state

    def update(self, eeg: np.ndarray, fs: float, now: float) -> bool:
        """eeg: (channels, samples) of the whole EEG buffer; uses the latest window_s seconds."""
        window = eeg[self.rows, -int(self.window_s * fs):]
        # Noisy window: keep the current state
        self.artifact = peak_to_peak(window, fs) > MAX_P2P_UV
        if self.artifact:
            self._since = None
            return self.closed
        # Is the feature past the threshold towards the other state?
        self.value = alpha_feature(window, fs, self.band)
        crossing = self.value < self.off if self.closed else self.value > self.on
        # Switch only after it has stayed past the threshold long enough
        if not crossing:
            self._since = None
        elif self._since is None:
            self._since = now
        elif now - self._since >= (OFF_HOLD_S if self.closed else ON_HOLD_S):
            self.closed = not self.closed
            self._since = None
        return self.closed


def load_alpha_calibration(stream_name: str | None, path: Path = ALPHA_CALIBRATION_FILE) -> dict | None:
    """
    The saved alpha calibration, or None (with a printed reason).
    stream_name None = do not check which headset it was made with.
    """
    # Missing file
    if not path.exists():
        print(f"[WARN] No alpha calibration ({path.name}). Run:  python alpha/record.py")
        return None
    # Unreadable file or missing keys
    try:
        cal = json.loads(path.read_text(encoding="utf-8"))
        for key in ("channels", "band", "window_s", "threshold_on", "threshold_off", "verdict"):
            cal[key]
    except (ValueError, KeyError, TypeError) as e:
        print(f"[WARN] {path.name} is unreadable ({e}). Run:  python alpha/record.py")
        return None
    # Made with another headset
    if stream_name is not None and cal.get("stream") and cal["stream"] != stream_name:
        print(f"[WARN] {path.name} was made with '{cal['stream']}', not '{stream_name}'. "
              "Recalibrate with:  python alpha/record.py")
        return None
    # Judged unsuitable (and not saved with --force)
    if cal["verdict"] == "unsuitable" and not cal.get("forced"):
        print(f"[WARN] {path.name} says alpha control is unsuitable for this user.")
        return None
    return cal
