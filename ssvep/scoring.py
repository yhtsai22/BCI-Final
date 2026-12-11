"""
SSVEP scoring, shared by the live recorder (record.py) and offline analysis (analyze.py).

Each trial is a rest period followed by a flicker period. Two things are measured:

  gain      How much the flicker frequency rises above its neighbouring frequencies
            (SNR in dB) during flicker, minus the same SNR during rest. Subtracting
            rest matters: the brain's natural ~10 Hz alpha rhythm would otherwise make
            10 Hz look like a great choice even with no response to the flicker.
  accuracy  How often a classifier (CCA), choosing among all tested frequencies, picks
            the right one from a single window. This is what controlling a car needs.

Frequencies are ranked by gain.
"""

import csv

import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt
from scipy.stats import ttest_1samp, ttest_ind

BAND_HZ = (3.0, 45.0)     # band-pass: removes drift, slow blinks and 60 Hz mains noise
ONSET_SKIP_S = 0.5        # the brain response needs a moment to build up
REST_SKIP_S = 1.0         # let the previous flicker response fade
STEP_S = 0.5              # hop between consecutive analysis windows
PAD_S = 1.0               # extra data before a period, to absorb filter edge effects
NOISE_OFFSETS_HZ = (-2.5, -2.0, -1.5, 1.5, 2.0, 2.5)  # neighbours used as noise level
MIN_TRIALS = 3            # fewer trials per frequency than this: no conclusion

DEFAULT_CHANNELS = "O1,O2"  # visual cortex
DEFAULT_WINDOW_S = 2.0
DEFAULT_MAX_UV = 200.0      # windows with a larger swing than this are movement noise


def cut_windows(t, x, start, stop, fs, window_s):
    """
    Band-pass filter and cut [start, stop] into overlapping windows.

    :param t: timestamps, shape (n,)
    :param x: signal, shape (channels, n)
    :return: list of arrays (channels, window); empty if data is missing
    """
    if np.count_nonzero((t >= start) & (t < stop)) < 0.9 * (stop - start) * fs:
        return []
    keep = (t >= start - PAD_S) & (t < stop)
    sos = butter(4, BAND_HZ, btype="band", fs=fs, output="sos")
    y = sosfiltfilt(sos, detrend(x[:, keep], axis=1), axis=1)
    first = int(np.searchsorted(t[keep], start))
    size, step = int(window_s * fs), int(STEP_S * fs)
    return [y[:, i:i + size] for i in range(first, y.shape[1] - size + 1, step)]


def _harmonics(freq):
    return [h for h in (freq, 2 * freq) if h + max(NOISE_OFFSETS_HZ) < BAND_HZ[1]] or [freq]


def _power(window, freqs, fs):
    """Power at exactly the given frequencies, averaged over channels."""
    n = window.shape[1]
    wave = np.exp(-2j * np.pi * np.outer(np.arange(n) / fs, freqs))
    return (np.abs((window * np.hanning(n)) @ wave) ** 2).mean(axis=0)


def snr_db(window, freq, fs):
    """How far `freq` and its 2nd harmonic stand out from neighbouring frequencies."""
    ratios = [
        _power(window, [h], fs)[0] / _power(window, h + np.array(NOISE_OFFSETS_HZ), fs).mean()
        for h in _harmonics(freq)
    ]
    return 10 * np.log10(np.mean(ratios))


def cca_corr(window, freq, fs):
    """Canonical correlation between the EEG and sine/cosine waves at `freq`."""
    time = np.arange(window.shape[1]) / fs
    ref = np.column_stack([
        f(2 * np.pi * h * time) for h in _harmonics(freq) for f in (np.sin, np.cos)])
    q_eeg, _ = np.linalg.qr((window - window.mean(axis=1, keepdims=True)).T)
    q_ref, _ = np.linalg.qr(ref - ref.mean(axis=0))
    return np.linalg.svd(q_eeg.T @ q_ref, compute_uv=False)[0]


class Scorer:
    """Collects rest and flicker windows, and ranks the frequencies at any point."""

    def __init__(self, freqs, fs, max_uv=DEFAULT_MAX_UV):
        self.freqs = list(freqs)
        self.fs = fs
        self.max_uv = max_uv
        self.rejected = 0     # windows dropped as movement noise
        self._rest_snr = []   # one row per rest window, one column per frequency
        self._rest_corr = []
        self._trials = []     # (frequency, mean SNR, CCA correlations per window)

    def _clean(self, windows):
        good = [w for w in windows if np.ptp(w, axis=1).max() <= self.max_uv]
        self.rejected += len(windows) - len(good)
        return good

    def _corrs(self, window):
        return [cca_corr(window, f, self.fs) for f in self.freqs]

    def add_rest(self, windows):
        for w in self._clean(windows):
            self._rest_snr.append([snr_db(w, f, self.fs) for f in self.freqs])
            self._rest_corr.append(self._corrs(w))

    def add_flicker(self, freq, windows) -> bool:
        """Add one trial. Returns False if it had no usable data."""
        good = self._clean(windows)
        if good:
            self._trials.append((
                freq,
                np.mean([snr_db(w, freq, self.fs) for w in good]),
                np.array([self._corrs(w) for w in good]),
            ))
        return bool(good)

    def _guess(self, corrs):
        """Index of the best-matching frequency, judged relative to rest."""
        corrs = np.asarray(corrs)
        if len(self._rest_corr) >= 2:
            rest = np.array(self._rest_corr)
            corrs = (corrs - rest.mean(axis=0)) / np.maximum(rest.std(axis=0), 1e-3)
        return corrs.argmax(axis=-1)

    def classify(self, window):
        """Which frequency does this window look like?"""
        return self.freqs[int(self._guess(self._corrs(window)))]

    def ranking(self):
        """One dict per frequency, best first. Frequencies without data come last."""
        rows = []
        for i, freq in enumerate(self.freqs):
            trials = [tr for tr in self._trials if tr[0] == freq]
            gains = np.array([])
            accuracy = float("nan")
            if trials and self._rest_snr:
                gains = np.array([snr for _, snr, _ in trials]) - np.mean(self._rest_snr, axis=0)[i]
                accuracy = float(np.mean(np.concatenate(
                    [self._guess(corrs) == i for _, _, corrs in trials])))
            n = len(gains)
            rows.append({
                "freq": freq,
                "trials": n,
                "gain_db": float(gains.mean()) if n else float("nan"),
                "gain_sd": float(gains.std(ddof=1)) if n > 1 else float("nan"),
                "accuracy": accuracy,
                "p": float(ttest_1samp(gains, 0, alternative="greater").pvalue) if n > 1 else float("nan"),
                "gains": gains,
            })
        return sorted(rows, key=lambda r: (r["trials"] == 0, -r["gain_db"] if r["trials"] else 0))


def verdict(rows) -> str:
    """Plain-language conclusion for a ranking, without overclaiming."""
    if any(r["trials"] < MIN_TRIALS for r in rows):
        return f"資料還不夠：每個頻率至少要 {MIN_TRIALS} 次有效資料才能下結論。"
    best = rows[0]
    if not best["p"] < 0.05 / len(rows):  # stricter because several frequencies are tested
        return "沒有任何頻率出現明確的 SSVEP 反應，排名不可靠。請檢查 O1/O2 電極，或增加次數再錄。"
    text = f"最佳頻率：{best['freq']:g} Hz（增強 {best['gain_db']:.1f} dB，辨識率 {best['accuracy']:.0%}）"
    ties = [r for r in rows[1:] if not ttest_ind(best["gains"], r["gains"], equal_var=False).pvalue < 0.05]
    if ties:
        text += "\n差距不明顯、也可以考慮：" + "、".join(f"{r['freq']:g} Hz" for r in ties)
    return text


def write_results(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # BOM so Excel reads it
        out = csv.writer(f)
        out.writerow(["rank", "freq_hz", "trials", "gain_db", "gain_sd", "accuracy", "p_value"])
        for rank, r in enumerate(rows, 1):
            out.writerow([rank, f"{r['freq']:g}", r["trials"], f"{r['gain_db']:.3f}",
                          f"{r['gain_sd']:.3f}", f"{r['accuracy']:.3f}", f"{r['p']:.5f}"])
