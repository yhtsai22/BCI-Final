"""
Analyze an alpha calibration recording (alpha/record.py) and decide whether eyes-closed
alpha is reliable enough to drive the car.

Usage:
    python alpha/analyze.py                                 # latest recording
    python alpha/analyze.py alpha/recordings/20261215_140000
    python alpha/analyze.py --channels O1,O2                # force a channel set
    python alpha/analyze.py --force                         # save even if "unsuitable"

What it does:
  1. Cuts every eyes-open / eyes-closed period into 1 s windows (0.2 s apart), skipping the
     first 1.5 s of each period (reaction time + eyelid artifact). Same windows as online.
  2. Finds the personal alpha frequency (largest closed-minus-open difference in 7-13 Hz)
     and uses that +-2 Hz as the band.
  3. For each channel set, measures how well the feature separates open from closed:
       AUC         1.0 = perfect, 0.5 = chance
       detection   share of closed windows above the threshold   (cross-validated)
       false       share of open windows above the threshold     (cross-validated)
       latency     how long after closing the eyes the car would start (with the ON_HOLD_S hold)
     Cross-validation leaves one open+closed round out at a time, so the numbers predict
     how it works on new data, not how well it fits this recording.
  4. Verdict:
       suitable    AUC >= 0.90, detection >= 80 %, false <= 5 %
       marginal    AUC >= 0.75, detection >= 50 %, false <= 10 %  (record again if possible)
       unsuitable  otherwise    (calibration file is NOT written unless --force)

Writes report.png into the recording folder and alpha_calibration.json into the project root.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scipy.signal import butter, detrend, sosfiltfilt

from bci_car.alpha import (ALPHA_CALIBRATION_FILE, ARTIFACT_BAND_HZ, MAX_P2P_UV, ON_HOLD_S,
                           TOTAL_BAND_HZ, spectrum)
from bci_car.recording import latest_recording, load_eeg, load_segments, load_session

RECORDINGS_DIR = Path(__file__).resolve().parent / "recordings"
WINDOW_S = 1.0           # window length (same as online)
STEP_S = 0.2             # window step (same as the online loop)
SKIP_S = 1.5             # skip the start of each period (reaction time + eyelid artifact)
IAF_RANGE_HZ = (7.0, 13.0)   # search range for the personal alpha frequency
BAND_HALF_WIDTH_HZ = 2.0     # alpha band = IAF +- this
FALSE_TARGET = 0.03      # threshold = this upper quantile of eyes-open values
CANDIDATES = [("O1", "O2"), ("O1", "O2", "Pz"), ("O1",), ("O2",)]
VERDICT_TEXT = {"suitable": "適合", "marginal": "勉強可用", "unsuitable": "不適合"}

# Chart colors
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"


def window_grid(t, x, fs, window_s, segments):
    """Window end times every STEP_S during the recorded periods, plus the windows' spectra."""
    # Window end times inside the recorded periods
    n = int(window_s * fs)
    ends = np.concatenate([np.arange(s["start"] + STEP_S, s["end"] + 1e-9, STEP_S) for s in segments])
    idx = np.searchsorted(t, ends)
    keep = (idx >= n) & (idx <= len(t))
    ends, idx = ends[keep], idx[keep]
    # Spectrum and peak-to-peak (for noise rejection) of every window
    sos = butter(4, ARTIFACT_BAND_HZ, btype="band", fs=fs, output="sos")
    spectra, p2p = [], []
    for i in idx:
        w = x[:, i - n:i]
        freqs, power = spectrum(w, fs)
        spectra.append(power)
        p2p.append(np.ptp(sosfiltfilt(sos, detrend(w, axis=1), axis=1), axis=1))
    return ends, freqs, np.array(spectra), np.array(p2p)


def label_windows(ends, segments, window_s):
    """For each window end: (label, trial, clean) where clean = fully inside a period after SKIP_S."""
    labels = np.full(len(ends), "", dtype=object)
    trials = np.full(len(ends), -1)
    inside = np.zeros(len(ends), dtype=bool)
    for seg in segments:
        sel = (ends > seg["start"]) & (ends <= seg["end"])
        labels[sel], trials[sel] = seg["label"], seg["trial"]
        inside |= sel & (ends - window_s >= seg["start"] + SKIP_S)
    return labels, trials, inside


def find_iaf(freqs, spectra, labels, inside, rows):
    """Personal alpha frequency: the biggest closed-vs-open rise (dB) in 7-13 Hz."""
    closed = spectra[inside & (labels == "closed")][:, rows].mean(axis=(0, 1))
    opened = spectra[inside & (labels == "open")][:, rows].mean(axis=(0, 1))
    diff = 10 * np.log10(np.maximum(closed, 1e-12) / np.maximum(opened, 1e-12))
    sel = (freqs >= IAF_RANGE_HZ[0]) & (freqs <= IAF_RANGE_HZ[1])
    return float(freqs[sel][np.argmax(diff[sel])]), freqs, opened, closed


def features(freqs, spectra, band):
    """Per window and channel: log10(band power / 4-30 Hz power). Shape (windows, channels)."""
    in_band = (freqs >= band[0]) & (freqs <= band[1])
    in_total = (freqs >= TOTAL_BAND_HZ[0]) & (freqs <= TOTAL_BAND_HZ[1])
    ratio = spectra[:, :, in_band].sum(axis=2) / np.maximum(spectra[:, :, in_total].sum(axis=2), 1e-12)
    return np.log10(np.maximum(ratio, 1e-12))


def auc(neg, pos):
    """P(pos > neg) (Mann-Whitney), ties count half."""
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def detection_latency(ends, values, clean, seg, thr):
    """Seconds after the eyes closed until the detector (with ON_HOLD_S) switches on; None = never."""
    sel = np.flatnonzero((ends > seg["start"]) & (ends <= seg["end"]))
    since = None
    for i in sel:
        if not clean[i] or values[i] <= thr:
            since = None
            continue
        if since is None:
            since = ends[i]
        elif ends[i] - since >= ON_HOLD_S:
            return float(ends[i] - seg["start"])
    return None


# Score one channel set: AUC, cross-validated detection / false rate, latency, thresholds
def evaluate(set_names, labels_all, F, p2p, labels, trials, inside, ends, segments):
    # Feature per window (mean over the set), keep clean windows inside the periods
    rows = [labels_all.index(c) for c in set_names]
    values = F[:, rows].mean(axis=1)
    clean = p2p[:, rows].max(axis=1) <= MAX_P2P_UV
    use = inside & clean
    is_open, is_closed = use & (labels == "open"), use & (labels == "closed")
    a = auc(values[is_open], values[is_closed])

    # Leave-one-round-out: threshold from the other rounds' eyes-open windows, test on this round
    rounds = sorted(set(trials[is_open]) & set(trials[is_closed]))
    hits = total_c = false = total_o = 0
    latencies, detected = [], 0
    closed_segs = [s for s in segments if s["label"] == "closed"]
    for k in rounds:
        train = is_open & (trials != k) if len(rounds) > 1 else is_open
        thr = np.quantile(values[train], 1 - FALSE_TARGET)
        test_c, test_o = is_closed & (trials == k), is_open & (trials == k)
        hits += int(np.sum(values[test_c] > thr))
        total_c += int(np.sum(test_c))
        false += int(np.sum(values[test_o] > thr))
        total_o += int(np.sum(test_o))
        for seg in (s for s in closed_segs if s["trial"] == k):
            lat = detection_latency(ends, values, clean, seg, thr)
            if lat is not None:
                detected += 1
                latencies.append(lat)

    # Final thresholds from all rounds: on = upper quantile of eyes open, off = halfway to the open median
    on = float(np.quantile(values[is_open], 1 - FALSE_TARGET)) if is_open.any() else float("nan")
    med_open = float(np.median(values[is_open])) if is_open.any() else float("nan")
    med_closed = float(np.median(values[is_closed])) if is_closed.any() else float("nan")
    return {
        "channels": list(set_names),
        "auc": a,
        "detection": hits / total_c if total_c else float("nan"),
        "false": false / total_o if total_o else float("nan"),
        "gain_db": 10 * (med_closed - med_open),
        "median_latency_s": float(np.median(latencies)) if latencies else float("nan"),
        "detected_periods": f"{detected}/{len([s for s in closed_segs if s['trial'] in rounds])}",
        "rejected_windows": int(np.sum(inside & ~clean)),
        "threshold_on": on,
        "threshold_off": med_open + 0.5 * (on - med_open),
        "median_open": med_open,
        "median_closed": med_closed,
        "values": values,
        "clean": clean,
        "is_open": is_open,
        "is_closed": is_closed,
    }


# suitable / marginal / unsuitable from the cross-validated scores
def verdict_of(m) -> str:
    if m["auc"] >= 0.90 and m["detection"] >= 0.80 and m["false"] <= 0.05:
        return "suitable"
    if m["auc"] >= 0.75 and m["detection"] >= 0.50 and m["false"] <= 0.10:
        return "marginal"
    return "unsuitable"


# report.png: spectrum, feature over time, feature histogram
def plot(path, best, ends, segments, freqs, opened, closed, band, t0):
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "Heiti TC",
                                       "Noto Sans CJK TC", "DejaVu Sans"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), gridspec_kw={"height_ratios": [1, 1.2, 1]})
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.8)

    # Spectrum: eyes open vs closed
    ax = axes[0]
    sel = (freqs >= 2) & (freqs <= 35)
    ax.plot(freqs[sel], 10 * np.log10(opened[sel]), color=BLUE, label="睜眼 open")
    ax.plot(freqs[sel], 10 * np.log10(closed[sel]), color=ORANGE, label="閉眼 closed")
    ax.axvspan(*band, color=ORANGE, alpha=0.12, label=f"alpha band {band[0]:.1f}-{band[1]:.1f} Hz")
    ax.set_xlabel("Hz")
    ax.set_ylabel("power (dB)")
    ax.set_title(f"Spectrum ({'+'.join(best['channels'])})", loc="left", color=INK)
    ax.legend(frameon=False)

    # Feature over time with both thresholds
    ax = axes[1]
    for seg in segments:
        if seg["label"] == "closed":
            ax.axvspan(seg["start"] - t0, seg["end"] - t0, color=ORANGE, alpha=0.12)
    v = np.where(best["clean"], best["values"], np.nan)
    ax.plot(ends - t0, v, color=INK, linewidth=1)
    ax.axhline(best["threshold_on"], color=ORANGE, linestyle="--", label="threshold on")
    ax.axhline(best["threshold_off"], color=BLUE, linestyle=":", label="threshold off")
    ax.set_xlabel("time (s)   shaded = eyes closed")
    ax.set_ylabel("relative alpha (log10)")
    ax.set_title("Feature over time", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper right")

    # Histogram of the feature for both classes
    ax = axes[2]
    vo, vc = best["values"][best["is_open"]], best["values"][best["is_closed"]]
    bins = np.linspace(min(vo.min(), vc.min()), max(vo.max(), vc.max()), 40)
    ax.hist(vo, bins=bins, color=BLUE, alpha=0.6, label="睜眼 open")
    ax.hist(vc, bins=bins, color=ORANGE, alpha=0.6, label="閉眼 closed")
    ax.axvline(best["threshold_on"], color=INK, linestyle="--")
    ax.set_xlabel("relative alpha (log10)")
    ax.set_ylabel("windows")
    ax.set_title(f"AUC {best['auc']:.3f}", loc="left", color=INK)
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    # Command-line arguments
    parser = argparse.ArgumentParser(description="Analyze an alpha calibration recording")
    parser.add_argument("folder", nargs="?", help="Recording folder (default: latest)")
    parser.add_argument("--channels", help="Comma-separated channel set to use, e.g. O1,O2")
    parser.add_argument("--window", type=float, default=WINDOW_S, help="Window length in s (default: 1.0)")
    parser.add_argument("--force", action="store_true", help="Save the calibration even if unsuitable")
    parser.add_argument("--no-save", action="store_true", help="Only print the report")
    args = parser.parse_args(argv)

    # Load the recording
    folder = Path(args.folder) if args.folder else latest_recording(RECORDINGS_DIR)
    if folder is None or not (folder / "eeg.csv").exists():
        print("[FAIL] No recording found. Record one with:  python alpha/record.py")
        return None
    session = load_session(folder)
    labels_all, t, x = load_eeg(folder / "eeg.csv")
    segments = load_segments(folder / "events.csv")
    # A period that ran much longer than planned (computer paused, Ctrl+Z...) would
    # dominate the statistics: keep only its planned length.
    planned = {"open": session.get("open_s"), "closed": session.get("closed_s")}
    for seg in segments:
        limit = planned.get(seg["label"])
        if limit and seg["end"] - seg["start"] > limit + 1.0:
            print(f"[WARN] {seg['label']} period {seg['trial'] + 1} lasted "
                  f"{seg['end'] - seg['start']:.0f} s instead of {limit:g} s; using the first {limit:g} s.")
            seg["end"] = seg["start"] + limit
    fs = float(session.get("fs") or 1 / np.median(np.diff(t)))
    print(f"\n=== Alpha analysis: {folder.name}  ({len(segments)} periods, {fs:g} Hz) ===")

    # Channel sets to compare
    if args.channels:
        candidates = [tuple(c.strip() for c in args.channels.split(","))]
    else:
        candidates = [c for c in CANDIDATES if all(n in labels_all for n in c)]
    candidates = [c for c in candidates if all(n in labels_all for n in c)]
    if not candidates:
        print(f"[FAIL] None of the channel sets are in the recording ({labels_all}).")
        return None

    # Cut into windows and label them open / closed
    ends, freqs, spectra, p2p = window_grid(t, x, fs, args.window, segments)
    labels, trials, inside = label_windows(ends, segments, args.window)
    if not (inside & (labels == "closed")).any() or not (inside & (labels == "open")).any():
        print("[FAIL] Need at least one complete eyes-open and eyes-closed period.")
        return None

    # Personal alpha band and the feature of every window
    iaf_rows = [labels_all.index(c) for c in candidates[0]]
    iaf, f_axis, opened, closed = find_iaf(freqs, spectra, labels, inside, iaf_rows)
    band = (iaf - BAND_HALF_WIDTH_HZ, iaf + BAND_HALF_WIDTH_HZ)
    F = features(freqs, spectra, band)

    # Score every channel set and print the table
    results = [evaluate(c, labels_all, F, p2p, labels, trials, inside, ends, segments)
               for c in candidates]
    print(f"Personal alpha frequency: {iaf:.2f} Hz  -> band {band[0]:.1f}-{band[1]:.1f} Hz\n")
    print(f"  {'channels':<12}{'AUC':>7}{'detect':>9}{'false':>8}{'gain':>9}{'latency':>9}"
          f"{'periods':>9}{'noisy':>7}")
    for m in results:
        print(f"  {'+'.join(m['channels']):<12}{m['auc']:7.3f}{m['detection']:9.0%}{m['false']:8.0%}"
              f"{m['gain_db']:7.1f}dB{m['median_latency_s']:8.2f}s{m['detected_periods']:>9}"
              f"{m['rejected_windows']:7d}")

    # Pick the best set (highest AUC, prefer two channels on ties) and judge it
    best = max(results, key=lambda m: (round(m["auc"], 2), len(m["channels"]) == 2))
    verdict = verdict_of(best)
    print(f"\nBest: {'+'.join(best['channels'])}  ->  判定：{VERDICT_TEXT[verdict]} ({verdict})")
    if verdict == "suitable":
        print("  閉眼 alpha 很明顯，可以用來控制。")
    elif verdict == "marginal":
        print("  有反應但不夠穩：檢查 O1/O2 接觸、多錄幾輪，或比賽時多留反應時間。")
    else:
        print("  閉眼和睜眼分不太開：檢查 O1/O2 電極（頭髮撥開、確認阻抗），再錄一次；"
              "若仍不行，改用其他方式。")
    print(f"  門檻 on={best['threshold_on']:.3f}, off={best['threshold_off']:.3f} "
          f"(睜眼中位數 {best['median_open']:.3f}, 閉眼中位數 {best['median_closed']:.3f})")

    # Save the chart
    plot(folder / "report.png", best, ends, segments, f_axis, opened, closed, band, t[0])
    print(f"\n[OK] Chart: {folder / 'report.png'}")

    # Build and save alpha_calibration.json (not when unsuitable, unless --force)
    calibration = {
        "stream": session.get("stream", ""),
        "channels": best["channels"],
        "band": [round(band[0], 3), round(band[1], 3)],
        "iaf_hz": round(iaf, 3),
        "window_s": args.window,
        "threshold_on": round(best["threshold_on"], 5),
        "threshold_off": round(best["threshold_off"], 5),
        "verdict": verdict,
        "metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in best.items()
                    if k in ("auc", "detection", "false", "gain_db", "median_latency_s",
                             "detected_periods", "median_open", "median_closed")},
        "forced": verdict == "unsuitable",
        "recording": folder.name,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    if args.no_save:
        return calibration
    if verdict == "unsuitable" and not args.force:
        print(f"[INFO] Not saving {ALPHA_CALIBRATION_FILE.name} (unsuitable). Use --force to save anyway.")
        return calibration
    ALPHA_CALIBRATION_FILE.write_text(json.dumps(calibration, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Saved {ALPHA_CALIBRATION_FILE.name} — starter_car.py will use it.")
    return calibration


if __name__ == "__main__":
    main()
