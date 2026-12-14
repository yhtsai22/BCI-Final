"""
Analyze an SSVEP driving calibration (ssvep/calibrate_drive.py): decide whether the three
boxes can be told apart reliably, and fit the decision thresholds used by starter_car_eeg.py.

Usage:
    python ssvep/drive_analysis.py                              # latest calibration
    python ssvep/drive_analysis.py ssvep/drive_recordings/20261215_140000
    python ssvep/drive_analysis.py --channels O1,O2 --force

How it is judged (everything is cross-validated: one round of forward/left/right is left
out at a time, thresholds are fitted on the rest, then the left-out round is replayed
exactly like the car would see it, including the 3-in-a-row confirmation):
    success     a box period produced the right command first, and no wrong one before it
    latency     time from the cue until that command
    false/min   commands produced while only looking at the centre +
Verdict:
    suitable    every box >= 80 % success and <= 1 false command per minute
    marginal    every box >= 60 % success and <= 3 false commands per minute
    unsuitable  otherwise -> calibration file not written (unless --force)
Window length: 1, 1.5 and 2 s are compared; the shortest one within 5 % of the best success
is used, because a shorter window lets turns stop sooner.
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

from bci_car.alpha import ALPHA_CALIBRATION_FILE, alpha_feature
from bci_car.recording import latest_recording, load_eeg, load_segments, load_session
from bci_car.ssvep_drive import (CONFIRM_N, SSVEP_CALIBRATION_FILE, TARGETS, decide,
                                 ssvep_corrs)

RECORDINGS_DIR = Path(__file__).resolve().parent / "drive_recordings"  # not recordings/: ssvep/analyze.py picks its latest
STEP_S = 0.2
WINDOWS_S = (1.0, 1.5, 2.0)
TARGET_SKIP_S = 0.5      # windows used for fitting start this long after the cue
REST_SKIP_S = 1.0
MAX_FALSE_WINDOWS = 0.05
Z_GRID = np.arange(1.0, 12.01, 0.25)
MARGIN_GRID = (0.0, 0.5, 1.0, 1.5, 2.0)
DEFAULT_CHANNELS = ("O1", "O2", "Pz")
VERDICT_TEXT = {"suitable": "適合", "marginal": "勉強可用", "unsuitable": "不適合"}
COLORS = {"forward": "#257de0", "left": "#2ca02c", "right": "#f47230", "rest": "#cccccc",
          "closed": "#9467bd"}


def compute_grid(t, x, fs, segments, freqs, window_s):
    """Window ends every STEP_S inside the recorded periods, with CCA correlations."""
    n = int(window_s * fs)
    ends = np.concatenate([np.arange(s["start"] + STEP_S, s["end"] + 1e-9, STEP_S) for s in segments])
    idx = np.searchsorted(t, ends)
    keep = idx >= n
    ends, idx = ends[keep], idx[keep]
    corrs = np.full((len(ends), len(freqs)), np.nan)
    for j, i in enumerate(idx):
        c = ssvep_corrs(x[:, i - n:i], fs, freqs)
        if c is not None:
            corrs[j] = c
    return ends, corrs


def describe(ends, segments, window_s):
    label = np.full(len(ends), "", dtype=object)
    trial = np.full(len(ends), -1)
    seg_id = np.full(len(ends), -1)
    inside = np.zeros(len(ends), dtype=bool)
    for k, s in enumerate(segments):
        sel = (ends > s["start"]) & (ends <= s["end"])
        label[sel], trial[sel], seg_id[sel] = s["label"], s["trial"], k
        skip = TARGET_SKIP_S if s["label"] in TARGETS else REST_SKIP_S
        inside |= sel & (ends - window_s >= s["start"] + skip)
    return label, trial, seg_id, inside


def fit(corrs, label, use):
    """Rest statistics + (z_threshold, margin) maximizing mean hit rate with few false windows."""
    rest = use & (label == "rest") & ~np.isnan(corrs[:, 0])
    if rest.sum() < 5:
        return None
    mean, std = corrs[rest].mean(axis=0), np.maximum(corrs[rest].std(axis=0), 1e-3)
    z = (corrs - mean) / std
    valid = ~np.isnan(corrs[:, 0])
    tgt = {k: use & valid & (label == k) for k in TARGETS}
    best = None
    rest_z = z[rest]
    for margin in MARGIN_GRID:
        for thr in Z_GRID:
            false = np.mean([decide(r, thr, margin) is not None for r in rest_z])
            if false > MAX_FALSE_WINDOWS:
                continue
            hits = [np.mean([decide(r, thr, margin) == i for r in z[tgt[k]]]) if tgt[k].any() else 0.0
                    for i, k in enumerate(TARGETS)]
            score = (np.mean(hits), min(hits), -thr)
            if best is None or score > best[0]:
                best = (score, thr, margin)
    if best is None:
        return None
    return {"rest_mean": mean, "rest_std": std, "z_threshold": float(best[1]), "margin": float(best[2])}


def replay_segment(z, valid, sel, model):
    """Online decision sequence over one period: (first confirmed target, its time index)."""
    streak_label, streak = None, 0
    for j in np.flatnonzero(sel):
        cand = None
        if valid[j]:
            k = decide(z[j], model["z_threshold"], model["margin"])
            cand = None if k is None else TARGETS[k]
        if cand is not None and cand == streak_label:
            streak += 1
        else:
            streak_label, streak = cand, int(cand is not None)
        if streak >= CONFIRM_N:
            return streak_label, j
    return None, None


def evaluate_window(t, x, fs, segments, freqs, window_s):
    ends, corrs = compute_grid(t, x, fs, segments, freqs, window_s)
    label, trial, seg_id, inside = describe(ends, segments, window_s)
    valid = ~np.isnan(corrs[:, 0])
    rounds = sorted({s["trial"] for s in segments if s["label"] in TARGETS})
    confusion = {k: {c: 0 for c in (*TARGETS, "none")} for k in TARGETS}
    latencies = {k: [] for k in TARGETS}
    false_cmds, rest_seconds = 0, 0.0
    for r in rounds:
        model = fit(corrs, label, inside & (trial != r))
        if model is None:
            continue
        z = (corrs - model["rest_mean"]) / model["rest_std"]
        for k, s in enumerate(segments):
            if s["trial"] != r:
                continue
            sel = seg_id == k
            got, j = replay_segment(z, valid, sel, model)
            if s["label"] in TARGETS:
                confusion[s["label"]][got or "none"] += 1
                if got == s["label"]:
                    latencies[s["label"]].append(ends[j] - s["start"])
            elif s["label"] == "rest":
                # Only windows whose data is all from the rest: right after a box the
                # window still holds that box's response (that is lag, not a false command).
                clean = sel & (ends - window_s >= s["start"])
                if clean.any():
                    got, _ = replay_segment(z, valid, clean, model)
                    rest_seconds += s["end"] - s["start"] - window_s
                    false_cmds += got is not None
    success = {k: confusion[k][k] / max(1, sum(confusion[k].values())) for k in TARGETS}
    return {
        "window_s": window_s,
        "success": success,
        "mean_success": float(np.mean(list(success.values()))),
        "latency_s": {k: float(np.median(v)) if v else float("nan") for k, v in latencies.items()},
        "false_per_min": false_cmds / max(rest_seconds / 60, 1e-9),
        "confusion": confusion,
        "rejected": int(np.sum(inside & ~valid)),
        "grid": (ends, corrs, label, inside),
    }


def verdict_of(m) -> str:
    worst = min(m["success"].values())
    if worst >= 0.8 and m["false_per_min"] <= 1.0:
        return "suitable"
    if worst >= 0.6 and m["false_per_min"] <= 3.0:
        return "marginal"
    return "unsuitable"


def alpha_check(t, x_all, labels_all, fs, segments):
    """With the saved alpha calibration: does closing the eyes still stop the car, and does
    looking at the flicker never look like closed eyes?"""
    if not ALPHA_CALIBRATION_FILE.exists():
        return None
    cal = json.loads(ALPHA_CALIBRATION_FILE.read_text(encoding="utf-8"))
    if not all(c in labels_all for c in cal["channels"]):
        return None
    rows = [labels_all.index(c) for c in cal["channels"]]
    n = int(cal["window_s"] * fs)
    out = {}
    for name, labels in (("closed", ("closed",)), ("flicker", TARGETS)):
        vals = []
        for s in (s for s in segments if s["label"] in labels):
            for e in np.arange(s["start"] + 1.5 + cal["window_s"], s["end"], STEP_S):
                i = np.searchsorted(t, e)
                if i >= n:
                    vals.append(alpha_feature(x_all[rows, i - n:i], fs, cal["band"]))
        out[name] = float(np.mean(np.array(vals) > cal["threshold_on"])) if vals else float("nan")
    return out


def plot(path, best, segments, freqs, t0):
    ends, corrs, label, inside = best["grid"]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for s in segments:
        ax.axvspan(s["start"] - t0, s["end"] - t0, color=COLORS.get(s["label"], "#eeeeee"), alpha=0.15)
    for i, k in enumerate(TARGETS):
        ax.plot(ends - t0, corrs[:, i], color=COLORS[k], linewidth=1, label=f"{k} {freqs[i]:g} Hz")
    ax.set_xlabel("time (s)   shading = what was cued (grey = centre, purple = eyes closed)")
    ax.set_ylabel("CCA correlation")
    ax.set_title(f"SSVEP per box (window {best['window_s']:g} s)", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right", ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def analyze(folder: Path | None = None, channels=None, force=False, save=True):
    folder = Path(folder) if folder else latest_recording(RECORDINGS_DIR)
    if folder is None or not (folder / "eeg.csv").exists():
        print("[FAIL] No recording found. Record one with:  python ssvep/calibrate_drive.py")
        return None
    session = load_session(folder)
    if session.get("type") != "ssvep_drive":
        print(f"[FAIL] {folder} is not a calibrate_drive.py recording.")
        return None
    labels_all, t, x_all = load_eeg(folder / "eeg.csv")
    segments = load_segments(folder / "events.csv")
    fs = float(session["fs"])
    freqs = [session["freqs"][k] for k in TARGETS]
    channels = list(channels or [c for c in DEFAULT_CHANNELS if c in labels_all])
    missing = [c for c in channels if c not in labels_all]
    if missing or not channels:
        print(f"[FAIL] Channels {missing or channels} not in the recording ({labels_all}).")
        return None
    x = x_all[[labels_all.index(c) for c in channels]]

    print(f"\n=== SSVEP drive analysis: {folder.name} ===")
    print("Boxes: " + ", ".join(f"{k} {f:g} Hz" for k, f in zip(TARGETS, freqs))
          + f" | channels {'+'.join(channels)}")
    results = [evaluate_window(t, x, fs, segments, freqs, w) for w in WINDOWS_S]
    print(f"\n  {'window':<8}" + "".join(f"{k:>10}" for k in TARGETS) + f"{'false/min':>11}{'latency':>9}")
    for m in results:
        lat = np.nanmean(list(m["latency_s"].values()))
        print(f"  {m['window_s']:<6g}s " + "".join(f"{m['success'][k]:>10.0%}" for k in TARGETS)
              + f"{m['false_per_min']:>11.1f}{lat:>8.1f}s")
    top = max(m["mean_success"] for m in results)
    best = next(m for m in results if m["mean_success"] >= top - 0.05)

    ends, corrs, label, inside = best["grid"]
    model = fit(corrs, label, inside)
    if model is None:
        print("[FAIL] Not enough clean data looking at the centre (rest) to fit thresholds.")
        return None
    verdict = verdict_of(best)

    print(f"\nUsing window {best['window_s']:g} s. Confusion (cued -> first command):")
    print(f"  {'':<9}" + "".join(f"{c:>9}" for c in (*TARGETS, "none")))
    for k in TARGETS:
        print(f"  {k:<9}" + "".join(f"{best['confusion'][k][c]:>9}" for c in (*TARGETS, "none")))
    alpha = alpha_check(t, x_all, labels_all, fs, segments)
    if alpha:
        print(f"\nAlpha stop check: eyes closed detected {alpha['closed']:.0%} of the time; "
              f"false 'closed' while looking at boxes {alpha['flicker']:.0%}.")
        if alpha["closed"] < 0.7 or alpha["flicker"] > 0.05:
            print("  [WARN] Closing the eyes may not stop the car reliably with this display: "
                  "redo alpha/record.py or check O1/O2.")
    else:
        print("\n[WARN] No alpha calibration: closing the eyes cannot stop the car. "
              "Run alpha/record.py first.")

    print(f"\n判定：{VERDICT_TEXT[verdict]} ({verdict})")
    if verdict == "unsuitable":
        print("  三個方塊分不清楚：換頻率（ssvep/record.py 重新排名）、提高 --contrast、"
              "檢查 O1/O2，或改用 hybrid 版。")
    print(f"  z threshold {model['z_threshold']:.2f}, margin {model['margin']:.1f}")

    plot(folder / "report.png", best, segments, freqs, t[0])
    print(f"[OK] Chart: {folder / 'report.png'}")

    calibration = {
        "stream": session.get("stream", ""),
        "freqs": freqs,
        "targets": list(TARGETS),
        "channels": channels,
        "window_s": best["window_s"],
        "rest_mean": [round(float(v), 6) for v in model["rest_mean"]],
        "rest_std": [round(float(v), 6) for v in model["rest_std"]],
        "z_threshold": model["z_threshold"],
        "margin": model["margin"],
        "contrast": session.get("contrast", 0.7),
        "verdict": verdict,
        "forced": verdict == "unsuitable",
        "metrics": {
            "success": best["success"],
            "latency_s": best["latency_s"],
            "false_per_min": round(best["false_per_min"], 3),
            "confusion": best["confusion"],
            "alpha_check": alpha,
        },
        "recording": folder.name,
        "simulated": bool(session.get("simulated")),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    if not save:
        return calibration
    if verdict == "unsuitable" and not force:
        print(f"[INFO] Not saving {SSVEP_CALIBRATION_FILE.name} (unsuitable). Use --force to save anyway.")
        return calibration
    SSVEP_CALIBRATION_FILE.write_text(json.dumps(calibration, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Saved {SSVEP_CALIBRATION_FILE.name} — starter_car_eeg.py will use it.")
    return calibration


def main():
    parser = argparse.ArgumentParser(description="Analyze an SSVEP driving calibration")
    parser.add_argument("folder", nargs="?", help="Recording folder (default: latest)")
    parser.add_argument("--channels", help="Comma-separated channels (default: O1,O2,Pz)")
    parser.add_argument("--force", action="store_true", help="Save even if unsuitable")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    analyze(args.folder, args.channels.split(",") if args.channels else None, args.force, not args.no_save)


if __name__ == "__main__":
    main()
