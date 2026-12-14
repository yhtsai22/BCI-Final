"""
Alpha calibration recording: alternates eyes OPEN / eyes CLOSED, records the EEG, then
analyzes it and decides whether alpha control will work for this person.

Usage:
    python alpha/record.py                     # real headset (stream name contains 083703)
    python alpha/record.py --stream 083703     # a different headset
    python alpha/record.py --simulate          # no hardware, fake EEG for testing
    python alpha/record.py --trials 4          # shorter session

Cues are shown in the terminal and as beeps (the subject cannot read with eyes closed):
    1 beep  = close your eyes
    2 beeps = open your eyes
A helper can also read the terminal out loud.

Saved to alpha/recordings/<date>_<time>/ : eeg.csv, events.csv, session.json, and after
the analysis report.png. The result goes to alpha_calibration.json (project root), which
starter_car.py and starter_car_eeg.py load automatically.
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pylsl import local_clock

from bci_car.alpha import peak_to_peak
from bci_car.recording import EventWriter
from ssvep.eeg_source import LslSource, SimulatedSource

RECORDINGS_DIR = Path(__file__).resolve().parent / "recordings"
REQUIRED = ("O1", "O2")


def beep(times: int):
    try:
        import winsound  # Windows: a real tone, easy to hear in a noisy room
        for _ in range(times):
            winsound.Beep(880, 200)
            time.sleep(0.12)
    except ImportError:
        for _ in range(times):
            print("\a", end="", flush=True)
            time.sleep(0.3)


def wait_for_stream(source, timeout_s: float) -> bool:
    end = time.monotonic() + timeout_s
    last = ""
    while time.monotonic() < end:
        if source.receiving() and source.labels:
            return True
        if source.message != last:
            last = source.message
            print(f"[..] {last}")
        time.sleep(0.3)
    return False


def check_signal(source) -> bool:
    """Print the signal size of O1/O2 over the last 2 s; False if unusable."""
    t, x = source.get(local_clock() - 2.0)
    if x.shape[1] < source.fs:
        print("[FAIL] Not enough data arrived in the last 2 s.")
        return False
    ok = True
    for name in REQUIRED:
        row = x[source.labels.index(name)]
        p2p = peak_to_peak(row[None, :], source.fs)
        state = "OK"
        if p2p < 1.0:
            state, ok = "FLAT (electrode not touching?)", False
        elif p2p > 200:
            state = "NOISY (check contact, keep still)"
        print(f"  {name}: {p2p:7.1f} uV peak-to-peak (3-45 Hz)  {state}")
    return ok


def run_phase(label: str, seconds: float, trial: int, n_trials: int, events: EventWriter):
    text = {"open": "睜眼 OPEN  — 看前方，放鬆", "closed": "閉眼 CLOSED — 放鬆，不要動"}[label]
    beep(1 if label == "closed" else 2)
    events.write(local_clock(), "start", label, trial)
    end = time.monotonic() + seconds
    started = time.monotonic()
    while (left := end - time.monotonic()) > 0:
        print(f"\r  [{trial + 1}/{n_trials}] {text}   剩 {left:4.1f} s   ", end="", flush=True)
        time.sleep(min(0.1, left))
    print()
    if time.monotonic() - started > seconds + 1.0:
        print("[WARN] This period ran longer than planned (computer busy or asleep?). "
              "The analysis only uses the planned length.")


def main():
    parser = argparse.ArgumentParser(description="Alpha (eyes closed) calibration recording")
    parser.add_argument("--stream", default="083703", help="LSL stream name keyword (default: 083703)")
    parser.add_argument("--simulate", action="store_true", help="Fake EEG, no hardware needed")
    parser.add_argument("--trials", type=int, default=8, help="Open+closed pairs (default: 8)")
    parser.add_argument("--open-s", type=float, default=8.0, help="Seconds per eyes-open period")
    parser.add_argument("--closed-s", type=float, default=8.0, help="Seconds per eyes-closed period")
    parser.add_argument("--no-analyze", action="store_true", help="Only record")
    args = parser.parse_args()

    state = {"closed": False}
    if args.simulate:
        source = SimulatedSource(lambda: None, eyes_closed=lambda: state["closed"])
    else:
        source = LslSource(args.stream)
    source.start()

    print("=" * 60)
    print(" Alpha calibration" + ("  [SIMULATED EEG]" if args.simulate else ""))
    print("=" * 60)
    if not wait_for_stream(source, 30.0):
        print(f"[FAIL] No EEG stream. Last status: {source.message}")
        source.close()
        sys.exit(1)
    missing = [c for c in REQUIRED if c not in source.labels]
    if missing:
        print(f"[FAIL] Channels {missing} not in the stream (has {source.labels}).")
        source.close()
        sys.exit(1)
    print(f"[OK] {source.name}, {source.fs:g} Hz, channels: {', '.join(source.labels)}")
    time.sleep(2.2)
    print("\nSignal check:")
    if not check_signal(source):
        print("[FAIL] Fix the electrodes and try again.")
        source.close()
        sys.exit(1)

    folder = RECORDINGS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    total = args.trials * (args.open_s + args.closed_s)
    print(f"\n{args.trials} rounds of eyes open {args.open_s:g} s / closed {args.closed_s:g} s "
          f"(about {total / 60:.1f} min).")
    print("1 beep = CLOSE eyes, 2 beeps = OPEN eyes. Sit still, relax, do not clench the jaw.")
    input("Press Enter to start... ")

    source.start_recording(folder / "eeg.csv")
    events = EventWriter(folder / "events.csv")
    finished = False
    try:
        for i in (3, 2, 1):
            print(f"\r  Starting in {i}...", end="", flush=True)
            time.sleep(1)
        print()
        for trial in range(args.trials):
            state["closed"] = False
            run_phase("open", args.open_s, trial, args.trials, events)
            state["closed"] = True
            run_phase("closed", args.closed_s, trial, args.trials, events)
        state["closed"] = False
        events.write(local_clock(), "end")
        beep(2)
        finished = True
        time.sleep(0.6)  # let the last samples arrive
    except KeyboardInterrupt:
        events.write(local_clock(), "end")
        print("\n[INFO] Stopped early; the finished rounds are kept.")
    finally:
        events.close()
        source.close()

    (folder / "session.json").write_text(json.dumps({
        "type": "alpha",
        "stream": source.name,
        "simulated": args.simulate,
        "fs": source.fs,
        "labels": source.labels,
        "trials": args.trials,
        "open_s": args.open_s,
        "closed_s": args.closed_s,
        "finished": finished,
        "started": folder.name,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Saved to {folder}")

    if not args.no_analyze:
        import analyze
        analyze.main([str(folder)])


if __name__ == "__main__":
    main()
