"""
SSVEP driving calibration: the same three-box screen used while driving, with cues telling
the subject which box to look at. Records the EEG, then analyzes it (drive_analysis.py),
decides whether SSVEP control is suitable, and writes ssvep_drive_calibration.json.

Usage:
    python ssvep/calibrate_drive.py --freqs 14 16 18          # forward left right (Hz)
    python ssvep/calibrate_drive.py --freqs 14 16 18 --quick  # ~1.5 min, for on-site recalibration
    python ssvep/calibrate_drive.py --simulate                # no hardware

Pick the frequencies first with ssvep/record.py (avoid 8-13 Hz: alpha changes with stress).
Keys: Space = start, F11 = fullscreen, Esc = leave fullscreen.

Sequence: 10 s looking at the centre +, then N rounds of (forward, left, right in random
order, each followed by a rest on the +), then 2 x eyes closed (1 beep = close,
2 beeps = open). Run it with alpha_calibration.json present so the eyes-closed stop is
checked under the flicker too.

Saved to ssvep/drive_recordings/<date>_<time>/ : eeg.csv, events.csv, session.json, report.png

WARNING: flickering light can trigger seizures in people with photosensitive epilepsy.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from pylsl import local_clock
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication

from bci_car.recording import EventWriter
from drive_analysis import RECORDINGS_DIR, analyze
from drive_display import ARROWS, TARGETS, DriveStimulus, enable_vsync, install_window_keys
from eeg_source import LslSource, SimulatedSource

FIRST_REST_S = 10.0
CLOSED_S = 6.0
REQUIRED = ("O1", "O2")


def beep(times: int):
    try:
        import winsound
        for _ in range(times):
            winsound.Beep(880, 200)
    except ImportError:
        for _ in range(times):
            QApplication.beep()


def build_steps(rounds, target_s, rest_s, rng):
    """(label, seconds, trial, message). trial = round number; -1 = not part of a round."""
    steps = [("rest", FIRST_REST_S, -1, "看中間的 +，放鬆")]
    for r in range(rounds):
        for target in rng.permutation(TARGETS):
            steps.append((str(target), target_s, r, f"看 {ARROWS[target]} 的方塊"))
            steps.append(("rest", rest_s, r, "看中間的 +"))
    for c in range(2):
        steps.append(("closed", CLOSED_S, 100 + c, "閉上眼睛（聽到兩聲再睜開）"))
        steps.append(("rest", rest_s, -1, "睜眼，看中間的 +"))
    return steps


class Calibration:
    def __init__(self, args):
        self.args = args
        self.freqs = dict(zip(TARGETS, args.freqs))
        self.state = {"freq": None, "closed": False}
        if args.simulate:
            self.source = SimulatedSource(lambda: self.state["freq"],
                                          eyes_closed=lambda: self.state["closed"])
        else:
            self.source = LslSource(args.stream)
        self.source.start()

        self.view = DriveStimulus(self.freqs, args.contrast)
        self.view.setWindowTitle("SSVEP 駕駛校正" + ("【模擬】" if args.simulate else ""))
        self.view.resize(1200, 750)
        install_window_keys(self.view)
        QShortcut(QKeySequence(Qt.Key.Key_Space), self.view, activated=self.start)

        rounds = 3 if args.quick else args.rounds
        self.steps = build_steps(rounds, args.target_s, args.rest_s, np.random.default_rng())
        self.total_s = sum(s[1] for s in self.steps)
        self.started = False
        self.events = None
        self.folder = None

        self.status_timer = QTimer(self.view)
        self.status_timer.timeout.connect(self._show_status)
        self.status_timer.start(500)
        self._show_status()

    def _show_status(self):
        if self.started:
            return
        if self.args.autostart and self.source.receiving():
            self.start()
            return
        if self.source.receiving():
            missing = [c for c in REQUIRED if c not in self.source.labels]
            if missing:
                self.view.message = f"串流缺少 {missing}"
            else:
                self.view.message = (f"{self.source.message}\n按空白鍵開始（約 {self.total_s / 60:.1f} 分鐘）\n"
                                     "黃框 = 要看的方塊；沒有黃框時看中間的 +")
        else:
            self.view.message = self.source.message

    def start(self):
        if self.started or not self.source.receiving():
            return
        if any(c not in self.source.labels for c in REQUIRED):
            return
        self.started = True
        self.folder = RECORDINGS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.folder.mkdir(parents=True)
        self.source.start_recording(self.folder / "eeg.csv")
        self.events = EventWriter(self.folder / "events.csv")
        self._run_step(0)

    def _run_step(self, i):
        if i == len(self.steps):
            self.events.write(local_clock(), "end")
            self.view.cue, self.view.message = None, "完成！分析中…"
            beep(2)
            QTimer.singleShot(700, self._finish)  # let the last samples arrive
            return
        label, seconds, trial, message = self.steps[i]
        if label == "closed" or (i > 0 and self.steps[i - 1][0] == "closed"):
            beep(1 if label == "closed" else 2)
        self.state["closed"] = label == "closed"
        self.state["freq"] = self.freqs.get(label)
        self.view.cue = label if label in TARGETS else None
        self.view.message = f"{message}\n({i + 1}/{len(self.steps)})"
        self.events.write(local_clock(), "start", label, trial)
        print(f"[{i + 1:3d}/{len(self.steps)}] {label:<8} {seconds:g} s")
        QTimer.singleShot(int(seconds * 1000), lambda: self._run_step(i + 1))

    def _finish(self):
        self.events.close()
        self.source.close()
        (self.folder / "session.json").write_text(json.dumps({
            "type": "ssvep_drive",
            "stream": self.source.name,
            "simulated": self.args.simulate,
            "fs": self.source.fs,
            "labels": self.source.labels,
            "freqs": self.freqs,
            "contrast": self.args.contrast,
            "target_s": self.args.target_s,
            "rest_s": self.args.rest_s,
            "started": self.folder.name,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[OK] Saved to {self.folder}")
        cal = analyze(self.folder, force=self.args.force)
        if cal is None:
            self.view.message = "分析失敗，請看終端機訊息"
        else:
            s = cal["metrics"]["success"]
            self.view.message = (f"判定：{ {'suitable': '適合', 'marginal': '勉強可用', 'unsuitable': '不適合'}[cal['verdict']] }\n"
                                 + "  ".join(f"{ARROWS[k]} {s[k]:.0%}" for k in TARGETS)
                                 + "\n詳細結果在終端機；可以關閉視窗")
        self.view.running = False
        if self.args.autostart:
            QTimer.singleShot(3000, QApplication.quit)


def main():
    parser = argparse.ArgumentParser(description="SSVEP driving calibration")
    parser.add_argument("--freqs", type=float, nargs=3, default=[14.0, 16.0, 18.0],
                        metavar=("FORWARD", "LEFT", "RIGHT"), help="Box frequencies in Hz (default 14 16 18)")
    parser.add_argument("--stream", default="083703", help="LSL stream name keyword (default: 083703)")
    parser.add_argument("--simulate", action="store_true", help="Fake EEG, no hardware needed")
    parser.add_argument("--rounds", type=int, default=6, help="Rounds of forward/left/right (default 6)")
    parser.add_argument("--quick", action="store_true", help="3 rounds only (~1.5 min)")
    parser.add_argument("--target-s", type=float, default=4.0, help="Seconds per box (default 4)")
    parser.add_argument("--rest-s", type=float, default=3.0, help="Seconds on the centre + (default 3)")
    parser.add_argument("--contrast", type=float, default=0.7, help="Flicker contrast 0-1 (default 0.7)")
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--force", action="store_true", help="Save the calibration even if unsuitable")
    parser.add_argument("--autostart", action="store_true", help=argparse.SUPPRESS)  # for testing
    args = parser.parse_args()

    doubles = [(a, b) for a in args.freqs for b in args.freqs if abs(2 * a - b) < 0.3]
    if doubles or len(set(args.freqs)) < 3:
        parser.error("frequencies must differ and none may be double another one")
    if any(8.0 <= f <= 13.0 for f in args.freqs):
        print("[WARN] A frequency is in the alpha band (8-13 Hz): alpha changes with stress and "
              "eye closure, which makes that box less reliable.")

    enable_vsync()
    app = QApplication(sys.argv[:1])
    cal = Calibration(args)
    cal.view.showFullScreen() if args.fullscreen else cal.view.show()
    code = app.exec()
    if not cal.started:
        cal.source.close()
    sys.exit(code)


if __name__ == "__main__":
    main()
