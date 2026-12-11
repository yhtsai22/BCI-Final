"""
SSVEP recorder: flickers several frequencies in random order, records the EEG, and
ranks live which frequency gives the strongest brain response.

Usage:
    python ssvep/record.py                    # real headset (stream name contains 083703)
    python ssvep/record.py --stream 083703    # a different headset
    python ssvep/record.py --simulate         # no hardware, fake EEG for testing

Keys: F11 = fullscreen, Esc = leave fullscreen / stop the recording

Every session is saved to ssvep/recordings/<date>_<time>/ :
    eeg.csv       raw EEG of every channel, one row per sample (unfiltered)
    events.csv    when each rest / flicker period started and ended (same clock)
    session.json  settings used
    results.csv   the live ranking
Analyze it later with:  python ssvep/analyze.py

WARNING: flickering light can trigger seizures in people with photosensitive epilepsy.
"""

import argparse
import csv
import ctypes
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from pylsl import local_clock
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut, QSurfaceFormat
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QDoubleSpinBox, QFormLayout, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QMainWindow, QPushButton, QSpinBox,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

import scoring
from eeg_source import LslSource, SimulatedSource
from flicker import MAX_FREQ_RATIO, MIN_FREQ_HZ, FlickerWidget

RECORDINGS_DIR = Path(__file__).resolve().parent / "recordings"
# No frequency here is double another one, so responses cannot be mixed up
DEFAULT_FREQS = "7, 8, 9, 10, 11, 12, 13, 15"
BASELINE_S = 10.0      # the first rest is longer, to get a good baseline
DATA_DELAY_S = 0.5     # wait for the last samples to arrive before scoring


def make_order(freqs, repeats, rng):
    """Random order in blocks (each block has every frequency once), no immediate repeats."""
    order = []
    for _ in range(repeats):
        block = list(rng.permutation(freqs))
        if order and block[0] == order[-1]:
            block[0], block[-1] = block[-1], block[0]
        order += block
    return [float(f) for f in order]


class RecorderWindow(QMainWindow):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.channels = [c.strip() for c in args.channels.split(",")]
        self.setWindowTitle("SSVEP 錄製" + ("【模擬】" if args.simulate else ""))
        self.resize(1200, 750)

        # session state
        self.recording = False
        self.session_id = 0      # guards delayed callbacks against a stopped session
        self.flickering = False
        self.events_file = None
        self.live_text = ""

        self._build_ui()

        if args.simulate:
            self.source = SimulatedSource(
                lambda: self.flicker.freq if self.flicker.running else None)
        else:
            self.source = LslSource(args.stream)
        self.source.start()

        self.phase_timer = QTimer(self, singleShot=True)
        self.phase_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.phase_timer.timeout.connect(lambda: self.next_step())
        self.next_step = lambda: None

        refresh = QTimer(self)
        refresh.timeout.connect(self._refresh)
        refresh.start(500)
        self._refresh()

    # ---------------------------------------------------------------- UI

    def _build_ui(self):
        self.flicker = FlickerWidget(10.0)
        self.flicker.idle_level = 0.5  # gray at rest: same average brightness as flicker

        self.overlay = QLabel("請看著畫面中央", alignment=Qt.AlignmentFlag.AlignCenter)
        self.overlay.setStyleSheet("color: black; font-size: 32px; background: transparent;")
        QVBoxLayout(self.flicker).addWidget(self.overlay)

        self.connection = QLabel(wordWrap=True)
        self.freqs_edit = QLineEdit(self.args.freqs)
        self.repeats_box = QSpinBox(minimum=1, maximum=50, value=5, suffix=" 次")
        self.flicker_box = QDoubleSpinBox(
            minimum=scoring.ONSET_SKIP_S + self.args.window, maximum=60, value=5, suffix=" 秒", decimals=1)
        self.rest_box = QDoubleSpinBox(
            minimum=scoring.REST_SKIP_S + self.args.window, maximum=60, value=4, suffix=" 秒", decimals=1)
        self.duration = QLabel()
        self.inputs = [self.freqs_edit, self.repeats_box, self.flicker_box, self.rest_box]

        form = QFormLayout()
        form.addRow("測試頻率 (Hz)", self.freqs_edit)
        form.addRow("每個頻率測", self.repeats_box)
        form.addRow("每次閃爍", self.flicker_box)
        form.addRow("每次休息", self.rest_box)
        form.addRow("總時間約", self.duration)

        self.start_btn = QPushButton("開始錄製", clicked=self.toggle_recording)
        self.start_btn.setMinimumHeight(40)

        self.progress = QLabel(wordWrap=True)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["名次", "頻率", "次數", "增強 dB", "辨識率"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.result = QLabel(wordWrap=True)
        self.result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.panel = QWidget()
        self.panel.setFixedWidth(340)
        column = QVBoxLayout(self.panel)
        column.addWidget(self.connection)
        column.addLayout(form)
        column.addWidget(self.start_btn)
        column.addWidget(self.progress)
        column.addWidget(self.table, 1)
        column.addWidget(self.result)

        central = QWidget()
        row = QHBoxLayout(central)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self.flicker, 1)
        row.addWidget(self.panel)
        self.setCentralWidget(central)

        QShortcut(QKeySequence(Qt.Key.Key_F11), self, activated=self.toggle_fullscreen)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self.escape)

    def toggle_fullscreen(self):
        going_full = not self.isFullScreen()
        self.panel.setVisible(not going_full)
        if going_full:
            self.showFullScreen()
        else:
            self.showNormal()

    def escape(self):
        if self.isFullScreen():
            self.toggle_fullscreen()
        elif self.recording:
            self.finish(completed=False)

    def _refresh(self):
        """Twice a second: connection status, time estimate, live guess."""
        ok = self.source.receiving()
        message = self.source.message
        if self.source.connected and not ok:
            message = "連線中斷：沒有收到資料"
        self.connection.setText(("🟢 " if ok else "🔴 ") + message)
        self.start_btn.setEnabled(ok or self.recording)

        if not self.recording:
            try:
                trials = len(self._parse_freqs()) * self.repeats_box.value()
                total = BASELINE_S + trials * (self.flicker_box.value() + self.rest_box.value())
                self.duration.setText(f"{total / 60:.1f} 分鐘（{trials} 次閃爍）")
            except ValueError as e:
                self.duration.setText(str(e))
            return

        if self.flickering and local_clock() - self.flicker_start > scoring.ONSET_SKIP_S + self.args.window:
            t, x = self._recent(local_clock() - self.args.window - 2 * scoring.PAD_S)
            if len(t):
                windows = scoring.cut_windows(
                    t, x, t[-1] - self.args.window - 0.01, t[-1], self.source.fs, self.args.window)
                if windows:
                    self.live_text = f"　即時偵測：{self.scorer.classify(windows[-1]):g} Hz"
        self._show_progress()

    def _show_progress(self):
        text = f"第 {self.index + 1}/{len(self.order)} 次："
        text += f"閃爍 {self.order[self.index]:g} Hz{self.live_text}" if self.flickering else "休息"
        if self.no_data:
            text += f"\n⚠ {self.no_data} 次沒有可用資料（斷線或雜訊過大）"
        self.progress.setText(text)

    def _show_ranking(self):
        rows = self.scorer.ranking()
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            has = r["trials"] > 0
            cells = [str(i + 1) if has else "", f"{r['freq']:g} Hz", str(r["trials"]),
                     f"{r['gain_db']:+.1f}" if has else "", f"{r['accuracy']:.0%}" if has else ""]
            for j, cell in enumerate(cells):
                item = QTableWidgetItem(cell)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(i, j, item)
        return rows

    # ---------------------------------------------------------------- recording

    def _parse_freqs(self):
        limit = self.screen().refreshRate() * MAX_FREQ_RATIO
        try:
            freqs = sorted({float(v) for v in re.split(r"[,\s，、]+", self.freqs_edit.text()) if v})
        except ValueError:
            raise ValueError("頻率請用數字，以逗號分開")
        if len(freqs) < 2:
            raise ValueError("至少要 2 個頻率才能比較")
        # The band-pass filter removes everything below its lower edge
        low = max(MIN_FREQ_HZ, scoring.BAND_HZ[0] + 1)
        if not all(low <= f <= limit for f in freqs):  # also rejects nan
            raise ValueError(f"頻率要在 {low:g}–{limit:g} Hz 之間")
        return freqs

    def _recent(self, since):
        """Recent data of the scored channels only."""
        t, x = self.source.get(since)
        return t, x[self.channel_idx]

    def toggle_recording(self):
        if self.recording:
            self.finish(completed=False)
        else:
            self.start_recording()

    def start_recording(self):
        for box in self.inputs[1:]:
            box.interpretText()
        try:
            freqs = self._parse_freqs()
            missing = [c for c in self.channels if c not in self.source.labels]
            if missing:
                raise ValueError(f"腦波帽沒有這些通道：{', '.join(missing)}")
        except ValueError as e:
            self.result.setText(f"⚠ {e}")
            return

        self.channel_idx = [self.source.labels.index(c) for c in self.channels]
        self.order = make_order(freqs, self.repeats_box.value(), np.random.default_rng())
        self.scorer = scoring.Scorer(freqs, self.source.fs, self.args.max_uv)
        self.index = 0
        self.no_data = 0
        self.session_id += 1

        self.folder = RECORDINGS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.folder.mkdir(parents=True)
        self.info = {
            "started": datetime.now().isoformat(timespec="seconds"),
            "completed": False,
            "simulated": self.source.simulated,
            "stream": self.source.name,
            "sample_rate": self.source.fs,
            "channels": self.source.labels,
            "scored_channels": self.channels,
            "window_s": self.args.window,
            "max_uv": self.args.max_uv,
            "freqs_hz": freqs,
            "repeats": self.repeats_box.value(),
            "flicker_s": self.flicker_box.value(),
            "rest_s": self.rest_box.value(),
            "order_hz": self.order,
            "screen_refresh_hz": self.screen().refreshRate(),
        }
        self._save_info()
        self.source.start_recording(self.folder / "eeg.csv")
        self.events_file = open(self.folder / "events.csv", "w", newline="", encoding="utf-8")
        self.events = csv.writer(self.events_file)
        self.events.writerow(["time", "event", "trial", "freq_hz", "screen_fps"])

        self.recording = True
        self.start_btn.setText("停止錄製")
        for widget in self.inputs:
            widget.setEnabled(False)
        self.result.setText("")
        self._show_ranking()
        _keep_screen_on(True)
        self._begin_rest()

    def _save_info(self):
        with open(self.folder / "session.json", "w", encoding="utf-8") as f:
            json.dump(self.info, f, ensure_ascii=False, indent=2)

    def _log(self, event, now, fps=""):
        self.events.writerow([f"{now:.6f}", event, self.index, f"{self.order[self.index]:g}", fps])
        self.events_file.flush()

    def _then(self, seconds, step):
        self.next_step = step
        self.phase_timer.start(int(seconds * 1000))

    def _later(self, seconds, func, *args):
        """Run func after a delay, unless the recording was stopped meanwhile."""
        session = self.session_id
        QTimer.singleShot(int(seconds * 1000),
                          lambda: func(*args) if self.recording and session == self.session_id else None)

    def _begin_rest(self):
        self.rest_start = local_clock()
        self._log("rest_start", self.rest_start)
        self.overlay.setText("＋\n休息：請睜眼看中央，可以眨眼")
        self.overlay.show()
        self._show_progress()
        rest = self.rest_box.value()
        self._then(max(rest, BASELINE_S) if self.index == 0 else rest, self._begin_flicker)

    def _begin_flicker(self):
        self.overlay.hide()
        self.flicker.freq = self.order[self.index]
        self.flicker.frames = 0
        self.flicker_start = local_clock()
        self.flicker.start()
        self.flickering = True
        self.live_text = ""
        self._log("flicker_start", self.flicker_start)
        self._show_progress()
        self._later(DATA_DELAY_S, self._score_rest, self.rest_start, self.flicker_start)
        self._then(self.flicker_box.value(), self._end_flicker)

    def _end_flicker(self):
        end = local_clock()
        self.flicker.stop()
        self.flickering = False
        fps = self.flicker.frames / (end - self.flicker_start)
        self._log("flicker_end", end, f"{fps:.1f}")
        self._later(DATA_DELAY_S, self._score_flicker, self.order[self.index], self.flicker_start, end)
        if self.index + 1 < len(self.order):
            self.index += 1
            self._begin_rest()
        else:
            self.overlay.setText("完成！")
            self.overlay.show()
            self._then(DATA_DELAY_S + 0.2, lambda: self.finish(completed=True))

    def _windows(self, start, stop):
        t, x = self._recent(start - scoring.PAD_S)
        return scoring.cut_windows(t, x, start, stop, self.source.fs, self.args.window)

    def _score_rest(self, start, stop):
        self.scorer.add_rest(self._windows(start + scoring.REST_SKIP_S, stop))

    def _score_flicker(self, freq, start, stop):
        if not self.scorer.add_flicker(freq, self._windows(start + scoring.ONSET_SKIP_S, stop)):
            self.no_data += 1
        self._show_ranking()

    def finish(self, completed):
        if not self.recording:
            return
        self.recording = False
        self.phase_timer.stop()
        if not completed:
            self._log("aborted", local_clock())
        self.flicker.stop()
        self.flickering = False
        self.source.stop_recording()
        self.events_file.close()
        rows = self._show_ranking()
        scoring.write_results(self.folder / "results.csv", rows)
        self.info["completed"] = completed
        self._save_info()
        _keep_screen_on(False)

        self.start_btn.setText("開始錄製")
        for widget in self.inputs:
            widget.setEnabled(True)
        self.overlay.setText("完成！" if completed else "已停止")
        self.overlay.show()
        self.progress.setText("錄製完成" if completed else "已停止，錄到的部分都有存檔")
        if self.no_data:
            self.progress.setText(self.progress.text() + f"\n⚠ {self.no_data} 次沒有可用資料（斷線或雜訊過大）")
        note = "【模擬訊號，不是真的腦波】\n" if self.source.simulated else ""
        self.result.setText(f"{note}{scoring.verdict(rows)}\n\n存檔：{self.folder}")

    def closeEvent(self, event):
        self.finish(completed=False)
        self.source.close()
        super().closeEvent(event)


def _keep_screen_on(on: bool):
    """Stop Windows from dimming or sleeping during a recording."""
    if sys.platform == "win32":
        continuous, system, display = 0x80000000, 0x1, 0x2
        ctypes.windll.kernel32.SetThreadExecutionState(
            ctypes.c_uint(continuous | (system | display if on else 0)))


def main():
    parser = argparse.ArgumentParser(description="SSVEP recorder")
    parser.add_argument("--stream", default="083703", help="LSL stream name keyword (default: 083703 = our headset)")
    parser.add_argument("--simulate", action="store_true", help="Use fake EEG (no hardware needed)")
    parser.add_argument("--freqs", default=DEFAULT_FREQS, help=f"Frequencies to test (default: {DEFAULT_FREQS})")
    parser.add_argument("--channels", default=scoring.DEFAULT_CHANNELS, help="Channels used for scoring; all are recorded anyway (default: %(default)s)")
    parser.add_argument("--window", type=float, default=scoring.DEFAULT_WINDOW_S, help="Analysis window in seconds (default: %(default)s)")
    parser.add_argument("--max-uv", type=float, default=scoring.DEFAULT_MAX_UV, help="Ignore windows with a larger swing than this, in uV (default: %(default)s)")
    args = parser.parse_args()

    fmt = QSurfaceFormat()
    fmt.setSwapInterval(1)  # vsync
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv[:1])
    window = RecorderWindow(args)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
