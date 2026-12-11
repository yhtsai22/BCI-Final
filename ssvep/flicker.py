"""
SSVEP flicker window: type a frequency (Hz) and the screen flickers at that rate.

Usage:
    python ssvep/flicker.py
    python ssvep/flicker.py --freq 12

Keys: Enter = apply frequency and start, Space = start/stop,
      F11 = fullscreen, Esc = stop and leave fullscreen

How it works:
  Drawing is locked to the monitor refresh (vsync): each time a frame is shown,
  the next one is drawn. Brightness is computed from the elapsed time, so a
  dropped frame never makes the frequency drift.
  In sine mode, brightness follows a cosine, so frequencies that do not divide
  the refresh rate (e.g. 11 Hz on a 60 Hz monitor) are still accurate. Square mode
  is plain black/white, which is only evenly timed when refresh / frequency is an
  even integer (on 60 Hz: 5, 6, 7.5, 10, 15 Hz).

WARNING: flickering light can trigger seizures in people with photosensitive epilepsy.
"""

import argparse
import math
import sys
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel,
    QMainWindow, QPushButton, QVBoxLayout, QWidget,
)

GL_COLOR_BUFFER_BIT = 0x4000
MIN_FREQ_HZ = 0.5
# Just under the theoretical limit (half the refresh rate), where flicker breaks down
MAX_FREQ_RATIO = 0.45


class FlickerWidget(QOpenGLWidget):
    """Fills its whole area with a brightness that oscillates at `freq` Hz."""

    def __init__(self, freq: float):
        super().__init__()
        self.freq = freq
        self.square = False
        self.running = False
        self.idle_level = 0.0   # brightness while not flickering
        self.phase = 0.0        # in cycles; accumulated so changing freq never jumps
        self.last_time = None
        self.frames = 0         # frames drawn since the last FPS readout
        self.frameSwapped.connect(self._on_frame_shown)

    def start(self):
        self.phase = 0.0
        self.last_time = None
        self.running = True
        self.update()

    def stop(self):
        self.running = False
        self.update()

    def _on_frame_shown(self):
        if self.running:
            self.update()

    def current_level(self) -> float:
        """Advance the phase to now and return the brightness (0 = black, 1 = white)."""
        if not self.running:
            return self.idle_level
        now = time.perf_counter()
        if self.last_time is not None:
            self.phase = (self.phase + self.freq * (now - self.last_time)) % 1.0
        self.last_time = now
        if self.square:
            return 1.0 if self.phase < 0.5 else 0.0
        return 0.5 * (1.0 + math.cos(2 * math.pi * self.phase))

    def paintGL(self):
        level = self.current_level()
        self.frames += 1
        gl = self.context().functions()
        gl.glClearColor(level, level, level, 1.0)
        gl.glClear(GL_COLOR_BUFFER_BIT)


class MainWindow(QMainWindow):
    def __init__(self, freq: float):
        super().__init__()
        self.setWindowTitle("SSVEP 閃爍視窗")
        self.resize(1000, 700)

        self.flicker = FlickerWidget(freq)
        self.flicker.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.freq_box = QDoubleSpinBox()
        self.freq_box.setDecimals(2)
        # Accept any number while typing; _set_freq limits it to what the monitor can
        # show. (A tight range here would drop digits: typing "30" would become 3.)
        self.freq_box.setRange(0.0, 999.0)
        self.freq_box.setValue(freq)
        self.freq_box.setSingleStep(0.5)
        self.freq_box.setSuffix(" Hz")
        self.freq_box.setKeyboardTracking(False)  # apply on Enter, not on every digit
        self.freq_box.valueChanged.connect(self._set_freq)
        self.freq_box.lineEdit().returnPressed.connect(self._apply_and_start)

        self.wave_box = QComboBox()
        self.wave_box.addItems(["正弦波", "方波（黑白）"])
        self.wave_box.currentIndexChanged.connect(self._set_wave)

        self.toggle_btn = QPushButton("開始")
        self.toggle_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.toggle_btn.clicked.connect(self.toggle)

        full_btn = QPushButton("全螢幕 (F11)")
        full_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        full_btn.clicked.connect(self.toggle_fullscreen)

        self.status = QLabel()

        self.bar = QWidget()
        row = QHBoxLayout(self.bar)
        row.addWidget(QLabel("頻率："))
        for widget in (self.freq_box, self.wave_box, self.toggle_btn, full_btn):
            row.addWidget(widget)
        row.addStretch()
        row.addWidget(self.status)

        central = QWidget()
        column = QVBoxLayout(central)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self.bar)
        column.addWidget(self.flicker, 1)
        self.setCentralWidget(central)

        for key, action in (
            (Qt.Key.Key_Space, self.toggle),
            (Qt.Key.Key_F11, self.toggle_fullscreen),
            (Qt.Key.Key_Escape, self.escape),
        ):
            QShortcut(QKeySequence(key), self, activated=action)

        self._update_range()

        self._last_status = time.perf_counter()
        timer = QTimer(self)
        timer.timeout.connect(self._update_status)
        timer.start(1000)
        self._update_status()
        self.freq_box.setFocus()
        self.freq_box.selectAll()

    def showEvent(self, event):
        super().showEvent(event)
        # Dragging the window to another monitor may change the refresh rate
        self.windowHandle().screenChanged.connect(
            self._update_range, Qt.ConnectionType.UniqueConnection)
        self._update_range()

    def _update_range(self, *_):
        refresh = self.screen().refreshRate()
        self.max_freq = refresh * MAX_FREQ_RATIO
        self.freq_box.setToolTip(f"{MIN_FREQ_HZ:g} – {self.max_freq:.1f} Hz")
        self._set_freq(self.freq_box.value())

    def _set_freq(self, value: float):
        clamped = min(max(value, MIN_FREQ_HZ), self.max_freq)
        self.flicker.freq = clamped
        if clamped != value:
            self.freq_box.setValue(clamped)

    def _set_wave(self, index: int):
        self.flicker.square = index == 1
        self.flicker.setFocus()

    def _apply_and_start(self):
        self.freq_box.interpretText()
        self.flicker.setFocus()  # so Space works as start/stop right away
        if not self.flicker.running:
            self.toggle()

    def toggle(self):
        if self.flicker.running:
            self.flicker.stop()
        else:
            self.freq_box.interpretText()
            self.flicker.start()
            self.flicker.setFocus()
        self.toggle_btn.setText("停止" if self.flicker.running else "開始")

    def toggle_fullscreen(self):
        going_full = not self.isFullScreen()
        self.bar.setVisible(not going_full)
        if going_full:
            self.showFullScreen()
        else:
            self.showNormal()

    def escape(self):
        if self.flicker.running:
            self.toggle()
        if self.isFullScreen():
            self.toggle_fullscreen()

    def _update_status(self):
        now = time.perf_counter()
        fps = self.flicker.frames / max(now - self._last_status, 1e-6)
        self.flicker.frames = 0
        self._last_status = now
        text = f"螢幕 {self.screen().refreshRate():.0f} Hz，可輸入 {MIN_FREQ_HZ:g}–{self.max_freq:.1f} Hz"
        if self.flicker.running:
            text += f"　|　閃爍 {self.flicker.freq:g} Hz，實際更新 {fps:.0f} 張/秒"
        self.status.setText(text)


def report_changes(window: MainWindow):
    """Print "<time> <1 if flickering else 0> <freq>" whenever that changes (for monitor.py)."""
    from pylsl import local_clock  # same clock as the EEG timestamps

    flicker, last = window.flicker, None

    def check(*_):
        nonlocal last
        state = (flicker.running, round(flicker.freq, 2))
        if state != last:
            last = state
            print(f"{local_clock():.6f} {int(state[0])} {state[1]}", flush=True)

    flicker.frameSwapped.connect(check)
    window.freq_box.valueChanged.connect(check)


def main():
    parser = argparse.ArgumentParser(description="SSVEP flicker window")
    parser.add_argument("--freq", type=float, default=10.0, help="Initial frequency in Hz (default: 10)")
    parser.add_argument("--geometry", type=int, nargs=4, metavar=("X", "Y", "W", "H"), help="Window position and size")
    parser.add_argument("--report", action="store_true", help=argparse.SUPPRESS)  # used by monitor.py
    args = parser.parse_args()

    fmt = QSurfaceFormat()
    fmt.setSwapInterval(1)  # vsync
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv[:1])
    window = MainWindow(args.freq)
    if args.geometry:
        window.setGeometry(*args.geometry)
    if args.report:
        report_changes(window)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
