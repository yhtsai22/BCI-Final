"""
SSVEP driving display: three flickering boxes (FORWARD top, LEFT, RIGHT) around a grey
centre with a + where the eyes can rest.

Usage (starter_car_eeg.py starts it automatically):
    python ssvep/drive_display.py --freqs 15 14 16          # forward left right (Hz)
    python ssvep/drive_display.py --freqs 15 14 16 --contrast 0.7 --fullscreen

Keys: F11 = fullscreen, Esc = leave fullscreen.
Reads commands from stdin ('0' stop, '1' forward, '3' left, '4' right, 'quit') and draws a
green frame around the box that is currently driving the car.

How it works: ONE OpenGL widget draws all three boxes in the same frame, locked to the
monitor refresh (vsync). Brightness is a cosine of the elapsed time, so every box stays at
its exact frequency even if a frame is dropped. Sine flicker with reduced contrast is much
less tiring than black/white flashing.

WARNING: flickering light can trigger seizures in people with photosensitive epilepsy.
"""

import argparse
import math
import sys
import threading
import time

from PySide6.QtCore import QObject, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QKeySequence, QPainter, QPen, QShortcut, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QApplication

GL_COLOR_BUFFER_BIT = 0x4000
GL_SCISSOR_TEST = 0x0C11
TARGETS = ("forward", "left", "right")
ARROWS = {"forward": "↑ 前進", "left": "← 左轉", "right": "右轉 →"}
TARGET_OF_COMMAND = {"1": "forward", "3": "left", "4": "right"}
BACKGROUND = 0.12   # dark grey around the boxes
MEAN_LEVEL = 0.5    # average box brightness (same while idle, so no flash on start/stop)


class DriveStimulus(QOpenGLWidget):
    """Draws the three boxes. `active` = green frame, `cue` = yellow frame + `message` text."""

    def __init__(self, freqs: dict, contrast: float = 0.7):
        super().__init__()
        self.freqs = dict(freqs)
        self.contrast = max(0.05, min(1.0, contrast))
        self.running = True
        self.active = None
        self.cue = None
        self.message = ""
        self.t0 = time.perf_counter()
        self.frames = 0
        self.frameSwapped.connect(self.update)

    def box_rects(self) -> dict:
        w, h = self.width(), self.height()
        s = min(w * 0.27, h * 0.36)
        m = min(w, h) * 0.04
        cx, cy = w / 2, h / 2 + s * 0.25
        return {
            "forward": QRectF(cx - s / 2, m, s, s),
            "left": QRectF(m, cy - s / 2, s, s),
            "right": QRectF(w - m - s, cy - s / 2, s, s),
        }

    def level(self, target: str, now: float) -> float:
        if not self.running:
            return MEAN_LEVEL
        phase = 2 * math.pi * self.freqs[target] * (now - self.t0)
        return MEAN_LEVEL * (1 + self.contrast * math.cos(phase))

    def paintGL(self):
        now = time.perf_counter()
        self.frames += 1
        rects = self.box_rects()
        ratio = self.devicePixelRatioF()
        h_px = self.height() * ratio

        painter = QPainter(self)
        painter.beginNativePainting()
        gl = self.context().functions()
        gl.glDisable(GL_SCISSOR_TEST)
        gl.glClearColor(BACKGROUND, BACKGROUND, BACKGROUND, 1.0)
        gl.glClear(GL_COLOR_BUFFER_BIT)
        gl.glEnable(GL_SCISSOR_TEST)
        for target, r in rects.items():
            v = self.level(target, now)
            # OpenGL counts pixels from the bottom-left, Qt from the top-left
            gl.glScissor(int(r.x() * ratio), int(h_px - (r.y() + r.height()) * ratio),
                         int(r.width() * ratio), int(r.height() * ratio))
            gl.glClearColor(v, v, v, 1.0)
            gl.glClear(GL_COLOR_BUFFER_BIT)
        gl.glDisable(GL_SCISSOR_TEST)
        painter.endNativePainting()

        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        unit = min(self.width(), self.height())
        for target, r in rects.items():
            color = None
            if target == self.active:
                color = QColor("#2ecc71")
            elif target == self.cue:
                color = QColor("#f1c40f")
            if color is not None:
                pen = QPen(color, max(6, unit * 0.012))
                painter.setPen(pen)
                painter.drawRect(r.adjusted(-pen.widthF(), -pen.widthF(), pen.widthF(), pen.widthF()))
            painter.setPen(QColor("#bbbbbb"))
            painter.setFont(QFont("", max(10, int(unit * 0.028))))
            label = QRectF(r.x(), r.y() + r.height() + 4, r.width(), unit * 0.05)
            painter.drawText(label, Qt.AlignmentFlag.AlignCenter, f"{ARROWS[target]}  {self.freqs[target]:g} Hz")

        # fixation cross in the centre: where the eyes rest
        cx, cy = self.width() / 2, rects["left"].center().y()
        arm = unit * 0.025
        painter.setPen(QPen(QColor("#dddddd"), max(2, unit * 0.004)))
        painter.drawLine(int(cx - arm), int(cy), int(cx + arm), int(cy))
        painter.drawLine(int(cx), int(cy - arm), int(cx), int(cy + arm))
        if self.message:
            painter.setPen(QColor("#ffffff"))
            painter.setFont(QFont("", max(14, int(unit * 0.045)), QFont.Weight.Bold))
            painter.drawText(QRectF(0, cy + arm * 2, self.width(), self.height() - cy - arm * 2),
                             Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, self.message)
        painter.end()


def install_window_keys(widget):
    def toggle_full():
        widget.showNormal() if widget.isFullScreen() else widget.showFullScreen()
    QShortcut(QKeySequence(Qt.Key.Key_F11), widget, activated=toggle_full)
    QShortcut(QKeySequence(Qt.Key.Key_Escape), widget, activated=widget.showNormal)


def enable_vsync():
    fmt = QSurfaceFormat()
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)


class _StdinReader(QObject):
    line = Signal(str)

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        for text in sys.stdin:
            self.line.emit(text.strip())
        self.line.emit("quit")  # parent closed the pipe


def main():
    parser = argparse.ArgumentParser(description="SSVEP three-box driving display")
    parser.add_argument("--freqs", type=float, nargs=3, required=True, metavar=("FORWARD", "LEFT", "RIGHT"))
    parser.add_argument("--contrast", type=float, default=0.7, help="0-1, lower = less tiring (default 0.7)")
    parser.add_argument("--fullscreen", action="store_true")
    args = parser.parse_args()

    enable_vsync()
    app = QApplication(sys.argv[:1])
    widget = DriveStimulus(dict(zip(TARGETS, args.freqs)), args.contrast)
    widget.setWindowTitle("SSVEP 駕駛畫面")
    widget.resize(1200, 750)
    install_window_keys(widget)

    reader = _StdinReader()

    def on_line(text):
        if text == "quit":
            app.quit()
        else:
            widget.active = TARGET_OF_COMMAND.get(text)
    reader.line.connect(on_line)
    if not sys.stdin.isatty():
        reader.start()

    widget.showFullScreen() if args.fullscreen else widget.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
