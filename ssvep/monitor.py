"""
Live SSVEP energy chart: a flicker window plus a chart of every EEG channel.

Usage:
    python ssvep/monitor.py                   # real headset (stream name contains 083703)
    python ssvep/monitor.py --stream 083703   # a different headset
    python ssvep/monitor.py --simulate        # no hardware, fake EEG for trying it out

The flicker window is flicker.py (type a frequency, Enter; Space = start/stop). It runs
as a separate process, so that drawing the chart can never make the flicker stutter.
The chart window shows, for each channel, the energy at that frequency:

    live           the last few seconds
    no flicker     average over all the time the screen was not flickering
    flicker        average over all the time it flickered at the current frequency

Energy = power within +-0.5 Hz of the flicker frequency, in uV^2.

"Record" saves to ssvep/recordings/<date>_<time>/ :
    eeg.csv       raw EEG of every channel (unfiltered)
    events.csv    when the flicker was switched on / off (same clock as eeg.csv)
    power.csv     the live energy of each channel, 4 times a second
    session.json  settings
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from pylsl import local_clock
from PySide6.QtCore import QPointF, QProcess, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QApplication, QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)
from scipy.signal import detrend

from eeg_source import LslSource, SimulatedSource

FLICKER_SCRIPT = Path(__file__).resolve().parent / "flicker.py"
RECORDINGS_DIR = Path(__file__).resolve().parent / "recordings"
UPDATE_MS = 250
BAND_HALF_WIDTH_HZ = 0.5    # energy is measured within freq +- this
FFT_STEP_HZ = 0.125         # spacing of the points on the spectrum curve
MIN_HZ, MAX_HZ = 2.0, 40.0  # range of the frequency axis
SETTLE_S = 0.5              # brain response build-up time after the flicker changes

INK, MUTED, GRID = QColor("#191919"), QColor("#666666"), QColor("#e4e4e4")
LIVE, OFF, ON = QColor("#f47230"), QColor("#8c8c8c"), QColor("#257de0")
TARGET_BAND = QColor(37, 125, 224, 40)


def spectrum(x, fs):
    """Power spectral density of each channel: frequencies (f,), PSD (channels, f) in uV^2/Hz."""
    taper = np.hanning(x.shape[1])
    n_fft = int(fs / FFT_STEP_HZ)
    power = np.abs(np.fft.rfft(detrend(x, axis=1) * taper, n_fft, axis=1)) ** 2
    return np.fft.rfftfreq(n_fft, 1 / fs), 2 * power / (fs * np.sum(taper ** 2))


def band_energy(freqs, psd, target):
    """Energy of each channel within target +- BAND_HALF_WIDTH_HZ, in uV^2."""
    inside = np.abs(freqs - target) <= BAND_HALF_WIDTH_HZ
    return psd[:, inside].sum(axis=1) * (freqs[1] - freqs[0])


class Average:
    """Running mean of spectra."""

    def __init__(self):
        self.total, self.count = 0.0, 0

    def add(self, psd):
        self.total, self.count = self.total + psd, self.count + 1

    def mean(self):
        return self.total / self.count if self.count else None


def _number(v):
    return f"{v:,.0f}" if v >= 100 else f"{v:.2f}"


class SpectrumChart(QWidget):
    """
    One small spectrum per channel.
    """

    COLUMNS = 2

    def __init__(self):
        super().__init__()
        self.labels, self.freqs = [], None
        self.target = 0.0
        self.live = self.off = self.on = None   # PSD arrays (channels, f)

    def set_data(self, labels, freqs, target, live, off, on):
        self.labels, self.freqs, self.target = labels, freqs, target
        self.live, self.off, self.on = live, off, on

        self.x_max = max(MAX_HZ, target * 1.2)
        self.visible_freqs = (freqs >= MIN_HZ) & (freqs <= self.x_max)
        self.curves = [(to_db(psd[:, self.visible_freqs]), color, width) for psd, color, width in (
            (off, OFF, 2), (live, LIVE, 1), (on, ON, 2)) if psd is not None]
        # Same scale on every channel, so they can be compared
        low = np.floor(min(np.percentile(c, 1) for c, _, _ in self.curves) / 10) * 10
        high = np.ceil(max(c.max() for c, _, _ in self.curves) / 10) * 10
        self.y_range = low, max(high, low + 20)

        self.update()

    def _cell(self, i):
        rows = -(-len(self.labels) // self.COLUMNS)
        w, h = self.width() // self.COLUMNS, self.height() // rows
        return QRectF((i % self.COLUMNS) * w, (i // self.COLUMNS) * h, w, h)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), Qt.GlobalColor.white)
        if self.live is None:
            p.setPen(MUTED)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "等待腦波訊號…")
            return
        for i in range(len(self.labels)):
            self._draw_channel(p, i, self._cell(i), self.freqs[self.visible_freqs], self.curves,
                               self.x_max, *self.y_range)

    def _draw_channel(self, p, i, cell, freqs, curves, x_max, y_min, y_max):
        plot = cell.adjusted(42, 46, -14, -20)
        if plot.width() < 20 or plot.height() < 20:
            return

        def px(f):
            return plot.left() + (f - MIN_HZ) / (x_max - MIN_HZ) * plot.width()

        def py(db):
            return plot.bottom() - (db - y_min) / (y_max - y_min) * plot.height()

        # Heading: channel name and energies at the flicker frequency
        left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        p.setPen(INK)
        p.setFont(self._font(13, bold=True))
        p.drawText(QRectF(cell.left() + 8, cell.top() + 4, 60, 20), left, self.labels[i])

        def energy(psd):
            return None if psd is None else band_energy(self.freqs, psd[i:i + 1], self.target)[0]

        live, off, on = energy(self.live), energy(self.off), energy(self.on)
        text = f"即時 {_number(live)} µV²"
        p.setFont(self._font(13, bold=True))
        p.drawText(QRectF(plot.left() + 14, cell.top() + 4, plot.width(), 20), left, text)
        compare = (f"無閃爍 {_number(off) if off is not None else '—'}　"
                   f"閃爍 {_number(on) if on is not None else '—'}")
        if off and on:
            compare += f"　差 {10 * np.log10(on / off):+.1f} dB"
        p.setPen(MUTED)
        p.setFont(self._font(11))
        p.drawText(QRectF(plot.left() + 14, cell.top() + 23, plot.width(), 18), left, compare)

        # Grid and axis labels
        p.setFont(self._font(10))
        step = 10 if y_max - y_min <= 40 else 20
        for db in np.arange(y_min, y_max + 1, step):
            p.setPen(QPen(GRID, 1))
            p.drawLine(QPointF(plot.left(), py(db)), QPointF(plot.right(), py(db)))
            p.setPen(MUTED)
            p.drawText(QRectF(cell.left(), py(db) - 8, plot.left() - cell.left() - 5, 16),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{db:.0f}")
        for f in np.arange(5, x_max + 0.1, 5 if x_max <= 45 else 10):
            p.drawText(QRectF(px(f) - 15, plot.bottom() + 2, 30, 14), Qt.AlignmentFlag.AlignCenter, f"{f:.0f}")

        # Flicker frequency, then the curves
        p.save()
        p.setClipRect(plot)
        p.fillRect(QRectF(px(self.target - BAND_HALF_WIDTH_HZ), plot.top(),
                          px(self.target + BAND_HALF_WIDTH_HZ) - px(self.target - BAND_HALF_WIDTH_HZ),
                          plot.height()), TARGET_BAND)
        for db, color, width in curves:
            p.setPen(QPen(color, width))
            p.drawPolyline(QPolygonF([QPointF(px(f), py(v)) for f, v in zip(freqs, db[i])]))
        p.restore()

    def _font(self, pixels, bold=False):
        font = QFont(self.font())
        font.setPixelSize(pixels)
        font.setBold(bold)
        return font


def to_db(psd):
    return 10 * np.log10(np.maximum(psd, 1e-6))


class MonitorWindow(QWidget):
    def __init__(self, args, flicker_geometry):
        super().__init__()
        self.args, self.flicker_geometry = args, flicker_geometry
        self.setWindowTitle("SSVEP 即時能量" + ("【模擬訊號】" if args.simulate else ""))
        self.setStyleSheet("background: white; color: #191919;")

        self.flicker_state = (False, args.freq)   # (flickering, frequency)
        self.changed_at = local_clock()
        if args.simulate:
            self.source = SimulatedSource(lambda: self.flicker_state[1] if self.flicker_state[0] else None)
        else:
            self.source = LslSource(args.stream)

        self.window_box = QComboBox()
        for seconds in (1, 2, 4):
            self.window_box.addItem(f"{seconds} 秒", seconds)
        self.window_box.setCurrentIndex(1)
        self.window_box.setToolTip("每次計算用最近幾秒的資料。越長越準，但反應越慢")
        self.window_box.currentIndexChanged.connect(lambda: self.clear_averages())
        clear_btn = QPushButton("清除平均", clicked=lambda: self.clear_averages())
        self.flicker_btn = QPushButton("開啟閃爍視窗", clicked=lambda: self.open_flicker())
        self.record_btn = QPushButton("開始錄製", clicked=lambda: self.toggle_recording())

        self.status = QLabel(wordWrap=True)
        self.state = QLabel()
        legend = QLabel(
            f"<span style='color:{LIVE.name()}'>━</span> 即時　"
            f"<span style='color:{OFF.name()}'>━</span> 無閃爍平均　"
            f"<span style='color:{ON.name()}'>━</span> 閃爍平均　"
            "<span style='color:#b9d5f7'>█</span> 閃爍頻率　"
            "｜ 橫軸 Hz，縱軸 dB (µV²/Hz)")
        legend.setStyleSheet("color: #666666;")

        self.chart = SpectrumChart()
        top = QHBoxLayout()
        top.addWidget(self.status, 1)
        for widget in (QLabel("分析長度"), self.window_box, clear_btn, self.flicker_btn, self.record_btn):
            top.addWidget(widget)
        column = QVBoxLayout(self)
        column.addLayout(top)
        column.addWidget(self.state)
        column.addWidget(legend)
        column.addWidget(self.chart, 1)

        self.folder = None      # set while recording
        self.files = []
        self.clear_averages()

        self.flicker_process = QProcess(self)
        self.flicker_process.readyReadStandardOutput.connect(self._read_flicker)
        self.flicker_process.finished.connect(lambda *_: self._flicker_closed())
        self.flicker_process.setProcessChannelMode(QProcess.ProcessChannelMode.ForwardedErrorChannel)
        self.open_flicker()

        self.source.start()
        timer = QTimer(self)
        timer.timeout.connect(self._update)
        timer.start(UPDATE_MS)

    # ---------------------------------------------------------------- live chart

    def clear_averages(self):
        self.average_off = Average()
        self.average_on = {}      # flicker frequency -> Average

    def open_flicker(self):
        self.flicker_btn.hide()
        self.flicker_process.start(sys.executable, [
            str(FLICKER_SCRIPT), "--report", "--freq", str(self.flicker_state[1]),
            "--geometry", *map(str, self.flicker_geometry)])

    def _read_flicker(self):
        while self.flicker_process.canReadLine():
            time, running, freq = bytes(self.flicker_process.readLine()).split()
            self._set_flicker_state(float(time), running == b"1", float(freq))

    def _flicker_closed(self):
        self._set_flicker_state(local_clock(), False, self.flicker_state[1])
        self.flicker_btn.show()

    def _set_flicker_state(self, time, running, freq):
        if running or self.flicker_state[0]:  # a new frequency while stopped changes nothing on screen
            self.changed_at = time
            self._log_event(time, running, freq)
        self.flicker_state = (running, freq)

    def _log_event(self, now, running, freq):
        if self.folder:
            self.events.writerow([f"{now:.6f}", "flicker_on" if running else "flicker_off", f"{freq:g}"])
            self.files[0].flush()

    def _update(self):
        running, freq = self.flicker_state
        window_s = self.window_box.currentData()

        receiving = self.source.receiving()
        message = self.source.message
        if self.source.connected and not receiving:
            message = "連線中斷：沒有收到資料"
        self.status.setText(("🟢 " if receiving else "🔴 ") + message)
        self.record_btn.setEnabled(receiving or self.folder is not None)

        # Right after a change, the analysis window still holds data from before it
        settled = local_clock() - self.changed_at >= window_s + SETTLE_S
        text = f"● 閃爍中 {freq:g} Hz" if running else f"○ 沒有閃爍（顯示 {freq:g} Hz 的能量）"
        self.state.setText(text + ("" if settled else "　剛切換，稍等幾秒才會計入平均"))

        if not receiving:
            return
        channels = [i for i, name in enumerate(self.source.labels)
                    if not name.lower().startswith(("gyro", "acc"))]
        size = int(window_s * self.source.fs)
        _, x = self.source.get(local_clock() - window_s - 2.0)
        if x.shape[1] < size:
            return
        freqs, psd = spectrum(x[channels][:, -size:], self.source.fs)

        if settled:
            average = self.average_on.setdefault(freq, Average()) if running else self.average_off
            average.add(psd)

        self.chart.set_data(
            labels=[self.source.labels[i] for i in channels], freqs=freqs, target=freq, live=psd,
            off=self.average_off.mean(),
            on=self.average_on[freq].mean() if freq in self.average_on else None)

        if self.folder:
            energy = band_energy(freqs, psd, freq)
            self.power.writerow([f"{local_clock():.3f}", int(running), f"{freq:g}", int(settled)]
                                + [f"{v:.4f}" for v in energy])
            self.files[1].flush()

    # ---------------------------------------------------------------- recording

    def toggle_recording(self):
        if self.folder:
            self.stop_recording()
            return
        eeg = [name for name in self.source.labels if not name.lower().startswith(("gyro", "acc"))]
        folder = RECORDINGS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
        folder.mkdir(parents=True)
        (folder / "session.json").write_text(json.dumps({
            "started": datetime.now().isoformat(timespec="seconds"),
            "simulated": self.source.simulated,
            "stream": self.source.name,
            "sample_rate": self.source.fs,
            "channels": self.source.labels,
            "power_window_s": self.window_box.currentData(),
            "power_band_hz": f"flicker frequency +- {BAND_HALF_WIDTH_HZ}",
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        events = open(folder / "events.csv", "w", newline="", encoding="utf-8")
        power = open(folder / "power.csv", "w", newline="", encoding="utf-8")
        self.files = [events, power]
        self.events, self.power = csv.writer(events), csv.writer(power)
        self.events.writerow(["time", "event", "freq_hz"])
        self.power.writerow(["time", "flickering", "freq_hz", "settled"] + eeg)
        self.source.start_recording(folder / "eeg.csv")
        self.folder = folder
        self._log_event(local_clock(), *self.flicker_state)
        self.record_btn.setText("● 停止錄製")
        self.window_box.setEnabled(False)  # power.csv must use one window length throughout

    def stop_recording(self):
        self.source.stop_recording()
        for f in self.files:
            f.close()
        print(f"已存檔：{self.folder}")
        self.record_btn.setToolTip(f"上一次存檔：{self.folder}")
        self.folder, self.files = None, []
        self.record_btn.setText("開始錄製")
        self.window_box.setEnabled(True)

    def closeEvent(self, event):
        if self.folder:
            self.stop_recording()
        self.source.close()
        self.flicker_process.finished.disconnect()
        self.flicker_process.kill()
        self.flicker_process.waitForFinished(2000)
        super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description="Live SSVEP energy of every EEG channel")
    parser.add_argument("--freq", type=float, default=10.0, help="Initial flicker frequency in Hz (default: 10)")
    parser.add_argument("--stream", default="083703", help="LSL stream name keyword (default: 083703 = our headset)")
    parser.add_argument("--simulate", action="store_true", help="Use fake EEG (no hardware needed)")
    args = parser.parse_args()

    app = QApplication(sys.argv[:1])
    # Flicker on the left half of the screen, chart on the right half
    area = QGuiApplication.primaryScreen().availableGeometry()
    half, height = area.width() // 2, area.height() - 40  # 40: title bar
    monitor = MonitorWindow(args, (area.x(), area.y() + 32, half, height))
    monitor.setGeometry(area.x() + half, area.y() + 32, half, height)
    monitor.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
