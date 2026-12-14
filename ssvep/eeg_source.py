"""
EEG input for the SSVEP recorder: a real LSL headset, or a simulated one.

core.LSLReceiver is not used here because recording needs things it does not offer:
sample timestamps, every channel, no silent fallback to fake data, and no silent
fallback to another group's headset.
"""

import threading
import time
from collections import deque

import numpy as np
import pylsl

KEEP_S = 60.0  # how much recent data stays in memory (the file gets everything)
CYGNUS_LABELS = ["Fp1", "Fp2", "T7", "T8", "O1", "O2", "Fz", "Pz"]


class EEGSource:
    """Background thread that receives EEG, keeps the latest part, and saves it to CSV."""

    simulated = False

    def __init__(self):
        self.name = ""
        self.labels = []
        self.fs = 0.0
        self.connected = False
        self.message = "尚未連線"
        self.last_arrival = 0.0  # local_clock() when data last came in
        self._chunks = deque()   # (timestamps (n,), samples (n, channels))
        self._file = None
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def close(self):
        self._running = False
        self._thread.join(timeout=3)
        self.stop_recording()

    def _run(self):
        raise NotImplementedError

    def _add(self, t, x):
        with self._lock:
            self._chunks.append((t, x))
            while t[-1] - self._chunks[0][0][-1] > KEEP_S:
                self._chunks.popleft()
            self.last_arrival = pylsl.local_clock()
            if self._file:
                np.savetxt(self._file, np.column_stack([t, x]), delimiter=",",
                           fmt=["%.6f"] + ["%.3f"] * x.shape[1])

    def receiving(self) -> bool:
        return self.connected and pylsl.local_clock() - self.last_arrival < 2.0

    def get(self, since):
        """Data newer than `since`: (timestamps (n,), samples (channels, n))."""
        with self._lock:
            chunks = [c for c in self._chunks if c[0][-1] >= since]
        if not chunks:
            return np.empty(0), np.empty((len(self.labels), 0))
        t = np.concatenate([c[0] for c in chunks])
        x = np.concatenate([c[1] for c in chunks]).T
        return t[t >= since], x[:, t >= since]

    def start_recording(self, path):
        f = open(path, "w", encoding="utf-8", newline="")
        f.write(",".join(["time"] + self.labels) + "\n")
        with self._lock:
            self._file = f

    def stop_recording(self):
        with self._lock:
            if self._file:
                self._file.close()
                self._file = None


class LslSource(EEGSource):
    """Real headset. Keeps searching until exactly one stream matches `keyword`."""

    def __init__(self, keyword: str):
        super().__init__()
        self.keyword = keyword

    def _run(self):
        while self._running:
            try:
                stream = self._find()
                if stream:
                    self._receive(stream)
            except Exception as e:
                self.message = f"連線錯誤：{e}"
                time.sleep(1.0)
            self.connected = False

    def _find(self):
        streams = [s for s in pylsl.resolve_streams(1.5) if s.nominal_srate() > 0]
        matches = [s for s in streams if self.keyword.lower() in s.name().lower()]
        if len(matches) == 1:
            return matches[0]
        seen = "、".join(s.name() for s in matches or streams)
        if matches:
            self.message = f"有多個串流符合「{self.keyword}」：{seen}\n請用 --stream 指定其中一個"
        elif streams:
            self.message = f"找不到「{self.keyword}」，目前有：{seen}\n請用 --stream 指定"
        else:
            self.message = "搜尋腦波帽中…（請確認 Cygnus 已連線並開始串流）"
        return None

    def _receive(self, stream):
        # proc_ALL: convert timestamps to this PC's clock, so they line up with the events
        inlet = pylsl.StreamInlet(stream, processing_flags=pylsl.proc_ALL)
        info = inlet.info(timeout=5.0)
        labels, channel = [], info.desc().child("channels").child("channel")
        for i in range(info.channel_count()):
            fallback = CYGNUS_LABELS[i] if i < len(CYGNUS_LABELS) else f"ch{i}"
            labels.append(channel.child_value("label") or fallback)
            channel = channel.next_sibling()
        self.labels, self.fs, self.name = labels, info.nominal_srate(), info.name()

        offset = None
        while self._running:
            data, t = inlet.pull_chunk(timeout=0.1)
            if not len(t):
                continue
            t = np.asarray(t, dtype=float)
            if offset is None:
                # If the device stamps its data with some unrelated clock, shift to ours
                lag = pylsl.local_clock() - t[-1]
                offset = lag if abs(lag) > 1.0 else 0.0
            self._add(t + offset, np.asarray(data, dtype=float))
            self.connected = True
            self.message = f"已連線 {self.name}（{self.fs:g} Hz）"
        inlet.close_stream()


class SimulatedSource(EEGSource):
    """
    Fake headset for testing without hardware. Responds to the on-screen flicker, most
    strongly around 12 Hz, on top of a strong natural 10 Hz alpha rhythm and blinks.
    """

    simulated = True
    BEST_HZ = 12.0

    def __init__(self, current_flicker, eyes_closed=None):
        """
        :param current_flicker: function returning the frequency being looked at, or None.
        :param eyes_closed: optional function returning True while the eyes are closed:
            alpha then grows strongly, the flicker response disappears, and closing or
            opening the eyes makes a blink-like artifact. None = original behaviour.
        """
        super().__init__()
        self.current_flicker = current_flicker
        self.eyes_closed = eyes_closed

    def _run(self):
        rng = np.random.default_rng()
        self.name, self.labels, self.fs = "模擬訊號", list(CYGNUS_LABELS), 1000.0
        self.connected = True
        self.message = "模擬訊號（不是真的腦波）"
        visual = np.array([0.0, 0.0, 0.1, 0.1, 1.0, 1.0, 0.1, 0.6])  # strength per channel
        frontal = np.array([1.0, 0.95, 0.1, 0.1, 0.03, 0.03, 0.3, 0.05])
        slow = np.zeros(8)
        last, next_blink = pylsl.local_clock(), pylsl.local_clock() + 2
        was_closed = False
        while self._running:
            time.sleep(0.02)
            count = int((pylsl.local_clock() - last) * self.fs)
            if count < 1:
                continue
            t = last + np.arange(1, count + 1) / self.fs
            last = t[-1]
            noise = rng.normal(0, 4, (count, 8))
            drift = slow + np.cumsum(rng.normal(0, 0.8, (count, 8)), axis=0)
            slow = drift[-1] * 0.98
            alpha_gain, closed = 1.0, False
            if self.eyes_closed is not None:
                closed = bool(self.eyes_closed())
                alpha_gain = 3.0 if closed else 0.3
                if closed != was_closed:  # eyelid movement looks like a blink on Fp1/Fp2
                    next_blink = t[0] + 0.1
                    was_closed = closed
            alpha = alpha_gain * 8 * (1 + 0.5 * np.sin(2 * np.pi * 0.2 * t)) * np.sin(2 * np.pi * 10 * t)
            freq = None if closed else self.current_flicker()
            ssvep = np.zeros(count)
            if freq:
                amplitude = 1 + 4 * np.exp(-((freq - self.BEST_HZ) / 1.5) ** 2)
                ssvep = amplitude * np.sin(2 * np.pi * freq * t)
            blink = 150 * np.exp(-0.5 * ((t - next_blink) / 0.06) ** 2)
            if t[-1] > next_blink + 0.5:
                next_blink += rng.uniform(2, 6)
            x = (200000 + noise + drift + np.outer(alpha + ssvep, visual)
                 + np.outer(blink, frontal))
            self._add(t, x)
