"""
Reading and writing calibration recordings (alpha/record.py).

A recording folder holds:
    eeg.csv       time + every channel, one row per sample (written by bci_car/eeg_source.py)
    events.csv    time,event,label,trial   event = start | end; a segment lasts until the next row
    session.json  settings and the stream name
"""

import csv
import json
from pathlib import Path

import numpy as np


def load_eeg(path: Path):
    """Returns channel labels, timestamps (n,), samples (channels, n)."""
    text = Path(path).read_text(encoding="utf-8")
    lines = text[:text.rindex("\n")].split("\n")  # drops a half-written last row after a crash
    data = np.loadtxt(lines[1:], delimiter=",", ndmin=2)
    return lines[0].strip().split(",")[1:], data[:, 0], data[:, 1:].T


def load_segments(path: Path) -> list[dict]:
    """Segments as dicts: label, trial, start, end (only segments that were finished)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    segments = []
    for row, nxt in zip(rows, rows[1:]):
        if row["event"] == "start":
            segments.append({"label": row["label"], "trial": int(row["trial"]),
                             "start": float(row["time"]), "end": float(nxt["time"])})
    return segments


# Recording settings (sample rate, stream name, ...); {} if there is no session.json
def load_session(folder: Path) -> dict:
    path = Path(folder) / "session.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# Newest recording folder (folder names are date_time, so the last one sorted)
def latest_recording(folder: Path) -> Path | None:
    runs = sorted(p for p in Path(folder).glob("*") if (p / "eeg.csv").exists())
    return runs[-1] if runs else None


class EventWriter:
    """Appends start/end rows to events.csv, flushing every row so a crash keeps them."""

    def __init__(self, path: Path):
        self._file = open(path, "w", newline="", encoding="utf-8")
        self._csv = csv.writer(self._file)
        self._csv.writerow(["time", "event", "label", "trial"])

    def write(self, t: float, event: str, label: str = "", trial: int = -1):
        self._csv.writerow([f"{t:.6f}", event, label, trial])
        self._file.flush()

    def close(self):
        self._file.close()
