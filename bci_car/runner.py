"""
Main loop shared by starter_car.py (hybrid) and starter_car_eeg.py (pure EEG).

It opens the car and the EEG stream, then every UPDATE_S calls the controller's
step(buffer, sample_rate, now) -> (command, status text) and sends the command.

--replay <recording folder> feeds a recording made by alpha/record.py or
ssvep/calibrate_drive.py through the controller instead of a live stream, as fast as the
computer can, and at the end prints what the car would have done during each cued period.
That lets you test and tune the controllers without the headset.
"""

import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from core import CarController, LSLReceiver
from bci_car.recording import load_eeg, load_segments, load_session

UPDATE_S = 0.2
STALE_S = 2.0  # no new EEG for this long -> STOP
STOP_RESEND_S = 1.0  # keep re-sending STOP this long after the car stops: a STOP lost over
                     # Bluetooth would otherwise never be repeated (identical commands are skipped)
COMMAND_NAMES = {'0': 'STOP', '1': 'FORWARD', '2': 'BACKWARD', '3': 'LEFT', '4': 'RIGHT'}


def add_common_args(parser: argparse.ArgumentParser):
    parser.add_argument("--port", type=str, default=None, help="Car serial port (e.g., COM13)")
    # Several groups' Cygnus headsets stream on the same network, so lock onto ours
    # (device STEEG_DG083703 -> stream "Cygnus-083703-RawEEG") instead of the first one found.
    parser.add_argument("--stream", type=str, default="083703",
                        help="LSL stream name keyword (default: 083703 = our headset)")
    parser.add_argument("--slow-steps", type=int, default=3,
                        help="SPEED_DOWN ('6') steps sent at startup to slow the car (default: 3, 0 = keep speed)")
    parser.add_argument("--mock-car", action="store_true", help="Simulated car (no car hardware)")
    parser.add_argument("--mock-eeg", action="store_true", help="Synthetic EEG (no headset)")
    parser.add_argument("--replay", type=Path, default=None, metavar="FOLDER",
                        help="Run on a recording folder instead of live EEG (implies --mock-car)")


class ReplayReceiver:
    """Looks like LSLReceiver, but plays back a recording; advance() moves time forward."""

    mock = False
    replay = True

    def __init__(self, folder: Path, channel_indices, buffer_seconds: float):
        self.folder = Path(folder)
        session = load_session(self.folder)
        labels, self.t, x = load_eeg(self.folder / "eeg.csv")
        self.sample_rate = int(round(session.get("fs") or 1 / np.median(np.diff(self.t))))
        self.stream_name = session.get("stream", "")
        rows = [x[i] if i < x.shape[0] else np.zeros(x.shape[1]) for i in channel_indices]
        self.x = np.array(rows, dtype=np.float32)
        self.buffer_size = int(buffer_seconds * self.sample_rate)
        self.segments = load_segments(self.folder / "events.csv")
        start = self.segments[0]["start"] if self.segments else self.t[0]
        self.now = max(start, self.t[0] + buffer_seconds)
        self.end = self.segments[-1]["end"] if self.segments else self.t[-1]
        self.samples_collected = 0
        self._update_count()

    def _update_count(self):
        self.samples_collected = int(np.searchsorted(self.t, self.now))

    def advance(self, dt: float) -> bool:
        self.now += dt
        self._update_count()
        return self.now <= min(self.end, self.t[-1])

    def is_ready(self) -> bool:
        return self.samples_collected >= self.buffer_size

    def get_buffer(self) -> np.ndarray:
        i = self.samples_collected
        return self.x[:, max(0, i - self.buffer_size):i].copy()

    def truth(self) -> str:
        for seg in self.segments:
            if seg["start"] <= self.now < seg["end"]:
                return seg["label"]
        return "-"

    def close(self):
        pass


def open_receiver(args, channel_indices, buffer_s: float):
    """LSLReceiver (live or mock) or ReplayReceiver. None if our headset is not found."""
    if args.replay:
        receiver = ReplayReceiver(args.replay, channel_indices, buffer_s)
        print(f"[REPLAY] {args.replay}  ({receiver.sample_rate} Hz, stream '{receiver.stream_name}')")
        return receiver
    receiver = LSLReceiver(
        stream_name=args.stream,
        channel_count=len(channel_indices),
        channel_indices=channel_indices,
        sample_rate=1000,
        buffer_seconds=buffer_s,
        mock=args.mock_eeg,
    )
    receiver.stream_name = None  # mock: no name to check calibrations against
    if not receiver.mock:
        receiver.stream_name = receiver.inlet.info(timeout=5.0).name()
        # LSLReceiver falls back to ANY headset on the network if ours is missing, which
        # would let another group drive the car, so refuse to continue in that case.
        if args.stream.lower() not in receiver.stream_name.lower():
            print(f"\n[FAIL] Headset '{args.stream}' not found; '{receiver.stream_name}' belongs to "
                  "another headset. Stopping.")
            print("[HINT] Start streaming in Cygnus, or pick your headset, e.g. --stream 083703")
            receiver.close()
            return None
    print(f"\n[INFO] Waiting for data buffer to fill ({buffer_s}s)...")
    while not receiver.is_ready():
        time.sleep(0.2)
    return receiver


def open_car(args) -> CarController:
    car = CarController(port=args.port, mock=args.mock_car or args.replay is not None)
    # Slow the car down: each '6' lowers the firmware's linear speed by one step.
    # force=True bypasses the duplicate-command filter; 0.2s gap matches manual_test.py.
    if args.slow_steps > 0 and not args.replay:
        print(f"[INFO] Lowering car speed by {args.slow_steps} step(s)...")
        for _ in range(args.slow_steps):
            car.send_command('6', force=True)
            time.sleep(0.2)
        car.send_command('0', force=True)
    return car


def run(car, receiver, step, on_command=None, wake_at=None):
    """
    Main loop. step(buffer, sample_rate, now) -> (command, status_text).
    on_command(command) is called after each send (e.g. to update the stimulus window).
    wake_at() -> monotonic time the current command should end (e.g. a timed burst); the loop
    wakes up then instead of at the next UPDATE_S tick, so bursts keep their exact length.
    """
    if getattr(receiver, "replay", False):
        return _run_replay(receiver, step)

    print("[OK] System ready! Streaming EEG data...  (Ctrl+C to stop)\n")
    last_count, last_new = receiver.samples_collected, time.monotonic()
    last_command, changed_at = None, time.monotonic()
    try:
        while True:
            now = time.monotonic()
            if receiver.samples_collected != last_count:
                last_count, last_new = receiver.samples_collected, now
            if now - last_new > STALE_S:
                command, status = '0', f"NO EEG DATA for {now - last_new:.0f}s"
            else:
                command, status = step(receiver.get_buffer(), receiver.sample_rate, now)
            print(f"\r[{time.strftime('%H:%M:%S')}] {status} | Command: '{command}' "
                  f"({COMMAND_NAMES.get(command, command)})   ", end="", flush=True)
            if command != last_command:
                last_command, changed_at = command, now
            car.send_command(command, force=command == '0' and now - changed_at <= STOP_RESEND_S)
            if on_command:
                on_command(command)
            next_t = now + UPDATE_S
            if wake_at is not None:
                end = wake_at()
                if time.monotonic() < end < next_t:
                    next_t = end
            time.sleep(max(0.0, next_t - time.monotonic()))
    except KeyboardInterrupt:
        print("\n\n[INFO] Interrupted by user. Safely shutting down...")
    finally:
        car.stop()
        car.close()
        receiver.close()
        print("[INFO] Program terminated successfully.")


def _run_replay(receiver: ReplayReceiver, step):
    """Run the controller over the whole recording and summarize command vs cue."""
    counts = defaultdict(Counter)
    last = None
    while receiver.advance(UPDATE_S):
        command, status = step(receiver.get_buffer(), receiver.sample_rate, receiver.now)
        truth = receiver.truth()
        counts[truth][command] += 1
        if command != last:
            t = receiver.now - receiver.segments[0]["start"] if receiver.segments else receiver.now
            print(f"  t={t:7.1f}s  cue={truth:<8} -> {COMMAND_NAMES.get(command, command):<8} | {status}")
            last = command
    print("\nShare of time per command, for each cued period:")
    commands = sorted({c for cnt in counts.values() for c in cnt})
    print(f"  {'cue':<10}" + "".join(f"{COMMAND_NAMES.get(c, c):>10}" for c in commands))
    for truth in sorted(counts):
        total = sum(counts[truth].values())
        print(f"  {truth:<10}" + "".join(f"{counts[truth][c] / total:>10.0%}" for c in commands))
    return counts
