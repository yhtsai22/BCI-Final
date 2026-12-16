"""
Main loop shared by the car controllers (starter_car.py).

It opens the car and the EEG stream, then every UPDATE_S calls the controller's
step(buffer, sample_rate, now) -> (command, status text) and sends the command.
"""

import argparse
import time

from core import CarController, LSLReceiver

UPDATE_S = 0.2  # main loop period
STALE_S = 2.0  # no new EEG for this long -> STOP
STOP_RESEND_S = 1.0  # keep re-sending STOP this long after the car stops: a STOP lost over
                     # Bluetooth would otherwise never be repeated (identical commands are skipped)
COMMAND_NAMES = {'0': 'STOP', '1': 'FORWARD', '2': 'BACKWARD', '3': 'LEFT', '4': 'RIGHT'}


# Command-line options shared by the car programs
def add_common_args(parser: argparse.ArgumentParser):
    parser.add_argument("--port", type=str, default=None, help="Car serial port (e.g., COM13)")
    # Several groups' Cygnus headsets stream on the same network, so lock onto ours
    # (device STEEG_DG083703 -> stream "Cygnus-083703-RawEEG") instead of the first one found.
    parser.add_argument("--stream", type=str, default="083703",
                        help="LSL stream name keyword (default: 083703 = our headset)")
    parser.add_argument("--slow-steps", type=int, default=3,
                        help="SPEED_DOWN ('6') steps sent at startup to slow the car (default: 3, 0 = keep speed)")


# Connect the car and lower its speed
def open_car(args) -> CarController:
    car = CarController(port=args.port)
    # Slow the car down: each '6' lowers the firmware's linear speed by one step.
    # force=True bypasses the duplicate-command filter; 0.2s gap matches manual_test.py.
    if args.slow_steps > 0:
        print(f"[INFO] Lowering car speed by {args.slow_steps} step(s)...")
        for _ in range(args.slow_steps):
            car.send_command('6', force=True)
            time.sleep(0.2)
        car.send_command('0', force=True)
    return car


def open_receiver(args, channel_indices, buffer_s: float):
    """LSLReceiver on our headset. None if our headset is not found."""
    receiver = LSLReceiver(
        stream_name=args.stream,
        channel_count=len(channel_indices),
        channel_indices=channel_indices,
        sample_rate=1000,
        buffer_seconds=buffer_s,
    )
    receiver.stream_name = None  # mock: no name to check calibrations against
    # Make sure the stream is our headset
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
    # Wait until the buffer is full
    print(f"\n[INFO] Waiting for data buffer to fill ({buffer_s}s)...")
    while not receiver.is_ready():
        time.sleep(0.2)
    return receiver


def run(car, receiver, step, wake_at=None):
    """
    Main loop. step(buffer, sample_rate, now) -> (command, status_text).
    wake_at() -> monotonic time the current command should end (e.g. a timed burst); the loop
    wakes up then instead of at the next UPDATE_S tick, so bursts keep their exact length.
    """
    print("[OK] System ready! Streaming EEG data...  (Ctrl+C to stop)\n")
    last_count, last_new = receiver.samples_collected, time.monotonic()
    last_command, changed_at = None, time.monotonic()
    try:
        while True:
            now = time.monotonic()
            # STOP if no new EEG arrived for a while, otherwise ask the controller
            if receiver.samples_collected != last_count:
                last_count, last_new = receiver.samples_collected, now
            if now - last_new > STALE_S:
                command, status = '0', f"NO EEG DATA for {now - last_new:.0f}s"
            else:
                command, status = step(receiver.get_buffer(), receiver.sample_rate, now)
            print(f"\r[{time.strftime('%H:%M:%S')}] {status} | Command: '{command}' "
                  f"({COMMAND_NAMES.get(command, command)})   ", end="", flush=True)
            # Send the command (STOP is force-resent for STOP_RESEND_S after it starts)
            if command != last_command:
                last_command, changed_at = command, now
            car.send_command(command, force=command == '0' and now - changed_at <= STOP_RESEND_S)
            # Sleep until the next tick, or until the current burst ends if that is sooner
            next_t = now + UPDATE_S
            if wake_at is not None:
                end = wake_at()
                if time.monotonic() < end < next_t:
                    next_t = end
            time.sleep(max(0.0, next_t - time.monotonic()))
    except KeyboardInterrupt:
        print("\n\n[INFO] Interrupted by user. Safely shutting down...")
    finally:
        # Always stop the car, however the loop ends
        car.stop()
        car.close()
        receiver.close()
        print("[INFO] Program terminated successfully.")
