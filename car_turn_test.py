"""
Find how long the car must turn to rotate 45 degrees, separately for left and right.

The car has no angle feedback: a turn is "send LEFT/RIGHT, wait, send STOP", and the two
motors are not identical, so the same time gives different angles left and right.

This sends N identical turn bursts (default 4, with pauses) and asks for the TOTAL angle,
which averages out the timing jitter of single short bursts. With 4 bursts, 45 deg each
means the car ends up facing exactly backwards (180 deg): easy to see with a tape line.

Usage:
  python car_turn_test.py left                      bursts of TURN_LEFT_S (from starter_car.py)
  python car_turn_test.py right --duration 0.4      try another burst length
  python car_turn_test.py left --mock-car           no car (check the script only)

Then put the suggested value into TURN_LEFT_S / TURN_RIGHT_S in starter_car.py and run again
to check: the relation is not perfectly linear (motor start-up), so 2-3 rounds may be needed.
"""

import argparse
import time

from bci_car import runner
from starter_car import TURN_LEFT_S, TURN_RIGHT_S

TARGET_DEG = 45.0
PAUSE_S = 1.5
STOP_REPEATS = 2
STOP_GAP_S = 0.05


def main():
    parser = argparse.ArgumentParser(description="Measure the car's turn angle per burst")
    parser.add_argument("direction", choices=["left", "right"])
    parser.add_argument("--duration", type=float, default=None,
                        help="Burst length in s (default: TURN_LEFT_S / TURN_RIGHT_S of starter_car.py)")
    parser.add_argument("--repeat", type=int, default=4, help="Number of bursts (default: 4)")
    parser.add_argument("--port", type=str, default=None, help="Car serial port (e.g., COM13)")
    parser.add_argument("--slow-steps", type=int, default=3,
                        help="Same speed setting as starter_car.py (default: 3)")
    parser.add_argument("--mock-car", action="store_true", help="Simulated car (no car hardware)")
    args = parser.parse_args()
    args.replay = None  # runner.open_car expects it

    command = '3' if args.direction == "left" else '4'
    duration = args.duration if args.duration is not None else (
        TURN_LEFT_S if args.direction == "left" else TURN_RIGHT_S)

    car = runner.open_car(args)
    try:
        print(f"\n{args.repeat} x {args.direction.upper()} for {duration:.3f} s "
              f"(target {TARGET_DEG:.0f} deg each = {args.repeat * TARGET_DEG:.0f} deg in total).")
        print("Put the car on the floor and mark the direction it faces (e.g. a tape line).")
        input("Press Enter to start... ")
        for n in (3, 2, 1):
            print(f"  {n}...", flush=True)
            time.sleep(1.0)
        for i in range(args.repeat):
            t0 = time.perf_counter()
            car.send_command(command, force=True)
            t1 = time.perf_counter()
            time.sleep(max(0.0, duration - (t1 - t0)))
            t2 = time.perf_counter()
            car.send_command('0', force=True)
            t3 = time.perf_counter()
            for _ in range(STOP_REPEATS):  # in case a STOP is lost over Bluetooth
                time.sleep(STOP_GAP_S)
                car.send_command('0', force=True)
            # A slow send (> ~50 ms) means the Bluetooth link stalled: that burst's angle is off.
            print(f"  burst {i + 1}/{args.repeat}: turn sent in {(t1 - t0) * 1000:.0f} ms, "
                  f"stop sent in {(t3 - t2) * 1000:.0f} ms, motor on for ~{(t2 - t0) * 1000:.0f} ms",
                  flush=True)
            time.sleep(PAUSE_S)
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted.")
        return
    finally:
        car.stop()
        car.close()

    answer = input(f"\nTotal angle the car turned, in degrees (Enter to skip): ").strip()
    if not answer:
        return
    per_burst = float(answer) / args.repeat
    if per_burst <= 0:
        print("[WARN] The angle must be positive.")
        return
    suggested = duration * TARGET_DEG / per_burst
    name = "TURN_LEFT_S" if args.direction == "left" else "TURN_RIGHT_S"
    print(f"\n{per_burst:.1f} deg per burst of {duration:.3f} s.")
    print(f"For {TARGET_DEG:.0f} deg:  {name} = {suggested:.3f}   (in starter_car.py)")
    print(f"Check it:  python car_turn_test.py {args.direction} --duration {suggested:.3f}")


if __name__ == "__main__":
    main()
