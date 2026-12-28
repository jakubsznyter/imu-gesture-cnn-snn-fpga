#!/usr/bin/env python3
"""
record_gestures.py - record labelled IMU gesture recordings from the PYNQ-Z2.

The board streams one CSV line per sample over UART (104 Hz):
    seq,t_us,ax,ay,az,gx,gy,gz          (raw LSB, see helloworld.c)
Lines starting with '#' are status messages.

For every repetition the script shows which gesture to draw, waits for Enter,
counts down 3-2-1, records a FIXED number of samples (DURATION seconds) and
saves them as one CSV file:

    <out>/<label>/<user>_<session>_<setup>_<label>_<rep>.csv

plus one line in <out>/index.csv (metadata of every recording).
Classes are shuffled in every round, so all gestures are spread over the
whole session. Already recorded repetitions are skipped, so you can stop
(q) and continue later with the same command.

Usage example (pilot, board held in the hand):
    python3 record_gestures.py --session s01 --setup board --out data_pilot
"""
import argparse, csv, os, queue, random, sys, threading, time
from datetime import datetime

try:
    import serial                      # pip install pyserial
except ImportError:
    sys.exit("pyserial missing:  pip install pyserial")

CLASSES = ["circle", "square", "triangle", "stroke", "idle"]
SAMPLE_RATE_HZ = 104
COLUMNS = ["seq", "t_us", "ax", "ay", "az", "gx", "gy", "gz"]
INDEX_COLUMNS = ["file", "label", "user", "session", "setup", "rep", "n_samples",
                 "first_seq", "last_seq", "lost_samples", "recorded_at"]


# ---------------------------------------------------------------- serial ----
class Reader(threading.Thread):
    """Reads lines from the board in the background and puts parsed samples
    (tuples of 8 ints) into a queue. Status lines (#...) are printed."""

    def __init__(self, port, baud):
        super().__init__(daemon=True)
        self.ser = serial.Serial(port, baud, timeout=0.5)
        self.q = queue.Queue()
        self.last_seq = None
        self.lost_total = 0
        self.running = True

    def run(self):
        self.ser.reset_input_buffer()
        self.ser.readline()                        # drop a possibly cut line
        while self.running:
            raw = self.ser.readline()
            if not raw:
                continue
            line = raw.decode(errors="replace").strip()
            if not line or line.startswith("seq"):
                continue
            if line.startswith("#"):
                print(f"\n  [board] {line}")
                continue
            parts = line.split(",")
            if len(parts) != 8:
                continue                           # broken line
            try:
                s = tuple(int(p) for p in parts)
            except ValueError:
                continue
            if self.last_seq is not None and s[0] != self.last_seq + 1:
                if s[0] < self.last_seq:           # board was restarted
                    print("\n  [info] sequence restarted (board reset)")
                else:
                    self.lost_total += s[0] - self.last_seq - 1
            self.last_seq = s[0]
            self.q.put(s)

    def flush(self):
        while not self.q.empty():
            self.q.get_nowait()

    def take(self, n, timeout_s):
        """Return the next n samples (or fewer if the stream stops)."""
        out, deadline = [], time.time() + timeout_s
        while len(out) < n and time.time() < deadline:
            try:
                out.append(self.q.get(timeout=0.2))
            except queue.Empty:
                pass
        return out


# ------------------------------------------------------------- helpers ------
def file_name(a, label, rep):
    return f"{a.user}_{a.session}_{a.setup}_{label}_{rep:03d}.csv"


def existing_reps(a, label):
    d = os.path.join(a.out, label)
    if not os.path.isdir(d):
        return set()
    prefix = f"{a.user}_{a.session}_{a.setup}_{label}_"
    return {int(f[len(prefix):-4]) for f in os.listdir(d)
            if f.startswith(prefix) and f.endswith(".csv")}


def lost_in(samples):
    return sum(max(0, b[0] - a[0] - 1) for a, b in zip(samples, samples[1:]))


def save(a, label, rep, samples):
    path = os.path.join(a.out, label, file_name(a, label, rep))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    now = datetime.now().isoformat(timespec="seconds")
    with open(path, "w", newline="") as f:
        f.write(f"# label={label} user={a.user} session={a.session} setup={a.setup} rep={rep}\n")
        f.write(f"# recorded_at={now} sample_rate_hz={SAMPLE_RATE_HZ} duration_s={a.duration}\n")
        f.write("# units: raw LSB; accel 0.122 mg/LSB (+/-4 g), gyro 8.75 mdps/LSB (+/-250 dps)\n")
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(samples)
    index = os.path.join(a.out, "index.csv")
    new = not os.path.exists(index)
    with open(index, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(INDEX_COLUMNS)
        w.writerow([os.path.relpath(path, a.out), label, a.user, a.session, a.setup, rep,
                    len(samples), samples[0][0], samples[-1][0], lost_in(samples), now])
    return path


def delete(a, label, rep):
    path = os.path.join(a.out, label, file_name(a, label, rep))
    if os.path.exists(path):
        os.remove(path)
    index = os.path.join(a.out, "index.csv")
    if os.path.exists(index):
        rel = os.path.relpath(path, a.out)
        with open(index) as f:
            rows = [r for r in csv.reader(f) if r and r[0] != rel]
        with open(index, "w", newline="") as f:
            csv.writer(f).writerows(rows)


def summary(samples):
    """Short check that something happened: range of every axis."""
    cols = list(zip(*samples))[2:]
    rng = [max(c) - min(c) for c in cols]
    acc_g = [r * 0.122e-3 for r in rng[:3]]
    gyr_dps = [r * 8.75e-3 for r in rng[3:]]
    return ("accel range [g] " + " ".join(f"{v:5.2f}" for v in acc_g) +
            " | gyro range [dps] " + " ".join(f"{v:6.1f}" for v in gyr_dps))


# ---------------------------------------------------------------- main ------
def main():
    p = argparse.ArgumentParser(description="Record labelled IMU gestures from the PYNQ-Z2")
    p.add_argument("--port", default="/dev/ttyUSB1")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--user", default="kuba")
    p.add_argument("--session", required=True, help="e.g. s01, s02 ...")
    p.add_argument("--setup", required=True, choices=["board", "hand"],
                   help="board = whole PYNQ board in the hand, hand = sensor on the hand")
    p.add_argument("--reps", type=int, default=20, help="repetitions per class")
    p.add_argument("--duration", type=float, default=3.5, help="seconds per recording")
    p.add_argument("--classes", default=",".join(CLASSES))
    p.add_argument("--out", default="data")
    p.add_argument("--seed", type=int, default=None)
    a = p.parse_args()

    classes = a.classes.split(",")
    n_samples = round(a.duration * SAMPLE_RATE_HZ)
    rng = random.Random(a.seed)

    # plan: rounds of shuffled classes, skipping what is already recorded
    done = {c: existing_reps(a, c) for c in classes}
    plan = []
    for rep in range(1, a.reps + 1):
        order = classes[:]
        rng.shuffle(order)
        plan += [(c, rep) for c in order if rep not in done[c]]
    total = len(classes) * a.reps
    print(f"\nSession {a.session}, setup '{a.setup}', user {a.user}: "
          f"{total - len(plan)}/{total} already recorded, {len(plan)} to go.")
    print(f"Each recording: {a.duration} s = {n_samples} samples.")
    print("Keys:  Enter = record   s = skip   r = redo previous   q = quit\n")
    if not plan:
        return

    rd = Reader(a.port, a.baud)
    rd.start()
    first = rd.take(5, 3.0)
    if not first:
        sys.exit("No data from the board - is the program running and the port free?")
    print("Stream OK.\n")

    previous = None
    i = 0
    while i < len(plan):
        label, rep = plan[i]
        key = input(f"[{i + 1}/{len(plan)}]  next: {label.upper():9s} (rep {rep:2d})  > ").strip().lower()
        if key == "q":
            break
        if key == "s":
            i += 1
            continue
        if key == "r":
            if previous is None:
                print("  nothing to redo")
                continue
            delete(a, *previous)
            plan.insert(i, previous)
            print(f"  previous recording {previous[0]} rep {previous[1]} deleted - record it again")
            previous = None
            continue

        for t in (3, 2, 1):
            print(f"  {t}...", end="", flush=True)
            time.sleep(0.6)
        print("  GO! \a", flush=True)
        rd.flush()
        samples = rd.take(n_samples, a.duration + 2.0)
        if len(samples) < n_samples:
            print(f"  ! only {len(samples)} samples received - not saved, try again")
            continue
        lost = lost_in(samples)
        path = save(a, label, rep, samples)
        warn = f"   ! {lost} LOST SAMPLES (press r to redo)" if lost else ""
        print(f"  saved {path}\n  {summary(samples)}{warn}\n")
        previous = (label, rep)
        i += 1

    rd.running = False
    print(f"\nFinished. Lost samples in the whole stream: {rd.lost_total}")


if __name__ == "__main__":
    main()
