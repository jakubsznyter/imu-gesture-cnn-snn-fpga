#!/usr/bin/env python3
"""record_auto.py - gesture recording with AUTOMATIC detection of the start of the movement.
Enter = arm, then draw at any moment; the gyroscope detects the start (same trigger as in the live system).
Saved: 0.4 s before the start + the rest after it (--duration s in total).
Files and index.csv have the same format as in record_gestures.py."""
import argparse, collections, random, time
import numpy as np
from record_gestures import Reader, save, delete, existing_reps, lost_in, summary, CLASSES, SAMPLE_RATE_HZ

GYR_DPS = 8.75e-3

p = argparse.ArgumentParser()
p.add_argument("--port", default="/dev/ttyUSB1"); p.add_argument("--baud", type=int, default=115200)
p.add_argument("--user", default="kuba"); p.add_argument("--session", required=True)
p.add_argument("--setup", required=True, choices=["board", "hand"])
p.add_argument("--reps", type=int, default=20); p.add_argument("--duration", type=float, default=3.5)
p.add_argument("--out", default="data"); p.add_argument("--seed", type=int, default=None)
p.add_argument("--start_dps", type=float, default=15.0, help="start threshold [deg/s]")
p.add_argument("--pre", type=float, default=0.4, help="seconds kept from before the start")
p.add_argument("--wait", type=float, default=3.0, help="seconds without movement after which idle is saved and a gesture is retried")
a = p.parse_args()

N, PRE = round(a.duration * SAMPLE_RATE_HZ), round(a.pre * SAMPLE_RATE_HZ)
rng = random.Random(a.seed)
done = {c: existing_reps(a, c) for c in CLASSES}
plan = []
for rep in range(1, a.reps + 1):
    order = CLASSES[:]; rng.shuffle(order)
    plan += [(c, rep) for c in order if rep not in done[c]]
print(f"Session {a.session} ({a.setup}): {len(plan)} recordings of {a.duration} s to go. "
      "Enter = arm, r = redo previous, s = skip, q = quit")

rd = Reader(a.port, a.baud); rd.start()
if not rd.take(5, 3.0):
    raise SystemExit("no data from the board")

previous, i = None, 0
while i < len(plan):
    label, rep = plan[i]
    hint = "  (small movement OR rest)" if label == "idle" else ""
    key = input(f"[{i+1}/{len(plan)}] {label.upper():9s} rep {rep:2d}{hint} > ").strip().lower()
    if key == "q": break
    if key == "s": i += 1; continue
    if key == "r":
        if previous: delete(a, *previous); plan.insert(i, previous); previous = None
        continue

    print("  armed - draw the gesture", flush=True)
    rd.flush()
    buf = collections.deque(maxlen=PRE)            # last 0.4 s
    above, t_arm, how = 0, time.time(), None
    while how is None:
        s = rd.q.get()
        buf.append(s)
        omega = np.sqrt(s[5]**2 + s[6]**2 + s[7]**2) * GYR_DPS
        above = above + 1 if omega > a.start_dps else 0
        if len(buf) == PRE:
            if above >= 3:
                how = "movement"                       # start detected
            elif time.time() - t_arm > a.wait:
                how = "rest"                      # no movement
    if how == "rest" and label != "idle":
        print("  ! no movement detected - try again"); continue

    samples = list(buf) + rd.take(N - PRE, a.duration + 2.0)
    if len(samples) < N:
        print("  ! too few samples - try again"); continue
    path = save(a, label, rep, samples)
    lost = lost_in(samples)
    print(f"  [{how}] saved {path}\n  {summary(samples)}" + (f"   ! {lost} LOST SAMPLES (r)" if lost else "") + "\n")
    previous = (label, rep); i += 1
rd.running = False
