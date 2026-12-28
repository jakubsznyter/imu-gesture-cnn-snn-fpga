#!/usr/bin/env python3
"""live_eval.py - live test of the on-board gesture recognition (live_gesture app) with ground truth.

The board must already run live_gesture (started from Vitis). Close miniterm first (the port is used here).
The firmware prints "# trigger,<nr>,<ms>" at the trigger moment.

Phases
  1. stats       : sends 's' to the board (sample / timeout / missed-slot / fragment-gap counters)
  2. gestures    : random order, --reps prompts per class. Enter = arm, then draw the gesture.
                   The board reports the trigger at once ("trigger - keep drawing"), the result ~3.1 s later.
                   No trigger within --wait s (--wait_idle for IDLE prompts) -> NONE
                   (correct only for IDLE prompts).
  3. idle test   : --idle_s seconds per phase (board on the table / in the hand, no gestures);
                   every trigger is logged (classified IDLE = harmless, other class = false detection)
  4. stats again : difference of the board counters over the whole test

Nothing is dropped silently:
  * a result whose trigger happened while no prompt was armed (e.g. moving the board between prompts)
    is written to late.csv and counted in the summary, but not used for accuracy;
  * 'r' (redo) does not delete the previous row: it is kept in results.csv with status=redo
    (excluded from accuracy, counted in the summary). Use it only for operator errors
    (wrong gesture drawn, board dropped ...), never because the prediction was wrong.

Keys at a prompt: Enter = arm, r = redo the previous prompt, s = skip, q = finish (summary is still written).

Output: system/live_results/<YYYYmmdd_HHMMSS>/
  uart.log      every line received from the board (with host time)
  results.csv   one row per gesture prompt (status ok / none / redo)
  late.csv      results not belonging to an armed prompt
  idle.csv      one row per trigger in the idle phases
  traces/       raw / FIR / IIR traces ('t' key) of the first --trace gestures
  summary.txt   accuracy, confusion matrices, timing statistics, board counters

Usage:  python3 live_eval.py --port /dev/ttyUSB2 [--reps 10] [--idle_s 60] [--trace 3] [--seed 1]
"""
import argparse, csv, os, queue, random, re, statistics, sys, threading, time

import serial

CLASSES = ["CIRCLE", "SQUARE", "TRIANGLE", "STROKE", "IDLE"]
MODELS = ["CNN", "SNN"]
HERE = os.path.dirname(os.path.abspath(__file__))
TRACE_LEN = 364                       # samples per fragment

RE_TRIG = re.compile(r"^# trigger,(\d+),(\d+)")
RE_G = re.compile(r"^G,(\d+),(\d+),(CNN|SNN),(\w+),(\w+),(\d+)")
RE_TIMING = re.compile(r"^# timing \[us\]: filter (\d+), normalize (\d+), windows\+flush (\d+), "
                       r"CNN (\d+), SNN (\d+), total (\d+)")
RE_STATS = re.compile(r"^# stats: (\d+) samples, (\d+) timeouts, (\d+) missed sample slots"
                      r"(?:, (\d+) gaps inside fragments)?")
TIMING_KEYS = ["filter_us", "normalize_us", "windows_us", "cnn_us", "snn_us", "total_us"]
RE_FCHK = re.compile(r"^# filtcheck: FIR (OK|DIFF) PL (\d+) us \(core (\d+)\) ARM (\d+) us, "
                     r"IIR (OK|DIFF) PL (\d+) us \(core (\d+)\) ARM (\d+) us")
FCHK_KEYS = ["fir_ok", "pl_fir_us", "pl_fir_core_us", "arm_fir_us", "iir_ok", "pl_iir_us", "pl_iir_core_us", "arm_iir_us"]
RESULT_WAIT = 6.0                     # s from trigger to result (3.1 s fragment + compute + margin)
TRACE_WAIT = 15.0                     # s for 364 trace lines at 115200 baud (~4 s)


# ------------------------------------------------------------------ UART reader ----
class Board:
    """Background thread: reads lines from the board, logs them, puts them into a queue."""

    def __init__(self, port, baud, log_path):
        self.ser = serial.Serial(port, baud, timeout=0.1)
        self.q = queue.Queue()
        self.log = open(log_path, "w", buffering=1)
        self.alive = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        buf = b""
        while self.alive:
            buf += self.ser.read(4096)
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                line = raw.decode("ascii", "replace").strip()
                if line:
                    self.log.write(f"{time.time():.3f} {line}\n")
                    self.q.put(line)

    def send(self, ch):
        self.ser.write(ch.encode())

    def get(self, timeout):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self):
        self.alive = False
        time.sleep(0.2)
        self.ser.close()
        self.log.close()


# ------------------------------------------------------- gesture bookkeeping ----
class Tracker:
    """Follows every gesture of the board by its number: trigger -> G lines -> timing -> trace."""

    def __init__(self):
        self.g = {}                   # nr -> dict
        self.last_nr = None
        self.stats = None             # last '# stats' tuple
        self.warned = False

    def feed(self, line):
        """Process one line. Returns (event, nr) or None."""
        if m := RE_TRIG.match(line):
            nr = int(m.group(1))
            self.g[nr] = {"nr": nr, "trig_ms": int(m.group(2)), "trigger": True, "trig_host": time.time()}
            self.last_nr = nr
            return "trigger", nr
        if m := RE_G.match(line):
            nr, t_ms, model, filt, cls, us = m.groups()
            nr = int(nr)
            d = self.g.setdefault(nr, {"nr": nr})
            if not d.get("trigger") and not self.warned:
                print("  ! result without a '# trigger' line - old firmware? rebuild live_gesture")
                self.warned = True
            d.update(t_ms=int(t_ms), filter=filt)
            d[model] = cls
            d[model.lower() + "_3win_us"] = int(us)
            self.last_nr = nr
            return "G", nr
        if m := RE_TIMING.match(line):
            d = self.g.get(self.last_nr)
            if d is None:
                return None
            d.update(zip(TIMING_KEYS, (int(x) for x in m.groups())))
            d["done"] = True
            return "timing", self.last_nr
        if line.startswith("# trace:"):
            d = self.g.get(self.last_nr)
            if d is not None:
                d["trace"] = []
            return None
        if line.startswith("T,"):
            d = self.g.get(self.last_nr)
            if d is None or "trace" not in d:
                return None
            d["trace"].append(line[2:])
            if len(d["trace"]) == TRACE_LEN:
                d["trace_done"] = True
            return "T", self.last_nr
        if m := RE_FCHK.match(line):                  # PL vs ARM filter check (comes before '# timing')
            d = self.g.get(self.last_nr)
            if d is not None:
                v = m.groups()
                d.update(zip(FCHK_KEYS, (v[0] == "OK", int(v[1]), int(v[2]), int(v[3]),
                                         v[4] == "OK", int(v[5]), int(v[6]), int(v[7]))))
            return None
        if m := RE_STATS.match(line):
            self.stats = tuple(None if x is None else int(x) for x in m.groups())
            return "stats", None
        return None

    def pending(self):
        """Gestures triggered but not finished yet."""
        return [nr for nr, d in self.g.items() if d.get("trigger") and not d.get("done")]


def finish(d):
    d.setdefault("CNN", "NONE")
    d.setdefault("SNN", "NONE")
    return d


def read_stats(board, tr, late, context, timeout=2.0):
    """Send 's' and wait for the '# stats' line (other lines are processed normally)."""
    tr.stats = None
    board.send("s")
    t_end = time.time() + timeout
    while time.time() < t_end and tr.stats is None:
        line = board.get(0.1)
        if line:
            handle_stray(tr, tr.feed(line), late, context)
    return tr.stats


def handle_stray(tr, ev, late, context):
    """A finished gesture that nobody waits for -> late list (never dropped silently)."""
    if ev and ev[0] == "timing":
        d = finish(tr.g.pop(ev[1]))
        d["context"] = context
        late.append(d)
        print(f"  (late result of a trigger outside an armed prompt: nr {d['nr']}, "
              f"CNN {d['CNN']}, SNN {d['SNN']} -> late.csv)")


def drain(board, tr, late, context, max_wait=RESULT_WAIT):
    """Before arming: process queued lines; if the board is still collecting a fragment that was
    triggered outside a prompt, wait for it to finish (it would swallow the next gesture's start)."""
    while (line := board.get(0)) is not None:
        handle_stray(tr, tr.feed(line), late, context)
    if tr.pending():
        print(f"  board is still collecting a fragment triggered before arming (nr {tr.pending()}) "
              f"- keep the board still ...", flush=True)
        t_end = time.time() + max_wait
        while tr.pending() and time.time() < t_end:
            line = board.get(0.1)
            if line:
                handle_stray(tr, tr.feed(line), late, context)
        for nr in tr.pending():                       # never finished: keep a record
            d = finish(tr.g.pop(nr))
            d["context"] = context + " (no result)"
            late.append(d)
        time.sleep(0.7)                               # firmware needs 0.5 s of rest before the next trigger


def read_gesture(board, tr, late, context, wait_trigger, want_trace, feedback=True):
    """Wait for a trigger (up to wait_trigger s), then for its result (and trace).
    Returns the gesture dict or None if nothing triggered."""
    target, t_end = None, time.time() + wait_trigger
    while True:
        line = board.get(0.1)
        if line is not None:
            ev = tr.feed(line)
            if ev and ev[0] == "trigger" and target is None:
                target = ev[1]
                t_end = time.time() + RESULT_WAIT
                if feedback:
                    print("  trigger - keep drawing, result in ~3 s", flush=True)
            elif ev and ev[0] == "G" and target is None and not tr.g[ev[1]].get("trigger"):
                target = ev[1]                        # old firmware without trigger lines
                t_end = time.time() + RESULT_WAIT
            elif ev and ev[0] in ("timing", "T") and ev[1] != target:
                handle_stray(tr, ev, late, context)
            if target is not None and ev and ev[1] == target and ev[0] in ("timing", "T"):
                d = tr.g[target]
                if not want_trace:
                    return finish(tr.g.pop(target))
                if ev[0] == "timing":
                    t_end = time.time() + TRACE_WAIT
                if d.get("trace_done"):
                    return finish(tr.g.pop(target))
        if time.time() > t_end:
            if target is None:
                return None
            d = finish(tr.g.pop(target))              # result (or trace) did not come in time
            d["incomplete"] = True
            return d


# ----------------------------------------------------------------------- report ----
def confusion(rows, model):
    cols = CLASSES + ["NONE"]
    m = {t: {p: 0 for p in cols} for t in CLASSES}
    for r in rows:
        m[r["truth"]][r[model]] += 1
    lines = [f"{model}: rows = truth, columns = prediction",
             f"{'':10s}" + "".join(f"{c[:6]:>8s}" for c in cols)]
    for t in CLASSES:
        lines.append(f"{t:10s}" + "".join(f"{m[t][p]:8d}" for p in cols))
    return lines


def correct(truth, pred):
    return pred == truth or (truth == "IDLE" and pred == "NONE")   # no trigger = idle recognised


def stat_line(name, vals):
    if not vals:
        return f"  {name:14s} -"
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return (f"  {name:14s} mean {statistics.mean(vals):9.0f}  sd {sd:6.1f}  min {min(vals):9d}  "
            f"max {max(vals):9d}  (n={len(vals)})")


def write_summary(path, all_rows, idle_rows, late, idle_phases_done, stats0, stats1, args):
    rows = [r for r in all_rows if r["status"] != "redo"]
    redo = [r for r in all_rows if r["status"] == "redo"]
    L = [f"live_eval {time.strftime('%Y-%m-%d %H:%M:%S')}  reps/class {args.reps}  seed {args.seed}  "
         f"wait {args.wait} s (IDLE {args.wait_idle} s)", ""]
    L.append(f"GESTURE PROMPTS: {len(rows)} evaluated, {len(redo)} redone (operator error, kept in "
             f"results.csv with status=redo, not evaluated)")
    for model in MODELS:
        ok = sum(correct(r["truth"], r[model]) for r in rows)
        trig = [r for r in rows if r[model] != "NONE"]
        ok_trig = sum(r[model] == r["truth"] for r in trig)
        L.append(f"  {model}: accuracy {ok}/{len(rows)} = {ok / max(len(rows), 1):.3f}"
                 f"   (on triggered prompts only: {ok_trig}/{len(trig)})")
        for c in CLASSES:
            rc = [r for r in rows if r["truth"] == c]
            pc = [r for r in rows if r[model] == c]
            if rc:
                tp = sum(r[model] == c for r in rc) if c != "IDLE" else sum(correct(c, r[model]) for r in rc)
                prec = (sum(r["truth"] == c for r in pc) / len(pc)) if pc else float("nan")
                L.append(f"      {c:9s} recall {tp}/{len(rc)}   precision {prec:.2f} (of {len(pc)} predicted)")
    both = sum(correct(r["truth"], r["CNN"]) and correct(r["truth"], r["SNN"]) for r in rows)
    agree = sum(r["CNN"] == r["SNN"] for r in rows)
    L.append(f"  both correct {both}/{len(rows)}, CNN == SNN {agree}/{len(rows)}")
    L.append(f"  gesture prompts without trigger: "
             f"{sum(r['status'] == 'none' for r in rows if r['truth'] != 'IDLE')}, "
             f"incomplete results: {sum(bool(r.get('incomplete')) for r in rows)}")
    L.append(f"  late results (trigger outside an armed prompt, see late.csv, not evaluated): {len(late)}")
    L.append("  (IDLE precision counts only triggered IDLE predictions; IDLE recall counts NONE as correct)")
    L.append("")
    for model in MODELS:
        L += confusion(rows, model) + [""]

    L.append("TIMING on the board [us] (per gesture)")
    trig = [r for r in rows + idle_rows + late if r.get("total_us") is not None]
    for k in TIMING_KEYS:
        L.append(stat_line(k, [r[k] for r in trig if r.get(k) is not None]))
    lat = [r["res_host"] - r["trig_host"] for r in rows if r.get("res_host") and r.get("trig_host")]
    if lat:
        L.append(f"  trigger -> result on the PC [s]: mean {statistics.mean(lat):.3f}, "
                 f"min {min(lat):.3f}, max {max(lat):.3f} (n={len(lat)}; includes UART + USB)")
    L.append("  (the result comes 3.1 s after the trigger: the fragment must be complete; compute = total_us)")
    L.append("")

    chk = [r for r in rows + idle_rows + late if r.get("fir_ok") is not None]
    L.append("PL FILTER CHECK on the board (every classified fragment: PL output == ARM output, bit for bit)")
    if chk:
        L.append(f"  FIR identical {sum(r['fir_ok'] for r in chk)}/{len(chk)}   "
                 f"IIR identical {sum(r['iir_ok'] for r in chk)}/{len(chk)}")
        for k, name in (("pl_fir_us", "PL FIR total"), ("pl_fir_core_us", "PL FIR core"), ("arm_fir_us", "ARM FIR"),
                        ("pl_iir_us", "PL IIR total"), ("pl_iir_core_us", "PL IIR core"), ("arm_iir_us", "ARM IIR")):
            L.append(stat_line(name, [r[k] for r in chk]))
        L.append("  (total = cache flush/invalidate + start + wait; core = start -> done of filt_top)")
    else:
        L.append("  no '# filtcheck' lines - firmware without the on-board PL vs ARM filter check")
    L.append("")

    L.append("IDLE TEST (no gestures)")
    if not idle_phases_done:
        L.append("  not run")
    for phase, secs in idle_phases_done:
        pr = [r for r in idle_rows if r["phase"] == phase]
        L.append(f"  {phase:6s} {secs:5.0f} s: {len(pr)} triggers")
        for model in MODELS:
            false = [r for r in pr if r[model] != "IDLE"]
            L.append(f"      {model}: false detections (class != IDLE) {len(false)}"
                     f"  -> {', '.join(r[model] for r in false) or '-'}")
    L.append("")

    L.append("BOARD COUNTERS ('s' key)")
    L.append(f"  start: {stats0}   end: {stats1}   (samples, timeouts, missed slots, gaps inside fragments)")
    if stats0 and stats1:
        ds, dt, dm = (b - a for a, b in zip(stats0[:3], stats1[:3]))
        n_cls = sum(1 for r in rows if r["CNN"] != "NONE") + len(idle_rows) + len(late) + len(redo)
        L.append(f"  during the test: {ds} samples, {dt} timeouts, {dm} missed slots, ~{n_cls} classifications")
        if stats0[3] is not None and stats1[3] is not None:
            dg = stats1[3] - stats0[3]
            L.append(f"  gaps inside gesture fragments (missed slots + timeouts while collecting): {dg}"
                     + ("  -> no sample of any classified fragment was dropped" if dg == 0 else "  <- CHECK"))
            L.append("  (missed slots outside fragments = classification + UART printing (traces!) in REST state)")
    text = "\n".join(L)
    open(path, "w").write(text + "\n")
    return text


def save_trace(out, i, truth, trace):
    tp = os.path.join(out, "traces", f"trace_{i:03d}_{truth}.csv")
    with open(tp, "w") as f:
        f.write("t,raw_ax,raw_ay,raw_az,raw_gx,raw_gy,raw_gz,"
                "fir_ax,fir_ay,fir_az,fir_gx,fir_gy,fir_gz,"
                "iir_ax,iir_ay,iir_az,iir_gx,iir_gy,iir_gz\n")
        f.write("\n".join(trace) + "\n")
    return tp


# ------------------------------------------------------------------------- main ----
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", default="/dev/ttyUSB1")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--reps", type=int, default=10, help="prompts per class")
    p.add_argument("--wait", type=float, default=15.0, help="s after Enter without trigger -> NONE")
    p.add_argument("--wait_idle", type=float, default=8.0, help="the same for IDLE prompts")
    p.add_argument("--idle_s", type=float, default=60.0, help="seconds per idle phase (0 = skip)")
    p.add_argument("--trace", type=int, default=3, help="save raw/FIR/IIR traces of the first N gestures")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out", default=os.path.join(HERE, "..", "live_results"))
    a = p.parse_args()

    out = os.path.normpath(os.path.join(a.out, time.strftime("%Y%m%d_%H%M%S")))
    os.makedirs(os.path.join(out, "traces"), exist_ok=True)
    board = Board(a.port, a.baud, os.path.join(out, "uart.log"))
    tr = Tracker()
    rows, idle_rows, late, idle_done, n_trace = [], [], [], [], 0
    print(f"results -> {out}")

    stats0 = read_stats(board, tr, late, "start")
    if stats0 is None:
        board.close()
        sys.exit("no answer to 's' - is live_gesture running on the board (and miniterm closed)?")
    print(f"board counters: samples {stats0[0]}, timeouts {stats0[1]}, missed {stats0[2]}, "
          f"fragment gaps {stats0[3]}")

    rng = random.Random(a.seed)
    plan = []
    for rep in range(1, a.reps + 1):
        order = CLASSES[:]
        rng.shuffle(order)
        plan += [(c, rep) for c in order]

    fields = ["i", "truth", "rep", "status", "nr", "trig_ms", "t_ms", "filter", "CNN", "SNN",
              "cnn_3win_us", "snn_3win_us"] + TIMING_KEYS + FCHK_KEYS + ["trig_to_result_s", "incomplete"]
    print(f"\n{len(plan)} prompts. Enter = arm, r = redo previous (operator error only), s = skip, q = finish.")
    print("Start and end every gesture at rest. IDLE = small movement or keep still (no gesture).\n")
    i, n_prompt = 0, 0
    try:
        while i < len(plan):
            truth, rep = plan[i]
            hint = "  (small movement or keep still)" if truth == "IDLE" else ""
            key = input(f"[{i + 1}/{len(plan)}] {truth:9s} rep {rep:2d}{hint} > ").strip().lower()
            if key == "q":
                break
            if key == "s":
                i += 1
                continue
            if key == "r":
                valid = [r for r in rows if r["status"] != "redo"]
                if valid:
                    last = valid[-1]
                    last["status"] = "redo"
                    plan.insert(i, (last["truth"], last["rep"]))
                    print(f"  prompt {last['i']} ({last['truth']}) marked as redo (kept in results.csv), "
                          f"do it again")
                continue

            n_prompt += 1
            drain(board, tr, late, f"before prompt {n_prompt} ({truth})")
            want_trace = n_trace < a.trace and truth != "IDLE"
            if want_trace:
                board.send("t")
            print("  armed - go", flush=True)
            wait = a.wait_idle if truth == "IDLE" else a.wait
            r = read_gesture(board, tr, late, f"during prompt {n_prompt}", wait, want_trace)
            row = {"i": n_prompt, "truth": truth, "rep": rep}
            if r is None:
                row.update(CNN="NONE", SNN="NONE", status="none")
                print("  no trigger" + ("  (OK for IDLE)" if truth == "IDLE" else "  -> counted as a miss"))
            else:
                r["res_host"] = time.time()
                row.update({k: v for k, v in r.items() if k != "trace"})
                row["status"] = "ok"
                if r.get("trig_host"):
                    row["trig_to_result_s"] = round(r["res_host"] - r["trig_host"], 3)
                mark = lambda m: "ok" if correct(truth, row[m]) else "WRONG"
                print(f"  CNN {row['CNN']:9s} {mark('CNN'):5s}  SNN {row['SNN']:9s} {mark('SNN'):5s}  "
                      f"compute {row.get('total_us', '?')} us" + ("  (incomplete!)" if r.get("incomplete") else ""))
                if r.get("trace_done"):
                    n_trace += 1
                    tp = save_trace(out, n_prompt, truth, r["trace"])
                    print(f"  trace saved: {os.path.basename(tp)}")
            rows.append(row)
            i += 1

        # ---------------- idle phases ----------------
        if a.idle_s > 0:
            for phase, how in (("table", "put the board on the table, do not touch it"),
                               ("hand", "hold the board in your hand naturally, NO gestures")):
                k = input(f"\nIDLE test '{phase}' ({a.idle_s:.0f} s): {how}. Enter = start, s = skip > ")
                if k.strip().lower() == "s":
                    continue
                drain(board, tr, late, f"before idle {phase}")
                t_end, n = time.time() + a.idle_s, 0
                while time.time() < t_end:
                    r = read_gesture(board, tr, late, f"idle {phase}", max(t_end - time.time(), 0.1),
                                     False, feedback=False)
                    if r:
                        n += 1
                        r.update(phase=phase)
                        idle_rows.append(r)
                        print(f"  trigger {n}: CNN {r['CNN']}, SNN {r['SNN']}          ")
                    left = t_end - time.time()
                    if left > 0:
                        print(f"  {left:4.0f} s left", end="\r", flush=True)
                idle_done.append((phase, a.idle_s))
                print(f"  {phase}: {n} triggers in {a.idle_s:.0f} s          ")
    except KeyboardInterrupt:
        print("\ninterrupted - writing what we have")

    drain(board, tr, late, "end")
    stats1 = read_stats(board, tr, late, "end")
    board.close()

    with open(os.path.join(out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "idle.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["phase", "nr", "trig_ms", "t_ms", "CNN", "SNN"] + TIMING_KEYS + FCHK_KEYS,
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(idle_rows)
    with open(os.path.join(out, "late.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["context", "nr", "trig_ms", "t_ms", "CNN", "SNN"] + TIMING_KEYS + FCHK_KEYS,
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(late)
    print("\n" + write_summary(os.path.join(out, "summary.txt"), rows, idle_rows, late, idle_done,
                               stats0, stats1, a))
    print(f"\nsaved in {out}")


if __name__ == "__main__":
    main()
