"""The January chip time as a list of small jobs: prepare everything (free), then send job by job inside a budget.

  python experiments/january_runs.py prepare --rehearse           # on calibration snapshots, no account needed
  python experiments/january_runs.py prepare --steps loss24 pairs_a single_a     # live calibration; writes the predictions
  python experiments/january_runs.py status
  python experiments/january_runs.py go --budget 540 --steps loss24 pairs_a      # THIS SPENDS QPU TIME

`go` sends one job at a time, waits for it, stops at the first failed or cancelled job, never sends a job twice and never starts
one that could overrun the budget or the time left on the account. Interrupted? Run the same line again. Prepare on
the day of the run: the qubits are chosen from the calibration at that moment. Commit the prepared folders before `go`, so that the
predictions are on record.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CHIPS = {"a": ("ibm_kingston", "FakeKingston", "results/decay_run/coupler_excess_20261226.json"),
         "b": ("ibm_fez", "FakeFez", "results/decay_run/coupler_excess_fez_20261213.json")}
SIZE = ["--sites", "16", "--gammas", "0.2,0.5", "--blocks", "16x60x512,8x60x512,4x60x128,2x64x64", "--helper-cal", "--control-rows", "2000"]
LOSS24 = ["--sites", "24", "--gammas", "0.35,0.5", "--blocks", "24x16x2048,12x16x512,2x96x64", "--helper-cal", "--control-rows", "1000"]
OPTIONAL = ("threshold_b",)
# step: (script, chip, arguments, seeds). ibm_decay makes one job per seed, ibm_compare several per folder. In order of value.
STEPS = {
    "loss24": ("ibm_decay.py", "a", LOSS24, (2061, 2062, 2063, 2064)),
    "pairs_a": ("ibm_compare.py", "a", ["pairs"], (2051,)),
    "single_a": ("ibm_compare.py", "a", ["single"], (2052,)),
    "size_b": ("ibm_decay.py", "b", SIZE, (2071, 2072)),
    "pairs_b": ("ibm_compare.py", "b", ["pairs"], (2053,)),
    "single10_a": ("ibm_compare.py", "a", ["single", "--blocks", "10x96x8192", "--parts", "4"], (2054,)),
    "threshold_b": ("ibm_decay.py", "b", ["--gammas", "0,0.35,0.4,0.45,0.5,0.55", "--blocks", "8x40x512,4x36x128,2x36x64"], (2081, 2082, 2083)),
    "single_b": ("ibm_compare.py", "b", ["single"], (2055,)),
}
BILLED = 1.25       # billed over estimated seconds, 1.18 to 1.2 on every run so far


def folders(root, step):
    return sorted(glob.glob(os.path.join(root, step, "*", "*", "config.json")))


def jobs(root, step):
    """(folder, part or None, estimated seconds, job id or None) of every job of a prepared step."""
    out = []
    for f in folders(root, step):
        c, d = json.load(open(f)), os.path.dirname(f)
        if "parts" in c:
            out += [(d, p, c["est_qpu_s"][p], c["jobs"].get(str(p), {}).get("id")) for p in range(c["parts"])]
        else:
            out.append((d, None, c["est_qpu_s"], c.get("job_id")))
    return out


def run(cmd):
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], check=True)


def merge(root, step):
    f = [os.path.dirname(x) for x in folders(root, step)]
    if len(f) > 1:
        run([os.path.join(HERE, "ibm_decay.py"), "--merge", *f, "--out", os.path.join(root, step, "merged")])


def prepare(a):
    procs = []
    for step in a.steps:
        script, chip, args, seeds = STEPS[step]
        live, fake, excess = CHIPS[chip]
        for s in seeds:
            out = os.path.join(a.out, step, str(s))
            if glob.glob(os.path.join(out, "*", "prediction.json")):
                print(f"{step}, seed {s}: already prepared")
                continue
            if os.path.isdir(out):
                raise SystemExit(f"{out} is incomplete: move it away first")
            os.makedirs(out)
            log = open(os.path.join(out, "prepare.log"), "w")
            cmd = [os.path.join(HERE, script), *args, *(["--fake", fake] if a.rehearse else ["--backend", live]),
                   "--excess", excess, "--seed", str(s), "--out", out]
            while sum(p.poll() is None for _, p in procs) >= a.workers:
                time.sleep(1)
            procs.append((out, subprocess.Popen([sys.executable, *cmd], stdout=log, stderr=log,
                                                env=dict(os.environ, OMP_NUM_THREADS="1"))))
    bad = [o for o, p in procs if p.wait()]
    if bad:
        raise SystemExit("failed, see prepare.log in: " + ", ".join(bad))
    # the jobs of one step must share their qubits
    for step in a.steps:
        q = {json.dumps(json.load(open(f)).get("triples")) for f in folders(a.out, step)}
        if len(q) > 1:
            raise SystemExit(f"{step}: the calibration changed between its folders, prepare this step again")
        merge(a.out, step)          # the prediction for all jobs of the step together
    status(a)


def status(a):
    total = 0
    for step in a.steps:
        js = jobs(a.out, step)
        if not js:
            print(f"{step:11s} not prepared")
            continue
        s = sum(x[2] for x in js) * BILLED
        total += s
        print(f"{step:11s} {STEPS[step][0][4:-3]:8s} chip {json.load(open(folders(a.out, step)[0]))['backend']:14s} {len(js)} jobs, "
              f"{sum(x[3] is not None for x in js)} sent, about {s:.0f} s billed")
    print(f"total about {total:.0f} s billed")


def go(a):
    from ibm_decay import service_kw
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService(**service_kw())
    todo = [(step, *j) for step in a.steps for j in jobs(a.out, step)]
    for step in a.steps:
        if not jobs(a.out, step):
            raise SystemExit(f"{step} is not prepared")
    if any(json.load(open(os.path.join(t[1], "config.json")))["fake"] for t in todo):
        raise SystemExit("rehearsal folders cannot be sent")
    spent = 0.0
    for step, d, part, est, jid in todo:
        if jid is None:
            left = service.usage().get("usage_remaining_seconds")
            need = est * BILLED + 3
            if spent + need > a.budget or left is None or need > left - a.keep:
                raise SystemExit(f"stop before {step}: needs {need:.0f} s, budget left {a.budget - spent:.0f} s, account left {left} s")
            if part is None:
                run([os.path.join(HERE, "ibm_decay.py"), "--run", d, "--submit", "--max-seconds", "45"])
            else:
                run([os.path.join(HERE, "ibm_compare.py"), "--run", d, "--submit", str(part), "--max-seconds", "45"])
            jid = next(j[3] for j in jobs(a.out, step) if j[0] == d and j[1] == part)
        t0 = time.time()
        while True:
            job = service.job(jid)
            st = str(getattr(job.status(), "name", job.status()))
            if st == "DONE":
                break
            if st in ("ERROR", "CANCELLED"):
                raise SystemExit(f"{step}, job {jid}: {st}. Nothing more is sent; look at the job before going on.")
            if time.time() - t0 > a.wait_minutes * 60:
                raise SystemExit(f"{step}, job {jid} still {st}; run the same line again later")
            time.sleep(60)
        spent += float(job.usage() or est * BILLED)
        print(f"{step}: job {jid} done, {spent:.0f} s of the budget used", flush=True)
        script = "ibm_decay.py" if part is None else "ibm_compare.py"
        run([os.path.join(HERE, script), "--run", d, "--fetch"])
    for step in a.steps:
        merge(a.out, step)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["prepare", "status", "go"])
    ap.add_argument("--steps", nargs="+", choices=list(STEPS), default=[s for s in STEPS if s not in OPTIONAL])
    ap.add_argument("--rehearse", action="store_true", help="calibration snapshots instead of the live chips")
    ap.add_argument("--budget", type=float, default=None, help="go: most seconds this call may bill, earlier jobs of these steps included")
    ap.add_argument("--keep", type=float, default=20, help="go: seconds to leave on the account")
    ap.add_argument("--wait-minutes", type=float, default=60)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="runs/january")
    a = ap.parse_args()
    if a.what == "go" and a.budget is None:
        raise SystemExit("go needs --budget")
    dict(prepare=prepare, status=status, go=go)[a.what](a)


if __name__ == "__main__":
    main()
