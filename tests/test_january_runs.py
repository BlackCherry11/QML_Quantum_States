"""The spending logic of january_runs.go: budget, no second submission, stop at a failed job."""
import argparse
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))


@pytest.fixture
def setup(tmp_path, monkeypatch):
    import january_runs as jr
    import qiskit_ibm_runtime
    d = tmp_path / "pairs_a" / "1" / "run"
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(dict(fake=None, backend="x", parts=3, est_qpu_s=[10, 10, 10], jobs={})))
    state = dict(sent=[], left=600, bad=())

    def run(cmd):
        if "--submit" in cmd:
            p = cmd[cmd.index("--submit") + 1]
            state["sent"].append(p)
            c = json.loads((d / "config.json").read_text())
            c["jobs"][p] = dict(id="job" + p)
            (d / "config.json").write_text(json.dumps(c))

    class Service:
        def __init__(self, **kw): pass
        def usage(self): return dict(usage_remaining_seconds=state["left"])
        def job(self, i):
            st = "ERROR" if i in state["bad"] else "DONE"
            return argparse.Namespace(status=lambda: st, usage=lambda: 12)
    monkeypatch.setattr(jr, "run", run)
    monkeypatch.setattr(qiskit_ibm_runtime, "QiskitRuntimeService", Service)

    def go(budget):
        jr.go(argparse.Namespace(steps=["pairs_a"], out=str(tmp_path), budget=budget, keep=20, wait_minutes=1))
    return state, go


def test_sends_each_job_once(setup):
    state, go = setup
    go(100)
    go(100)
    assert state["sent"] == ["0", "1", "2"]


def test_budget_and_account(setup):
    state, go = setup
    with pytest.raises(SystemExit, match="stop before"):
        go(30)                      # 12 s spent, the next needs 15.5
    assert state["sent"] == ["0", "1"]
    state["left"] = 30
    with pytest.raises(SystemExit, match="account left"):
        go(100)
    assert state["sent"] == ["0", "1"]


def test_stops_at_failure(setup):
    state, go = setup
    state["bad"] = ("job0",)
    with pytest.raises(SystemExit, match="ERROR"):
        go(100)
    assert state["sent"] == ["0"]
