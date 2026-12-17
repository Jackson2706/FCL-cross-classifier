"""run.sh launcher with mock processes (no training): locking, completion validation, skip, resume, rerun."""

import json
import os
import subprocess
import sys

import pytest

import feddms_fixtures  # noqa: F401  (paths)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import feddms_launch as L  # noqa: E402
import feddms_results as R  # noqa: E402

HW = {"min_free_gpu_mib": 0, "min_free_disk_gib": 0}
# Fake trainer: writes the server's result files (or not) the way system/main.py would.
FAKE = r'''
import json, os, sys, time, yaml
cfg = yaml.safe_load(open(sys.argv[1])); mode = sys.argv[2]
if mode == "sleep":
    time.sleep(30)
if mode == "fail":
    sys.exit(3)
d = os.path.join(cfg["out_folder"], "SERVER_" + cfg["note"]); os.makedirs(d)
T = 5
rows = [[0.5 if j <= b else 0.0 for j in range(T)] for b in range(T)]
if mode == "short":
    rows = rows[:3]
open(os.path.join(d, "global_acc_matrix_post.csv"), "w").write("\n".join(",".join(map(str, r)) for r in rows))
b = {"pre": {"old": 0.5, "new": 0.5, "avg_seen": 0.5, "forgetting": 0.0}}; b["post"] = b["pre"]
json.dump({"boundaries": [b] * T}, open(os.path.join(d, "global_summary.json"), "w"))
json.dump({"final_average_accuracy": 0.5, "final_forgetting": 0.0, "wall_seconds": 1.0}, open(os.path.join(d, "run_summary.json"), "w"))
for f in ("run_manifest.json", "resolved_config.json"):
    json.dump({}, open(os.path.join(d, f), "w"))
'''


@pytest.fixture
def env(tmp_path, monkeypatch):
    fake = tmp_path / "fake_main.py"
    fake.write_text(FAKE)
    monkeypatch.setattr(R, "MATRIX_ROOT", str(tmp_path / "no_matrix"))
    root = str(tmp_path / "runs")

    def go(keys, mode="ok", jobs=1):
        todo = [(*k, "PENDING", "launch", {}) for k in keys]
        return L.launch(todo, root, jobs, "0", HW, "exploratory", "abc", False, False,
                        make_cmd=lambda cfg: [sys.executable, "-I", str(fake), cfg, mode], poll=0.05)

    def status(key):
        return L.key_status(*key, 5, {}, root)[0]

    return go, status, root


K1 = ("cifar10", "dir05", "B03", 0)
K2 = ("cifar10", "dir05", "FedDMS", 1)


def test_completed_only_when_results_validate(env):
    go, status, root = env
    assert go([K1]) == 0 and status(K1) == "COMPLETED"
    assert go([K2], mode="short") == 1 and status(K2) == "FAILED"  # exit 0 but a 3x5 matrix
    st = json.load(open(os.path.join(R.attempts(R.key_dir(*K2, root))[-1], "status.json")))
    assert st["exit_code"] == 0 and any("accuracy matrix" in p for p in st["validation_problems"])
    adir = R.attempts(R.key_dir(*K1, root))[-1]
    for f in ("resolved_config.yaml", "manifest.json", "train.log"):
        assert os.path.isfile(os.path.join(adir, f))
    cfg = R.load_config(os.path.join(adir, "resolved_config.yaml"))
    assert cfg["wandb"]["name"] == "cifar10__dir05__B03__s0" and cfg["wandb"]["group"] == "cifar10__dir05__B03"
    assert cfg["wandb"]["project"] == "FedDMS" and "exploratory" in cfg["wandb"]["tags"]
    assert not os.path.exists(os.path.join(R.key_dir(*K1, root), "LOCK"))
    events = [json.loads(x) for x in open(os.path.join(root, "registry.jsonl"))]
    assert [e["event"] for e in events] == ["start", "end", "start", "end"]


def test_failed_run_and_resume_keeps_old_attempt(env):
    go, status, root = env
    assert go([K1], mode="fail") == 1 and status(K1) == "FAILED"
    assert go([K1]) == 0 and status(K1) == "COMPLETED"  # what --resume schedules
    tries = R.attempts(R.key_dir(*K1, root))
    assert len(tries) == 2 and json.load(open(os.path.join(tries[0], "status.json")))["status"] == "FAILED"


def test_selection_skips_completed_and_respects_flags(env, monkeypatch, capsys):
    go, status, root = env
    go([K1])
    monkeypatch.setattr(R, "RUNS_ROOT", root)
    args = ["--method", "B03", "--dataset", "cifar10", "--protocol", "dir05", "--seeds", "0,1", "--dry-run"]
    L.main(args)
    out = capsys.readouterr().out
    assert "skip   cifar10__dir05__B03__s0" in out and "launch cifar10__dir05__B03__s1" in out
    L.main(args + ["--rerun"])
    assert "launch cifar10__dir05__B03__s0" in capsys.readouterr().out
    assert len(R.attempts(R.key_dir(*K1, root))) == 1  # dry runs start nothing


def test_lock_is_exclusive_and_stale_locks_are_replaced(tmp_path):
    kdir = str(tmp_path / "k")
    assert L.acquire_lock(kdir, "a")
    assert not L.acquire_lock(kdir, "b")  # held by this live process
    proc = subprocess.Popen([sys.executable, "-c", "pass"]); proc.wait()
    R.write_json_atomic(os.path.join(kdir, "LOCK"), {"pid": proc.pid, "run_id": "dead"})
    assert L.acquire_lock(kdir, "c")  # holder is dead
    assert json.load(open(os.path.join(kdir, "LOCK")))["run_id"] == "c"
    assert any(n.startswith("LOCK.stale.") for n in os.listdir(kdir))


def test_running_key_is_not_launched_twice(env, tmp_path):
    go, status, root = env
    kdir = R.key_dir(*K1, root)
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        os.makedirs(kdir)
        R.write_json_atomic(os.path.join(kdir, "LOCK"), {"pid": 999999999, "child_pid": sleeper.pid, "run_id": "x"})
        assert status(K1) == "RUNNING"  # an orphaned child still holds the key
        go([K1])
        assert R.attempts(kdir) == []
    finally:
        sleeper.kill(); sleeper.wait()
    assert status(K1) == "PENDING"


def test_interrupted_when_launcher_died(env):
    go, status, root = env
    adir = os.path.join(R.key_dir(*K1, root), "20260101T000000Z-aaaaaa")
    os.makedirs(adir)
    R.write_json_atomic(os.path.join(adir, "status.json"), {"status": "RUNNING", "pid": 999999999})
    assert status(K1) == "INTERRUPTED"


def test_all_methods_matrix_resolves():
    keys = L.select(type("A", (), dict(all_methods=True, methods=None, method=None, all_datasets=True, dataset=None,
                                        all_protocols=True, protocol=None, seeds="0,1,2", seed=None))())
    assert len(keys) == 22 * 3 * 3 * 3 == 594 and "A04" not in {k[2] for k in keys}
    names = set()
    for d, p, m, s in keys:
        cfg = L.resolve(d, p, m, s, "exploratory", "x")
        names.add(cfg["wandb"]["name"])
        with open(L.materialized_path(d, p, m, s)) as handle:  # committed reference copies are in sync
            reference = R.yaml.safe_load(handle)
            # Validate the dataset-relative path even on a different machine.
            root = L.M.DATASETS[d]["record"]["root"]
            if root.startswith("~/") and reference.get("data_dir"):
                assert reference["data_dir"].endswith(root[1:])
                reference["data_dir"] = os.path.expanduser(root)
            assert reference == L.materialized(d, p, m, s), (d, p, m, s)
        assert cfg["protocol"] == p, cfg["protocol"]  # arrays are rebuilt from configs/protocols at startup
    assert len(names) == 594


def test_collect_results_aggregates_complete_groups_only(env, tmp_path):
    import statistics
    import collect_results as C
    go, status, root = env
    keys = [("cifar10", "dir05", m, s) for m in ("FedDMS", "B03") for s in (0, 1, 2)] + [("cifar10", "iid", "B03", 0)]
    assert go(keys) == 0
    go([("cifar10", "iid", "B03", 0)], mode="fail")  # a later failed attempt: reported, completed one still used
    out = tmp_path / "res"
    C.main(["--runs-root", root, "--out", str(out), "--no-matrix"])
    groups = {(g["protocol"], g["method"]): g for g in json.load(open(out / "groups.json"))}
    g = groups[("dir05", "FedDMS")]
    assert g["status"] == "COMPLETE" and g["final_avg_acc_mean"] == 0.5 and g["final_avg_acc_sd"] == 0.0
    assert abs(g["avg_inc_acc_mean"] - statistics.fmean([0.5 * (b + 1) / (b + 1) for b in range(5)])) < 1e-12
    inc = groups[("iid", "B03")]
    assert inc["status"] == "INCOMPLETE" and inc["final_avg_acc_mean"] is None  # 1 seed: no mean reported
    probs = json.load(open(out / "problems.json"))
    assert any(p["problem"] == "MISSING_SEEDS" and p["protocol"] == "iid" for p in probs)
    assert any(p["problem"] == "FAILED" for p in probs)
    pairs = json.load(open(out / "paired.json"))
    assert len(pairs) == 3 and all(p["comparator"] == "B03" and p["diff_final_avg_acc"] == 0.0 for p in pairs)
    assert "TBD" in open(out / "tables.md").read()
