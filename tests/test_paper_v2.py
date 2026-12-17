"""Paper campaign (scripts/feddms_paper.py, feddms_paper_collect.py): registry, seed-first scheduler with mocked
processes and VRAM, W&B naming, identities, metrics and collection on artificial fixtures. Nothing trains."""

import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import feddms_paper as P  # noqa: E402
import feddms_paper_collect as C  # noqa: E402
import feddms_results as R  # noqa: E402


@pytest.fixture(scope="module")
def plan():
    return P.expand([0, 1, 2])


# ------------------------------------------------------------- registry
def test_counts_and_dedup(plan):
    per_seed = [r for r in plan if r["seed"] == 0]
    assert len(per_seed) == 87 and len(plan) == 261  # 63 + 9 + 5 + 4 + 6
    ids = {(r["sci"], r["seed"]) for r in plan}
    assert len(ids) == len(plan)  # 13: scientific identities unique
    shared = {r["name"]: r["suites"] for r in per_seed}
    assert set(shared["UniformReplay_CIFAR100_IID_M500_Main_S0"]) == {"main", "memory", "stewardship"}  # A00 reused
    assert set(shared["FedDMS_CIFAR100_IID_M500_Full_S0"]) == {"main", "memory", "reconstruction"}  # 9: runs once
    assert "sensitivity" in shared["FedDMS_CIFAR100_Dir0.5_M500_Full_S0"]


def test_identical_science_across_seeds(plan):
    by_seed = [sorted((r["name"][:-3], r["sci"]) for r in plan if r["seed"] == s) for s in (0, 1, 2)]
    assert [x[0] for x in by_seed[0]] == [x[0] for x in by_seed[1]] == [x[0] for x in by_seed[2]]
    assert [x[1] for x in by_seed[0]] == [x[1] for x in by_seed[1]]  # seed is not part of the scientific hash


def test_wandb_names_match_configs(plan):  # 12
    names = [r["name"] for r in plan]
    assert len(set(names)) == len(names)
    for r in plan:
        c = r["cfg"]
        assert r["name"].startswith(r["method"] + "_") and r["name"].endswith(f"_S{r['seed']}")
        if c.get("algorithm") == "FedDMSv2":
            assert f"_M{c['v2_memory_budget']}_" in r["name"]
            rec = c.get("v2_reconstruction", "off") != "off"
            assert ("-NoRec" in r["name"]) == (not rec and r["variant"] not in ("Main", "Full"))
            if "Gated" in r["name"]:
                assert c["v2_aggregation"] == "steward"
            if "Conflict" in r["name"]:
                assert c["v2_assignment"] == "conflict"
            if r["variant"].startswith("Full"):
                assert c["method_id"] == "V2-R31"
        if r["method"] in ("LANDER", "CAN"):
            assert "_Syn" in r["name"] and "_M" not in r["name"].split("_")[3]
    w = P.wandb_block(plan[0], "rid", "offline")
    assert w["group"] == "FedDMS-v2-Paper-Seed0" and w["name"] == plan[0]["name"] and w["id"].endswith("__rid")


def test_matched_memory_keys(plan):
    r = next(x for x in plan if x["name"] == "FedCBDR_CIFAR100_IID_M500_Main_S0")
    assert r["cfg"]["cbdr_per_task"] == 20 * 500 // 4 and r["cfg"]["cbdr_client_cap"] == 500
    c = next(x for x in plan if x["name"] == "CLIF_CIFAR100_IID_M500_Main_S0")
    assert c["cfg"]["algorithm"] == "CLIF" and c["cfg"]["clif_per_task"] == 125
    s = next(x for x in plan if x["name"] == "FedDMS_CIFAR100_Dir0.5_M500_Full_Q4_S0")
    assert s["cfg"]["v2_redundancy"] == 4 and s["cfg"]["method_id"] == "V2-R31"


def test_stage_order(plan):
    seed0 = [r["stage"] for r in plan if r["seed"] == 0]
    assert seed0 == sorted(seed0)
    assert [r["seed"] for r in plan] == sorted(r["seed"] for r in plan)  # never interleaved


@pytest.mark.parametrize("bad", ["", "0,,1", "a", "-1", "0,0", "1,2,1", "0.5"])
def test_invalid_seed_lists(bad):  # 11
    with pytest.raises(ValueError):
        P.parse_seeds(bad)


def test_seed_lists_keep_order():
    assert P.parse_seeds("2,0,1") == [2, 0, 1] and P.parse_seeds("0") == [0]


# --------------------------------------------------------------- metrics
def test_metrics_known_answer():
    A = [[0.8], [0.6, 0.9], [0.5, 0.7, 0.6]]
    m = C.metrics(A)
    assert m["FAA"] == pytest.approx(0.6)
    assert m["AIA"] == pytest.approx((0.8 + 0.75 + 0.6) / 3)
    assert m["FF"] == pytest.approx(((0.8 - 0.5) + (0.9 - 0.7)) / 2)
    assert m["OldAcc"] == pytest.approx(0.6) and m["NewAcc"] == pytest.approx(0.6) and m["H"] == pytest.approx(0.6)
    neg = C.metrics([[0.5], [0.7, 0.9]])
    assert neg["FF"] == pytest.approx(-0.2)  # negative forgetting kept
    assert C.metrics([[0.0], [0.0, 0.0]])["H"] == 0.0  # zero denominator explicit
    assert C.metrics([])["FAA"] is None and C.metrics([[0.5], [0.4]])["FAA"] is None  # malformed -> missing


def test_aggregate_and_paired():
    rows = [dict(method=m, dataset="cifar100", protocol="iid", memory=500, variant=v, seed=s, suites=["main"],
                 FAA=f, **{k: None for k in ("AIA", "FF", "OldAcc", "NewAcc", "H")})
            for (m, v, s, f) in [("FedDMS", "Full", 0, 0.5), ("FedDMS", "Full", 1, 0.6), ("CAN", "Main", 0, 0.4),
                                 ("CAN", "Main", 1, 0.45)]]
    agg = {(r["method"]): r for r in C.aggregate(rows)}
    assert agg["FedDMS"]["FAA_mean"] == pytest.approx(0.55) and agg["FedDMS"]["FAA_sd"] == pytest.approx(0.0707107, 1e-4)
    assert agg["FedDMS"]["FF_mean"] is None and agg["FedDMS"]["FF_n"] == 0  # missing is not zero
    single = C.aggregate(rows[:1])[0]
    assert single["FAA_sd"] is None  # no sd from one seed
    pair = C.paired(rows)[0]
    assert pair["method"] == "CAN" and pair["diffs"] == pytest.approx([0.1, 0.15])


def test_collect_on_fixture(tmp_path, monkeypatch, plan):
    run = next(r for r in plan if r["name"] == "FedDMS_CIFAR100_IID_M500_Full_S0")
    rdir = tmp_path / "res"
    rdir.mkdir()
    (rdir / "global_acc_matrix_post_seen_masked.csv").write_text("0.8\n0.6,0.9\n")
    R.write_json_atomic(str(rdir / "run_summary.json"), {"wall_seconds": 100.0})
    row = C.run_row(run, str(tmp_path))
    monkeypatch.setattr(R, "find_result_dir", lambda a: str(rdir) if a else None)
    row = C.run_row(run, str(tmp_path))
    assert row["FAA"] == pytest.approx(0.75) and row["runtime_seconds"] == 100.0 and row["peak_vram_mib"] is None
    out = tmp_path / "tables"
    C.tables([row], str(out))
    assert (out / "table1_main.csv").read_text().splitlines()[1].startswith("FedDMS,cifar100,iid,0.7500")
    for ext in ("json", "md", "tex"):
        assert (out / f"table2_memory.{ext}").is_file()
    assert C.run_row(run, None)["FAA"] is None  # 15: missing results stay missing


def test_collect_memory_rec_and_grouping(tmp_path, monkeypatch, plan):
    import json
    run = next(r for r in plan if r["name"] == "FedDMS_CIFAR100_IID_M500_Full_S0")
    rdir = tmp_path / "res"
    rdir.mkdir()
    (rdir / "global_acc_matrix_post_seen_masked.csv").write_text("0.8\n0.6,0.9\n")
    (rdir / "v2_memory.jsonl").write_text(json.dumps({"assign": {"0": [1, 2], "1": [2]},
                                                      "federation_per_class": {"1": 5, "2": 0}}) + "\n")
    (rdir / "v2_global_eval.jsonl").write_text("\n".join(json.dumps(e) for e in [
        {"task": 0, "phase": "pre_rec", "global_round": 19, "task_acc_seen": [0.1]},
        {"task": 0, "phase": "round", "global_round": 19, "task_acc_seen": [0.2]},
        {"task": 1, "phase": "pre_rec", "global_round": 39, "task_acc_seen": [0.6, 0.8]},
        {"task": 1, "phase": "round", "global_round": 39, "task_acc_seen": [0.64, 0.8]},
        {"task": 1, "phase": "post", "global_round": 39, "AA_seen": 0.5}]) + "\n")
    R.write_json_atomic(str(rdir / "run_summary.json"), {"communication": {"total_mb": 2.0}})
    monkeypatch.setattr(R, "find_result_dir", lambda a: str(rdir) if a else None)
    row = C.run_row(run, "x")
    assert row["class_coverage"] == pytest.approx(1 / 80) and row["uncovered_classes"] == 79  # all 80 old classes
    assert (row["rec_pre"], row["rec_post"]) == (pytest.approx(0.70), pytest.approx(0.72))  # final boundary, before / after reconstruction
    assert row["communication_bytes"] == 2 * 1024 ** 2
    other = dict(row, name=row["name"][:-1] + "1", seed=1, FAA=0.85, matrix=[[0.8], [0.8, 0.9]])
    g = C.grouped([row, other])
    assert len(g) == 1 and g[0]["n"] == 2 and g[0]["FAA"] == pytest.approx(0.8)
    assert g[0]["FAA_sd"] == pytest.approx(0.0707107, 1e-4) and g[0]["matrix"][1][0] == pytest.approx(0.7)
    made = C.figures(g, str(tmp_path / "fig"))
    assert os.path.isfile(made["fig01_accuracy_trajectories"]) and os.path.isfile(made["fig08_reconstruction_pre_post"])
    assert "not drawn" in made["fig07_gradient_conflict"]


# ------------------------------------------------------------- scheduler
class FakeProc:
    def __init__(self, rc, ticks=1):
        self.rc, self.ticks, self.pid, self.returncode = rc, ticks, 10 ** 6, None

    def poll(self):
        self.ticks -= 1
        if self.ticks < 0 and self.returncode is None:
            self.returncode = self.rc
        return self.returncode

    def terminate(self):
        self.returncode = -15

    def wait(self, timeout=None):
        return self.returncode


def fake_run(name, seed=0, method="FedDMS", dataset="cifar100", stage="A"):
    return dict(name=name, seed=seed, method=method, dataset=dataset, protocol="iid", memory=500, cell="V2-R31",
                vary=None, suites=["main"], stage=stage, order=0, variant="Full", sci="h" + name,
                cfg={"num_tasks": 5, "protocol_sha256_class_order": "a", "protocol_sha256_train_assign": "b"})


@pytest.fixture
def sched(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "REUSE_ROOTS", [])
    monkeypatch.setattr(R, "find_result_dir", lambda a: a)
    monkeypatch.setattr(R, "validate_results", lambda d, t: [])
    monkeypatch.setattr(P.L, "wandb_default_mode", lambda: "offline")
    log = {"spawned": [], "max_running": 0, "running": 0}
    outcome = {}

    def spawn(cmd, adir):
        name = os.path.basename(os.path.dirname(adir))
        log["spawned"].append(name)
        out = outcome.get(name, (0, ""))
        rc, text = out.pop(0) if isinstance(out, list) else out
        with open(os.path.join(adir, "train.log"), "w") as handle:
            handle.write(text)
        if rc == 0:  # a successful run leaves the paper matrix (5 tasks, lower-triangular)
            with open(os.path.join(adir, "global_acc_matrix_post_seen_masked.csv"), "w") as handle:
                handle.write("\n".join(",".join(["0.5"] * (t + 1)) for t in range(5)) + "\n")
        return FakeProc(rc)
    return dict(root=str(tmp_path / "paper"), spawn=spawn, log=log, outcome=outcome)


def _campaign(s, runs, seeds, jobs=2, free=20000, resume=False):
    collected = []
    rc = P.campaign(runs, seeds, s["root"], jobs, "0", resume, s["spawn"], lambda gpu: free, collected.append,
                    log=lambda *_: None, poll=0)
    return rc, collected


def test_dry_run_starts_nothing(monkeypatch, capsys):  # 1, 17, 18
    called = []
    monkeypatch.setattr(P, "campaign", lambda *a, **k: called.append(1))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: called.append("popen"))
    monkeypatch.setitem(sys.modules, "wandb", None)  # any import of wandb would fail
    assert P.main(["--suite", "stewardship", "--seed", "0", "--dry-run"]) == 0
    assert not called and "nothing started" in capsys.readouterr().out


def test_seed_order_and_collection(sched):  # 2, 3
    runs = [fake_run(f"r{s}_{i}", s) for s in (0, 1, 2) for i in range(2)]
    rc, collected = _campaign(sched, runs, [0, 1, 2])
    assert rc == 0 and collected == [[0], [1], [2], [0, 1, 2]]
    order = [int(n[1]) for n in sched["log"]["spawned"]]
    assert order == sorted(order)


def test_failure_blocks_next_seed(sched):  # 4
    runs = [fake_run("a0", 0), fake_run("b0", 0), fake_run("a1", 1)]
    sched["outcome"]["a0"] = (1, "Traceback: boom")
    rc, collected = _campaign(sched, runs, [0, 1])
    assert rc == 1 and "a1" not in sched["log"]["spawned"] and "b0" in sched["log"]["spawned"]  # other runs continue
    assert R.read_json(os.path.join(sched["root"], "seed_0", "blocking_report.json"))["not_completed"] == ["a0"]
    assert collected == []
    rc, _ = _campaign(sched, runs, [0, 1])  # without --resume the failure still blocks
    assert rc == 1 and sched["log"]["spawned"].count("a0") == 1
    sched["outcome"]["a0"] = (0, "")
    rc, _ = _campaign(sched, runs, [0, 1], resume=True)
    assert rc == 0 and sched["log"]["spawned"].count("a0") == 2 and "a1" in sched["log"]["spawned"]


def test_completed_runs_not_repeated(sched):  # 7, 9, 10
    runs = [fake_run("x", 0)]
    assert _campaign(sched, runs, [0])[0] == 0
    assert _campaign(sched, runs, [0], resume=True)[0] == 0
    assert sched["log"]["spawned"] == ["x"]
    man = R.read_json(os.path.join(P.run_dir(runs[0], sched["root"]), os.listdir(P.run_dir(runs[0], sched["root"]))[0],
                                   "manifest.json"))
    assert man["scientific_config_sha256"] == "hx"
    adir = os.path.join(P.run_dir(runs[0], sched["root"]), os.listdir(P.run_dir(runs[0], sched["root"]))[0])
    with open(os.path.join(adir, "global_acc_matrix_post_seen_masked.csv"), "w") as handle:
        handle.write("0.5\n0.5,nan\n")  # incomplete / non-finite paper matrix: not completed
    assert P.status(runs[0], sched["root"])[0] != "completed"
    with open(os.path.join(adir, "global_acc_matrix_post_seen_masked.csv"), "w") as handle:
        handle.write("0.5\nabc,\n")  # malformed: a validation failure, not an exception
    assert P.status(runs[0], sched["root"])[0] != "completed"
    other = dict(runs[0], sci="changed")  # an attempt of another config is not evidence
    assert P.status(other, sched["root"])[0] == "pending"


def test_oom_retry_runs_alone(sched):
    runs = [fake_run("o", 0)]
    sched["outcome"]["o"] = [(1, "torch.cuda.OutOfMemoryError: CUDA out of memory"), (0, "")]
    assert _campaign(sched, runs, [0])[0] == 0
    assert sched["log"]["spawned"] == ["o", "o"]
    st = [R.read_json(os.path.join(P.run_dir(runs[0], sched["root"]), a, "status.json"))
          for a in sorted(os.listdir(P.run_dir(runs[0], sched["root"])))]
    assert [s["status"] for s in st] == ["FAILED", "COMPLETED"] and st[0]["oom"] is True


def test_admission():  # 5, 6
    known, unknown = fake_run("k"), fake_run("u", dataset="imagenet100_64")
    lander = fake_run("l", method="LANDER")
    assert P.admit(known, [], 2, 20000) and P.admit(known, [known], 2, 20000)
    assert not P.admit(known, [known, known], 2, 30000)  # concurrency limit
    assert not P.admit(known, [known], 2, 7700 + 3072 - 1)  # headroom
    assert P.admit(unknown, [], 2, 20000) and not P.admit(unknown, [known], 2, 20000)  # unknown VRAM -> alone
    assert not P.admit(known, [unknown], 2, 20000)
    assert not P.admit(lander, [known], 2, 20000) and not P.admit(known, [lander], 2, 20000)  # exclusive
    assert not P.admit(known, [known], 2, 20000, alone=True)
    assert not P.admit(known, [known], 1, 20000)
    assert not P.admit(known, [known], 2, 20000, warm=False)  # never share with a job still warming up
    assert not P.admit(known, [dict(known, _alone=True)], 2, 20000)  # an OOM retry keeps the GPU to itself


def test_concurrency_limit_respected(sched, monkeypatch):  # 5
    runs = [fake_run(f"c{i}") for i in range(5)]
    live = []
    orig = P.start

    def start(run, *a):
        job = orig(run, *a)
        live.append(job)
        sched["log"]["max_running"] = max(sched["log"]["max_running"],
                                          sum(j["proc"].returncode is None for j in live))
        return job
    monkeypatch.setattr(P, "start", start)
    assert _campaign(sched, runs, [0], jobs=2)[0] == 0
    assert sched["log"]["max_running"] <= 2


def test_lock_prevents_duplicates(sched):  # 9
    run = fake_run("lk")
    rdir = P.run_dir(run, sched["root"])
    assert P.L.acquire_lock(rdir, "other")  # our own pid holds it: alive
    assert P.start(run, sched["root"], "0", 1, "c", False, sched["spawn"]) is None
    assert P.status(run, sched["root"])[0] == "running"
    P.L.release_lock(rdir)


def test_never_terminates_foreign_processes(sched):  # 8
    foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        stop = {"flag": True}
        P.run_seed([fake_run("s")], sched["root"], 1, "0", "c", False, sched["spawn"], lambda g: 20000, 0,
                   lambda *_: None, stop)
        assert foreign.poll() is None
    finally:
        foreign.kill()


def test_blocked_baseline_refuses(sched, monkeypatch):  # 16
    monkeypatch.setitem(P.READY, "CAN", {"status": "blocked", "reason": "test"})
    runs = [fake_run("b", method="CAN")]
    assert P.status(runs[0], sched["root"])[0] == "blocked"
    assert _campaign(sched, runs, [0])[0] == 1 and sched["log"]["spawned"] == []


def test_manifest_atomic(tmp_path, monkeypatch):  # 14
    path = str(tmp_path / "m.json")
    R.write_json_atomic(path, {"a": 1})

    def boom(*a):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        R.write_json_atomic(path, {"a": 2})
    assert R.read_json(path) == {"a": 1}  # the old manifest survives a failed write


def test_reuse_requires_hash_seed_pins_and_v2_evidence(tmp_path, monkeypatch, plan):
    import yaml
    run = next(r for r in plan if r["name"] == "FedDMS_CIFAR100_IID_M100_Full_S0")
    adir = tmp_path / "cifar100" / "iid" / "V2-R31__M100" / "seed_0" / "a1"
    adir.mkdir(parents=True)
    cfg = {k: v for k, v in run["cfg"].items() if k != "paper_protocol_version"}
    cfg["launch"] = {"run_key": ["cifar100", "iid", "V2-R31__M100", 0], **{k: cfg[k] for k in P.L.PROTOCOL_PINS}}
    (adir / "resolved_config.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(P, "REUSE_ROOTS", [str(tmp_path)])
    monkeypatch.setattr(P, "verified", lambda a, n: True)
    monkeypatch.setattr(P.V, "resolve", lambda *a: {})
    monkeypatch.setattr(P.V, "evidence_problem", lambda a, c, ph: (None, None))
    assert P.reusable(run) == str(adir)
    monkeypatch.setattr(P.V, "evidence_problem", lambda a, c, ph: ("STALE", "x"))
    assert P.reusable(run) is None
    monkeypatch.setattr(P.V, "evidence_problem", lambda a, c, ph: (None, None))
    assert P.reusable(dict(run, seed=1)) is None  # other seed folder
    assert P.reusable(dict(run, sci="other")) is None
