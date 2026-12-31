"""Read-only planning and mock launches for the manual queue."""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import feddms_remaining as Q


def write_json(path, data):
    path.write_text(json.dumps(data))


def fixture_attempt(root, run, rid="first", status="COMPLETED", partial=False):
    path = Path(Q.P.run_dir(run, root)) / rid
    path.mkdir(parents=True)
    cfg = dict(run["cfg"])
    pins = {k: cfg[k] for k in Q.P.L.PROTOCOL_PINS}
    key = [run["dataset"], run["protocol"], run["name"], run["seed"]]
    commit = Q.git("rev-parse", "HEAD")
    manifest = dict(run_key=key, run_id=rid, phase="paper", method=run["method"], memory=run["memory"],
                    scientific_config_sha256=run["sci"], protocol_version=cfg["paper_protocol_version"],
                    git_commit=commit, **pins)
    cfg["launch"] = manifest.copy()
    config = path / "resolved_config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    manifest["config_sha256"] = Q.P.L.sha256_file(config)
    write_json(path / "manifest.json", manifest)
    write_json(path / "status.json", {"run_id": rid, "status": status, "exit_code": 0 if status == "COMPLETED" else 2})
    result = path / "raw"
    result.mkdir()
    cfg["model_str"] = cfg.pop("model")
    write_json(result / "resolved_config.json", cfg)
    write_json(result / "run_manifest.json", dict(seed=run["seed"], method_id=run["cell"], git_commit=commit,
                                                   config_sha256=manifest["config_sha256"], **pins))
    write_json(result / "run_summary.json", dict(final_average_accuracy=.5, final_forgetting=0))
    write_json(result / "global_summary.json", dict(boundaries=[{} for _ in range(5)]))
    matrix = [[.5]*(t+1) for t in range(4 if partial else 5)]
    (result / "global_acc_matrix_post.csv").write_text("0.5,0.5,0.5,0.5,0.5\n"*5)
    (result / "global_acc_matrix_post_seen_masked.csv").write_text(
        "".join(",".join(map(str, row))+"\n" for row in matrix))
    evaluations = [dict(phase="post", task=t, global_round=20*(t+1)-1,
                        acc_seen_masked=row, task_acc_seen=row) for t,row in enumerate(matrix)]
    for name in ("global_eval.jsonl", "v2_global_eval.jsonl"):
        (result / name).write_text("".join(json.dumps(x)+"\n" for x in evaluations))
    return path


def test_snapshot_order_no_duplicates_and_controls():
    stages=Q.stages()
    assert list(map(len,stages.values()))==[6,8,12,12,12]
    full=sum(stages.values(),[])
    assert len({(Q.identity(r["cfg"]),r["seed"]) for r in full})==50
    assert [(r["label"],r["seed"]) for r in stages[1]]==[(m,s) for s in range(3) for m in ("A1","A3")]
    for stage in (3,4):
        assert [(r["label"],r["seed"]) for r in stages[stage][:9]]==[
            (m,s) for s in range(3) for m in ("A8","A9","A10")]
    for r in full:
        assert Q.check_controls(r,Q.reference(r)) is None
    assert {(r["cfg"]["v2_aggregation"],r["cfg"]["v2_reconstruction"]) for r in stages[1]}=={("ordinary","off")}
    assert len(Q.extras("capacity"))==9 and all(r["memory"]!=500 for r in Q.extras("capacity"))
    assert Q.identity(Q.job("A4","cifar100","iid",0)["cfg"])==Q.identity(
        Q.P.resolve("FedDMS","cifar100","iid",0,500,"V2-R00"))


def test_completed_active_partial_conflict_and_queue(tmp_path, monkeypatch):
    run=Q.job("FedCBDR","cifar100","iid",2)
    state=lambda report="":Q.Inventory(tmp_path,report=report).state(run)[0]
    assert state()=="planned"
    assert state(f"[result](results/paper_v2/seed_2/runs/{run['name']}/missing/result)")=="review"
    failed=fixture_attempt(tmp_path,run,"failed","INTERRUPTED",partial=True)
    assert state()=="restart"
    write_json(failed / "status.json", {"run_id":"failed","status":"RUNNING","child_pid":os.getpid()})
    assert state()=="active"
    write_json(failed / "status.json", {"run_id":"failed","status":"INTERRUPTED"})
    queued=tmp_path / "seed_2" / "queue_state.json"
    write_json(queued,{"pid":os.getpid(),"runs":[{"name":run["name"],"status":"queued"}]})
    assert state()=="active"
    write_json(queued,{"runs":[]})
    complete=fixture_attempt(tmp_path,run,"success")
    assert state()=="complete"
    assert Q.evidence(run,complete)==[]
    incomplete=fixture_attempt(tmp_path,run,"wrong-final","COMPLETED",partial=True)
    assert Q.evidence(run,incomplete)
    assert state()=="complete"  # retries are one scientific job
    config=complete / "resolved_config.yaml"
    cfg=yaml.safe_load(config.read_text())
    cfg["cbdr_client_cap"]=499
    config.write_text(yaml.safe_dump(cfg))
    assert state()=="review"


def test_completed_priority_leaves_only_36_candidates(tmp_path,monkeypatch):
    queue=Q.stages()
    # Artificial logs represent five complete evaluations. Stub only the v2
    # memory and JCR ledger checker; the real manifest/matrix checks still run.
    monkeypatch.setattr(Q.P.V,"evidence_problem",lambda *a:(None,None))
    monkeypatch.setattr(Q.P,"validate",lambda *a:None)
    for run in queue[1]+queue[2]:
        fixture_attempt(tmp_path,run)
    for stage in (3,4):
        for run in queue[stage][:9:3]:
            fixture_attempt(tmp_path,Q.reference(run))
    inventory=Q.Inventory(tmp_path,report="")
    assert all(Q.assess(r,inventory)[0]=="complete" for r in queue[1]+queue[2])
    assert sum(Q.assess(r,inventory)[0] in Q.LAUNCHABLE for r in sum(queue.values(),[]))==36


def test_recheck_under_lock_never_calls_spawn(tmp_path):
    run=Q.job("FedCBDR","cifar100","iid",2)

    def recheck(item,folder):
        assert (Path(folder)/"LOCK").is_file()
        fixture_attempt(tmp_path,item)
        return Q.Inventory(tmp_path,report="").state(item,Path(folder))[0] in Q.LAUNCHABLE

    result=Q.P.start(run,tmp_path,"0",1,Q.git("rev-parse","HEAD"),False,
                     lambda *a:pytest.fail("unexpected worker"),recheck=recheck)
    assert result is None and not (Path(Q.P.run_dir(run,tmp_path))/"LOCK").exists()


def test_mock_dispatch_continues_after_failure(tmp_path,monkeypatch):
    class Process:
        pid=987654
        returncode=None
        def poll(self):
            self.returncode=7
            return self.returncode
    monkeypatch.setattr(Q.P,"validate",lambda *a:None)
    plan=Q.stages()
    first, second=plan[2][1],plan[2][4]
    args=SimpleNamespace(jobs=1,gpu="0")
    launched=[]
    def spawn(command,path):
        assert "system/main.py" in command
        launched.append(path)
        return Process()
    assert Q.dispatch([plan[1][0],first,second],args,tmp_path,spawn,admit=lambda *a:None,poll=0)==1
    assert len(launched)==2
    assert [Q.P.R.read_json(Path(path)/"status.json")["exit_code"] for path in launched]==[7,7]
    assert not list(tmp_path.rglob("LOCK"))


def test_interrupt_stops_only_owned_worker(tmp_path, monkeypatch):
    import signal

    class Process:
        pid=987654
        returncode=None
        def poll(self):
            return self.returncode
        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setattr(Q.P,"validate",lambda *a:None)
    record=[]
    proc=Process()

    def spawn(command,path):
        signal.raise_signal(signal.SIGINT)
        return proc

    def stop(worker, how):
        assert worker is proc and how==signal.SIGTERM
        record.append(worker.pid)
        worker.returncode=-how

    monkeypatch.setattr(Q.P,"_signal_group",stop)
    args=SimpleNamespace(jobs=1,gpu="0")
    assert Q.dispatch(Q.stages()[2][:2],args,tmp_path,spawn,admit=lambda *a:None,poll=0)==130
    assert record==[proc.pid]
    statuses=[Q.P.R.read_json(p) for p in tmp_path.rglob("status.json")]
    assert len(statuses)==1 and statuses[0]["status"]=="INTERRUPTED"
    assert statuses[0]["exit_code"]==-signal.SIGTERM


def test_legacy_status_reuses_baseline_without_revision_label(tmp_path):
    run = Q.job("FedCBDR", "cifar100", "iid", 0)
    old_cfg = dict(run["cfg"])
    old_cfg.pop("baseline_revision")
    attempt = fixture_attempt(tmp_path, dict(run, cfg=old_cfg, sci=Q.P.R.scientific_hash(old_cfg)))
    assert Q.P.status(run, tmp_path) == ("completed", str(attempt))

    manifest_path = attempt / "raw" / "run_manifest.json"
    manifest = Q.P.R.read_json(manifest_path)
    write_json(manifest_path, dict(manifest, git_dirty_diff_sha256="unverified"))
    assert Q.P.status(run, tmp_path)[0] == "blocked"


def test_worker_must_match_new_launch_checkout(tmp_path):
    run = Q.job("FedCBDR", "cifar100", "iid", 2)
    attempt = fixture_attempt(tmp_path, run)
    outer = Q.P.R.read_json(attempt / "manifest.json")
    outer.update(implementation=Q.implementation("FedCBDR"), worker_git_diff_sha256=None)
    assert Q.worker_matches(run, attempt, outer)
    inner_path = attempt / "raw" / "run_manifest.json"
    inner = Q.P.R.read_json(inner_path)
    write_json(inner_path, dict(inner, git_dirty_diff_sha256="changed-after-launch"))
    assert not Q.worker_matches(run, attempt, outer)
    outer["worker_git_diff_sha256"] = "changed-after-launch"
    assert Q.worker_matches(run, attempt, outer)
