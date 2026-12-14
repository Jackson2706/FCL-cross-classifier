"""Run records shared by run.sh (scripts/feddms_launch.py) and scripts/collect_results.py.

A run is identified by its key (dataset, protocol, method, seed). Two layouts are recognised:

* launcher runs:  outputs/feddms_runs/<dataset>/<protocol>/<method>/seed_<s>/<run_id>/
  (status.json, resolved_config.yaml, manifest.json, train.log, and the server's own result folder)
* the historical exploratory matrix (CIFAR-100, Dir 0.5, launched before run.sh existed):
  outputs/feddms_v1/matrices/<matrix>/runs/<server folder>/ with a DONE marker.

A run is COMPLETED only when its process exited 0 and its result files validate (validate_results).
Metric definitions (all from the single global model, real test rows, accuracy in [0, 1]):
  A[b][j]  accuracy on task j's classes after task b (global_acc_matrix_post.csv; post-consolidation)
  final_avg_acc     mean_j<=T-1 A[T-1][j]
  avg_inc_acc (AIA) mean_b ( mean_j<=b A[b][j] )
  forgetting        GlobalEvaluator: mean over old tasks of (best earlier accuracy - final accuracy)
  bwt               mean_j<T-1 (A[T-1][j] - A[j][j])
  old/new           accuracy on old-task / current-task classes after the last task
  earliest_task_acc A[T-1][0]
"""

import csv
import glob
import hashlib
import json
import math
import os

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_ROOT = os.path.join(REPO, "outputs", "feddms_runs")
MATRIX_ROOT = os.path.join(REPO, "outputs", "feddms_v1", "matrices")
STATUSES = ("PENDING", "RUNNING", "COMPLETED", "FAILED", "INTERRUPTED", "BLOCKED", "NOT_APPLICABLE")
REQUIRED_FILES = ("run_summary.json", "global_summary.json", "global_acc_matrix_post.csv", "run_manifest.json",
                  "resolved_config.json")
# bookkeeping keys that differ between seeds/attempts without changing the experiment
VOLATILE_KEYS = {"seed", "note", "wandb", "out_folder", "protocol_dir", "protocol_sha256_class_order",
                 "protocol_sha256_train_assign", "launch", "device_id", "config_path"}
# historical CIFAR-100 matrix: internal id "Ours" is published as FedDMS
PUBLIC_ID = {"Ours": "FedDMS"}
INTERNAL_ID = {v: k for k, v in PUBLIC_ID.items()}


def scientific_hash(cfg):
    """sha256 of the config without bookkeeping keys: equal across seeds of one experiment version."""
    body = {k: v for k, v in cfg.items() if k not in VOLATILE_KEYS}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def key_dir(dataset, protocol, method, seed, root=RUNS_ROOT):
    return os.path.join(root, dataset, protocol, method, f"seed_{seed}")


def read_json(path, default=None):
    try:
        with open(path) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return default


def write_json_atomic(path, data):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as handle:
        json.dump(data, handle, indent=1, default=str)
    os.replace(tmp, path)


def find_result_dir(attempt_dir):
    """The server's result folder inside an attempt (the folder holding run_summary.json)."""
    hits = sorted(glob.glob(os.path.join(attempt_dir, "**", "run_summary.json"), recursive=True))
    return os.path.dirname(hits[0]) if hits else None


def _finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def read_matrix(path):
    with open(path, newline="") as handle:
        return [[float(v) for v in row] for row in csv.reader(handle) if row]


def validate_results(result_dir, num_tasks):
    """[] when the run's result files are complete and consistent, else the list of problems."""
    if not result_dir or not os.path.isdir(result_dir):
        return ["no result folder"]
    problems = [f"missing {f}" for f in REQUIRED_FILES if not os.path.isfile(os.path.join(result_dir, f))]
    if problems:
        return problems
    summary = read_json(os.path.join(result_dir, "run_summary.json"), {})
    for k in ("final_average_accuracy", "final_forgetting"):
        if not _finite(summary.get(k)):
            problems.append(f"run_summary {k} not a finite number")
    a = read_matrix(os.path.join(result_dir, "global_acc_matrix_post.csv"))
    if len(a) != num_tasks or any(len(r) != num_tasks for r in a):
        problems.append(f"accuracy matrix is {len(a)} rows, expected {num_tasks}x{num_tasks}")
    bounds = (read_json(os.path.join(result_dir, "global_summary.json"), {}) or {}).get("boundaries", [])
    if len(bounds) != num_tasks:
        problems.append(f"global_summary has {len(bounds)} boundaries, expected {num_tasks}")
    if not problems and abs(sum(a[-1]) / num_tasks - summary["final_average_accuracy"]) > 1e-6:
        problems.append("final accuracy disagrees between accuracy matrix and run_summary")
    return problems


def metrics(result_dir):
    """Paper endpoints of one completed run (None where a quantity is not recorded)."""
    a = read_matrix(os.path.join(result_dir, "global_acc_matrix_post.csv"))
    t = len(a)
    summary = read_json(os.path.join(result_dir, "run_summary.json"), {})
    bounds = read_json(os.path.join(result_dir, "global_summary.json"), {})["boundaries"]
    last = bounds[-1]
    out = {
        "final_avg_acc": sum(a[-1]) / t,
        "avg_inc_acc": sum(sum(a[b][:b + 1]) / (b + 1) for b in range(t)) / t,
        "forgetting": last["post"].get("forgetting"),
        "bwt": sum(a[-1][j] - a[j][j] for j in range(t - 1)) / (t - 1) if t > 1 else None,
        "old_acc": last["post"].get("old"),
        "new_acc": last["post"].get("new"),
        "earliest_task_acc": a[-1][0],
        "final_avg_acc_pre": last.get("pre", {}).get("avg_seen"),  # legacy baselines have no pre phase
        "final_avg_acc_post": last["post"].get("avg_seen"),
        "per_task_final": a[-1],
        "acc_after_task": [sum(a[b][:b + 1]) / (b + 1) for b in range(t)],
        "forgetting_after_task": [b["post"].get("forgetting") for b in bounds],
        "wall_seconds": summary.get("wall_seconds"),
        "peak_gpu_mib": summary.get("peak_gpu_allocated_mib"),
        "peak_cpu_rss_mib": summary.get("peak_cpu_rss_mib"),
        "communication_mb": (summary.get("communication") or {}).get("total_mb"),
        "persistent_memory_bytes": summary.get("persistent_historical_memory_bytes"),
    }
    out["old_new_gap"] = (out["new_acc"] - out["old_acc"]
                          if _finite(out["new_acc"]) and _finite(out["old_acc"]) else None)
    diag = os.path.join(result_dir, "diagnostics.jsonl")
    out["calibration_avg_acc"] = None
    if os.path.isfile(diag):
        with open(diag) as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        if rows:
            out["calibration_avg_acc"] = (rows[-1].get("post_calibration") or {}).get("avg_seen")
    out["method_extra"] = {k: v for k, v in summary.items() if k.startswith(("feddms", "can", "lander", "pro"))}
    return out


def pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def _cmdlines():
    out = []
    for p in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            with open(p, "rb") as handle:
                out.append(handle.read().replace(b"\0", b" ").decode(errors="replace"))
        except OSError:
            pass
    return out


# ---------------------------------------------------------------- launcher runs
def attempts(kdir):
    """Attempt folders of one run key, oldest first (run ids sort by start time)."""
    return sorted(d for d in glob.glob(os.path.join(kdir, "*")) if os.path.isfile(os.path.join(d, "status.json")))


def attempt_status(adir, num_tasks):
    st = read_json(os.path.join(adir, "status.json"), {}) or {}
    status = st.get("status", "FAILED")
    if status == "RUNNING" and not (pid_alive(st.get("pid")) or pid_alive(st.get("child_pid"))):
        status = "INTERRUPTED"  # launcher died without recording an end state
    if status == "COMPLETED" and validate_results(find_result_dir(adir), num_tasks):
        status = "FAILED"  # result files changed or were removed after completion
    return status, st


# ---------------------------------------------------------------- historical matrix
def matrix_runs(num_tasks=5):
    """{(dataset, protocol, public method, seed): record} for the exploratory CIFAR-100 matrix."""
    out = {}
    cmd = None
    for mdir in sorted(glob.glob(os.path.join(MATRIX_ROOT, "*"))):
        matrix = os.path.basename(mdir)
        for cfg_path in sorted(glob.glob(os.path.join(mdir, "configs", "*.yaml"))):
            name = os.path.basename(cfg_path)[:-5]  # e.g. B01-shared_dir0.5_K20_T5-s0
            try:
                method, rest = name.split("-", 1)
                setting, seed = rest.rsplit("-s", 1)
            except ValueError:
                continue
            proto = {"shared_dir0.5_K20_T5": "dir05", "shared_dir0.1_K20_T5": "dir01",
                     "shared_iid_K20_T5": "iid"}.get(setting)
            if proto is None:
                continue
            runs = glob.glob(os.path.join(mdir, "runs", f"*_{name}"))
            rdir = runs[0] if runs else None
            done = read_json(os.path.join(rdir, "DONE")) if rdir else None
            if done is not None and done.get("status") == 0 and not validate_results(rdir, num_tasks):
                status = "COMPLETED"
            elif os.path.isfile(os.path.join(mdir, f"{name}.log")):
                cmd = _cmdlines() if cmd is None else cmd
                status = "RUNNING" if any(cfg_path in c for c in cmd) else "INTERRUPTED"
            else:
                continue  # queued in the matrix but never started
            key = ("cifar100", proto, PUBLIC_ID.get(method, method), int(seed))
            out[key] = {"status": status, "source": f"matrix:{matrix}", "result_dir": rdir, "config": cfg_path,
                        "log": os.path.join(mdir, f"{name}.log"), "phase": "exploratory"}
        # runs a live matrix runner has queued but not started yet: it will start them, so they count as RUNNING
        cmd = _cmdlines() if cmd is None else cmd
        if any("feddms_run_matrix.py run" in c and f"--matrix {matrix}" in c for c in cmd):
            manifest = read_json(os.path.join(mdir, "matrix_manifest.json"), {}) or {}
            for method, setting, seed in manifest.get("runs", []):
                proto = {"shared_dir0.5": "dir05", "shared_dir0.1": "dir01", "shared_iid": "iid"}.get(setting)
                key = ("cifar100", proto, PUBLIC_ID.get(method, method), int(seed))
                if proto and key not in out:
                    out[key] = {"status": "RUNNING", "source": f"matrix:{matrix} (queued)", "result_dir": None,
                                "config": None, "log": None, "phase": "exploratory"}
    return out


def load_config(path):
    with open(path) as handle:
        return yaml.safe_load(handle)
