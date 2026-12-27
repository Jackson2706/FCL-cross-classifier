#!/usr/bin/env python3
"""Manual experiment launcher behind run.sh (see docs/RUN_EXPERIMENTS.md). Never starts anything on import.

Each run key (dataset, protocol, method, seed) has a folder
outputs/feddms_runs/<dataset>/<protocol>/<method>/seed_<s>/ holding one sub-folder per attempt
(<run_id>/: status.json, resolved_config.yaml, manifest.json, train.log, the server's result folder)
and, while an attempt is alive, a LOCK file created atomically (O_CREAT|O_EXCL).

Default: launch PENDING keys only. COMPLETED keys are skipped (--rerun starts a new attempt and keeps
the old one); FAILED / INTERRUPTED keys are relaunched with --resume (from the start of training: the
training code has no mid-run checkpoints). Keys already done or running in the historical CIFAR-100
matrix count as COMPLETED / RUNNING, so they are never duplicated.
"""

import argparse
import fcntl
import datetime
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feddms_results as R  # noqa: E402
import feddms_run_matrix as M  # noqa: E402

REPO = R.REPO
# public id -> (internal id in feddms_run_matrix.METHODS, category, name)
REGISTRY = {
    "B01": ("B01", "foundational", "FedAvg, no replay"),
    "A01": ("A01", "foundational", "Uniform generative replay (no KD)"),
    "B03": ("B03", "foundational", "Uniform generative replay + consolidation KD (= F00)"),
    "B02": ("B02", "external", "FedLwF"),
    "B04": ("B04", "external", "AF-FCL (PreciseFCL)"),
    "B05": ("B05", "external", "DGR-FCL (FedDGR)"),
    "B06": ("B06", "external", "TARGET"),
    "B07": ("B07", "external", "LANDER"),
    "B08": ("B08", "external", "MFCL"),
    "B09": ("B09", "external", "CAN (adapted)"),
    "B10": ("B10", "external-reference", "FeDMRA (real exemplars)"),
    "B11": ("B11", "external-reference", "ReSCENE (real-initialised surrogates)"),
    "B12a": ("B12a", "external-reference", "PRO (feature statistics)"),
    "B12b": ("B12b", "external-reference", "PRO-MAX (feature statistics)"),
    "B13": ("B13", "external-reference", "FedCBDR (real exemplars)"),
    "A02": ("A02", "internal-control", "Centralized frozen-probe KD"),
    "A03": ("A03", "internal-control", "Centralized margin projection"),
    "A04": ("A04", "internal-control", "Centralized KL projection (optional: solver cost)"),
    "A05": ("A05", "internal-control", "Uniform personalized projection"),
    "A07": ("A07", "internal-control", "Random stewardship + partitioned replay"),
    "A06": ("A06", "ablation", "Partitioned replay only, conflict-aware assignment (= F10)"),
    "A08": ("A08", "ablation", "Conflict-aware personalized projection, uniform replay (= F01)"),
    "FedDMS": ("Ours", "feddms", "FedDMS (= F11)"),
}
# --all-methods: the 22 methods of the main matrix. A04 only on request (one KL solve took >1 h at 182 probes).
ALL_METHODS = [m for m in REGISTRY if m != "A04"]
PROTOCOL_PINS = ("protocol_sha256_class_order", "protocol_sha256_train_assign")  # identity of the data partition
OPTIONAL_METHODS = {"A04": "one KL projection solve took over 1 h at 182 probes on CIFAR-100 (FEDDMS_STAGE5_6_READY.md)"}
DATASETS = list(M.DATASETS)
PROTOCOLS = list(M.PROTOCOLS)
# smoke: 2 rounds/task, 1 local epoch, tiny generator / consolidation budgets; checks a run finishes, nothing else
SMOKE = dict(global_rounds=2, local_epochs=1, g_steps=20, generated_samples_per_class=10, classifier_epochs=1)
SMOKE_CAPS = {"lander_g_steps": 5, "lander_syn_rounds": 2, "lander_warmup": 1, "lander_student_steps": 5,
              "can_syn_rounds": 2, "can_g_steps": 5, "can_warmup": 1, "can_kd_steps": 5, "fedmra_pim_epochs": 2,
              "rescene_dm_steps": 5, "rescene_server_epochs": 2, "pro_fit_epochs": 1, "pro_rehearsal_epochs": 1}
EXAMPLES = """examples:
  bash run.sh --list-methods | --list-datasets | --list-protocols | --status
  bash run.sh --method B03 --dataset cifar100 --protocol dir05 --seed 0
  bash run.sh --method FedDMS --dataset cifar100 --protocol dir05 --seeds 0,1,2
  bash run.sh --methods B01,B03,FedDMS --dataset cifar100 --protocol dir05 --seeds 0,1,2
  bash run.sh --all-methods --dataset imagenet100_64 --protocol dir05 --seeds 0,1,2 --gpu 0 --jobs 2
  bash run.sh --all-methods --all-datasets --all-protocols --seeds 0,1,2 --dry-run
  bash run.sh --method FedDMS --dataset cifar100 --protocol dir05 --seed 0 --resume
  bash run.sh --all-methods --dataset cifar10 --protocol dir05 --seed 0 --smoke
Full guide: docs/RUN_EXPERIMENTS.md"""
ARTIFACT_FILES = ["run_summary.json", "global_summary.json", "global_acc_matrix_pre.csv", "global_acc_matrix_post.csv",
                  "run_manifest.json", "resolved_config.json", "metrics_summary.json", "boundary_log.json"]


def parse_list(text, allowed, what):
    items = [x.strip() for x in text.split(",") if x.strip()]
    bad = [x for x in items if x not in allowed]
    if bad:
        raise SystemExit(f"unknown {what}: {', '.join(bad)} (choose from {', '.join(allowed)})")
    return items


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wandb_default_mode():
    """online when a credential exists (WANDB_API_KEY or a ~/.netrc entry for a W&B server; never read here)."""
    netrc = os.path.expanduser("~/.netrc")
    # api.wandb.ai, or the CoreWeave-hosted W&B server (api.forge.coreweave.com) used by newer keys
    has_netrc = os.path.isfile(netrc) and any(h in open(netrc).read() for h in ("api.wandb.ai", "coreweave.com"))
    return "online" if os.environ.get("WANDB_API_KEY") or has_netrc else "offline"


def run_name(dataset, protocol, method, seed):
    return f"{dataset}__{protocol}__{method}__s{seed}"


def resolve(dataset, protocol, method, seed, phase, run_id, smoke=False):
    """The full training config of one run (method config + dataset + protocol + seed + bookkeeping)."""
    internal = REGISTRY[method][0]
    _, cfg = M.run_config(internal, f"{dataset}/{protocol}", seed)
    if smoke:
        cfg.update(SMOKE)
        for k, cap in SMOKE_CAPS.items():
            if isinstance(cfg.get(k), (int, float)) and cfg[k] > cap:
                cfg[k] = cap
    name = run_name(dataset, protocol, method, seed)
    cfg["note"] = name
    category = REGISTRY[method][1]
    cfg["wandb"] = dict(
        cfg.get("wandb", {}), enabled=True, mode=os.environ.get("WANDB_MODE") or wandb_default_mode(),
        entity=os.environ.get("WANDB_ENTITY", "jackson2706"), project=os.environ.get("WANDB_PROJECT", "FedDMS"),
        name=name, group=f"{dataset}__{protocol}__{method}", id=f"{name}__{run_id}".replace(".", "").lower()[:120],
        tags=[dataset, protocol, category, phase] + (["smoke"] if smoke else []), job_type=phase,
        artifact_files=ARTIFACT_FILES)
    return cfg


MATERIALIZED_HEADER = ("# Generated by `bash run.sh --materialize` from configs/feddms_v1 (method), configs/datasets,\n"
                       "# configs/protocols and the seed. Reference copy: run.sh resolves the same config at launch\n"
                       "# (adding out_folder, the W&B run id and the launch record). Do not edit; edit the sources.\n")


def materialized_path(dataset, protocol, method, seed):
    return os.path.join(REPO, "configs", "experiments", dataset, protocol, f"{method}__s{seed}.yaml")


def materialized(dataset, protocol, method, seed):
    cfg = resolve(dataset, protocol, method, seed, "exploratory", "RUNID")
    cfg["wandb"]["mode"] = "online"  # set at launch: offline when no credential exists
    return cfg


def key_status(dataset, protocol, method, seed, num_tasks, matrix, root):
    """(status, detail) of one run key."""
    kdir = R.key_dir(dataset, protocol, method, seed, root)
    lock = R.read_json(os.path.join(kdir, "LOCK"))
    if lock and (R.pid_alive(lock.get("pid")) or R.pid_alive(lock.get("child_pid"))):
        return "RUNNING", {"run_id": lock.get("run_id"), "source": "run.sh"}
    if root == R.RUNS_ROOT and (dataset, protocol, method, seed) in matrix:
        rec = matrix[(dataset, protocol, method, seed)]
        if rec["status"] in ("COMPLETED", "RUNNING"):
            return rec["status"], rec
    tries = R.attempts(kdir)
    if not tries:
        rec = matrix.get((dataset, protocol, method, seed)) if root == R.RUNS_ROOT else None
        return (rec["status"], rec) if rec else ("PENDING", {})
    status, st = R.attempt_status(tries[-1], num_tasks)
    return status, dict(st, attempt=tries[-1])


def check_data(dataset):
    spec = M.DATASETS[dataset]
    root = os.path.expanduser(spec["record"]["root"])
    manifest = os.path.join(root, "MANIFEST.json")
    if not os.path.isfile(manifest):
        return f"{root}/MANIFEST.json missing"
    if sha256_file(manifest) != spec["record"]["manifest_sha256"]:
        return f"{manifest} differs from configs/datasets/{dataset}.yaml manifest_sha256"
    n_files = M.DATASETS[dataset]["record"]["num_classes"]
    missing = [c for c in range(n_files) if not os.path.isfile(os.path.join(root, f"{c}.npy"))]
    if missing:
        return f"{len(missing)} class files missing in {root}"
    with open(manifest) as handle:
        digests = json.load(handle).get("files", {})
    changed = [c for c in range(n_files) if sha256_file(os.path.join(root, f"{c}.npy")) != digests.get(f"{c}.npy")]
    return f"{len(changed)} class files in {root} differ from MANIFEST.json (first: {changed[0]}.npy)" if changed \
        else None


def gpu_free_mib(gpu):
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(gpu)],
                             capture_output=True, text=True, timeout=20).stdout
        return int(out.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def disk_free_gib(path):
    return shutil.disk_usage(path).free / 2 ** 30


def acquire_lock(kdir, run_id):
    """Atomic: exactly one launcher can hold a key. A lock left by a dead process is replaced."""
    os.makedirs(kdir, exist_ok=True)
    fd = os.open(kdir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return _acquire_lock(kdir, run_id)
    finally:
        os.close(fd)


def _acquire_lock(kdir, run_id):
    path = os.path.join(kdir, "LOCK")
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            held = R.read_json(path, {}) or {}
            if (not held.get("pid") or held.get("host") not in (None, socket.gethostname())
                    or R.pid_alive(held.get("pid")) or R.pid_alive(held.get("child_pid"))):
                return False
            try:
                os.replace(path, f"{path}.stale.{time.time_ns()}")  # kept for the record
            except FileNotFoundError:  # the previous owner released it
                pass
            continue
        with os.fdopen(fd, "w") as handle:
            json.dump({"pid": os.getpid(), "host": socket.gethostname(), "run_id": run_id,
                       "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, handle)
        return True
    return False


def release_lock(kdir):
    try:
        os.remove(os.path.join(kdir, "LOCK"))
    except FileNotFoundError:
        pass


def registry_event(root, **event):
    os.makedirs(root, exist_ok=True)
    line = json.dumps(dict(event, time=time.strftime("%Y-%m-%dT%H:%M:%S")), default=str) + "\n"
    with open(os.path.join(root, "registry.jsonl"), "a") as handle:  # one write per line: atomic append
        handle.write(line)


def environment_record():
    rec = {"python": sys.version.split()[0], "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
           "host": socket.gethostname()}
    try:
        import torch
        rec.update(torch=torch.__version__, cuda=torch.version.cuda)
    except Exception:  # noqa: BLE001
        pass
    lock = os.path.join(REPO, "requirements.lock")
    rec["env_lock_sha256"] = sha256_file(lock) if os.path.isfile(lock) else None
    return rec


def select(a):
    methods = ALL_METHODS if a.all_methods else parse_list(a.methods or a.method or "", list(REGISTRY), "method")
    datasets = DATASETS if a.all_datasets else parse_list(a.dataset or "", DATASETS, "dataset")
    protocols = PROTOCOLS if a.all_protocols else parse_list(a.protocol or "", PROTOCOLS, "protocol")
    seeds = [int(s) for s in str(a.seeds if a.seeds is not None else a.seed).split(",") if s.strip() != ""] \
        if (a.seeds is not None or a.seed is not None) else []
    for what, val in (("--method/--methods/--all-methods", methods), ("--dataset/--all-datasets", datasets),
                      ("--protocol/--all-protocols", protocols), ("--seed/--seeds", seeds)):
        if not val:
            raise SystemExit(f"missing {what} (see bash run.sh --help)")
    bad = [s for s in seeds if s not in (0, 1, 2)]
    if bad:
        raise SystemExit(f"seeds must be among 0,1,2 (protocol files exist for those): got {bad}")
    # dataset-major, then protocol, seed, method: a complete table per seed first
    return [(d, p, m, s) for d in datasets for p in protocols for s in seeds for m in methods]


def print_status(root, matrix, filt=None):
    counts = {}
    rows = []
    for d in DATASETS:
        for p in PROTOCOLS:
            for m in REGISTRY:
                for s in (0, 1, 2):
                    if filt and (d, p, m, s) not in filt:
                        continue
                    st, det = key_status(d, p, m, s, 5, matrix, root)
                    if not filt and st == "PENDING":
                        counts[st] = counts.get(st, 0) + 1
                        continue
                    counts[st] = counts.get(st, 0) + 1
                    rows.append((d, p, m, s, st, det.get("source") or det.get("run_id") or
                                 os.path.basename(det.get("attempt", "")) or ""))
    for r in rows:
        print(f"  {r[0]:15s} {r[1]:6s} {r[2]:7s} s{r[3]}  {r[4]:12s} {r[5]}")
    print("totals:", ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bash run.sh", formatter_class=argparse.RawDescriptionHelpFormatter,
                                 description="Manual FedDMS experiment launcher (nothing starts without a selection).",
                                 epilog=EXAMPLES)
    ap.add_argument("--list-methods", action="store_true")
    ap.add_argument("--list-datasets", action="store_true")
    ap.add_argument("--list-protocols", action="store_true")
    ap.add_argument("--status", action="store_true", help="status of every started run (with a selection: of those)")
    ap.add_argument("--method"); ap.add_argument("--methods", help="comma-separated")
    ap.add_argument("--all-methods", action="store_true", help=f"the {len(ALL_METHODS)} main-matrix methods (A04 excluded)")
    ap.add_argument("--dataset", help="comma-separated: " + ", ".join(DATASETS))
    ap.add_argument("--all-datasets", action="store_true")
    ap.add_argument("--protocol", help="comma-separated: " + ", ".join(PROTOCOLS))
    ap.add_argument("--all-protocols", action="store_true")
    ap.add_argument("--seed"); ap.add_argument("--seeds", help="comma-separated, e.g. 0,1,2")
    ap.add_argument("--gpu", default=None, help="GPU index (CUDA_VISIBLE_DEVICES); default from --hardware")
    ap.add_argument("--jobs", type=int, default=None, help="concurrent runs on the GPU (default 1)")
    ap.add_argument("--hardware", default="single_gpu", help="configs/hardware/<name>.yaml")
    ap.add_argument("--phase", default="exploratory", choices=["exploratory", "final"],
                    help="label only; 'final' requires a clean git tree")
    ap.add_argument("--resume", action="store_true", help="relaunch FAILED / INTERRUPTED runs (from the start)")
    ap.add_argument("--rerun", action="store_true", help="start a new attempt even for COMPLETED runs")
    ap.add_argument("--smoke", action="store_true", help="tiny budgets, results under outputs/feddms_smoke (never paper results)")
    ap.add_argument("--dry-run", action="store_true", help="resolve, check and print; launch nothing")
    ap.add_argument("--allow-env", action="store_true", help="run outside the feddms conda env")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation before launching")
    ap.add_argument("--materialize", action="store_true",
                    help="write the resolved config of every run (all methods incl. A04, datasets, protocols, seeds) "
                         "to configs/experiments/; launches nothing")
    a = ap.parse_args(argv)

    if a.list_methods:
        for m, (internal, cat, name) in REGISTRY.items():
            extra = f"  [optional: {OPTIONAL_METHODS[m]}]" if m in OPTIONAL_METHODS else ""
            print(f"  {m:7s} {cat:19s} {name}{extra}")
        return 0
    if a.list_datasets:
        for d, spec in M.DATASETS.items():
            r = spec["record"]
            print(f"  {d:15s} {r['num_classes']:4d} classes  {r['image_size']}x{r['image_size']}  "
                  f"T={r['tasks']['num_tasks']} x {r['tasks']['classes_per_task']} classes  {r['root']}")
        return 0
    if a.list_protocols:
        for p, spec in M.PROTOCOLS.items():
            print(f"  {p:6s} {spec['allocation']:9s} alpha={spec['alpha']}  K={spec['num_clients']}  "
                  f"participation={spec['participation']}  seeds={spec['seeds']}")
        return 0

    if a.materialize:
        n = 0
        for d in DATASETS:
            for p in PROTOCOLS:
                for m in REGISTRY:
                    for s in (0, 1, 2):
                        path = materialized_path(d, p, m, s)
                        os.makedirs(os.path.dirname(path), exist_ok=True)
                        with open(path, "w") as handle:
                            handle.write(MATERIALIZED_HEADER)
                            yaml.safe_dump(materialized(d, p, m, s), handle, sort_keys=False)
                        n += 1
        print(f"wrote {n} configs under configs/experiments/")
        return 0
    root = os.path.join(REPO, "outputs", "feddms_smoke") if a.smoke else R.RUNS_ROOT
    matrix = R.matrix_runs() if not a.smoke else {}
    selection_given = any([a.method, a.methods, a.all_methods])
    if a.status:
        print_status(root, matrix, set(select(a)) if selection_given else None)
        return 0
    if not selection_given:
        ap.print_help()
        return 0

    hw = yaml.safe_load(open(os.path.join(REPO, "configs", "hardware", f"{a.hardware}.yaml")))
    jobs = max(1, a.jobs if a.jobs is not None else int(hw["jobs"]))
    gpu = str(a.gpu if a.gpu is not None else hw["gpu"])
    runs = select(a)
    phase = "smoke" if a.smoke else a.phase
    commit, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))
    problems = []
    if phase == "final" and dirty:
        problems.append("--phase final needs a clean git tree (commit first)")
    env = os.environ.get("CONDA_DEFAULT_ENV")
    if env != "feddms" and not a.allow_env:
        problems.append(f"conda env is {env!r}: run 'conda activate feddms' (or pass --allow-env)")
    data_problem = {d: check_data(d) for d in {r[0] for r in runs}}

    plan, counts = [], {}
    for d, p, m, s in runs:
        st, det = key_status(d, p, m, s, 5, matrix, root)
        if data_problem[d]:
            st, det = "BLOCKED", {"reason": data_problem[d]}
        action = ("launch" if st == "PENDING" or (a.resume and st in ("FAILED", "INTERRUPTED"))
                  or (a.rerun and st in ("COMPLETED", "FAILED", "INTERRUPTED")) else "skip")
        counts[(st, action)] = counts.get((st, action), 0) + 1
        plan.append((d, p, m, s, st, action, det))
    print(f"selection: {len(runs)} runs  |  phase {phase}  |  GPU {gpu}  |  jobs {jobs}  |  commit {commit[:10]}"
          f"{' (dirty tree)' if dirty else ''}")
    for d, p, m, s, st, action, det in plan:
        note = det.get("reason") or det.get("source") or ""
        print(f"  {action:6s} {run_name(d, p, m, s):42s} {st:12s} {note}")
    print("summary:", ", ".join(f"{st}->{act} {n}" for (st, act), n in sorted(counts.items())))
    for m in sorted({r[2] for r in runs} & set(OPTIONAL_METHODS)):
        print(f"note: {m} is optional: {OPTIONAL_METHODS[m]}")
    free_gpu, free_disk = gpu_free_mib(gpu), disk_free_gib(REPO)
    print(f"GPU {gpu} free: {free_gpu} MiB (need {hw['min_free_gpu_mib']} per launch)  |  disk free: {free_disk:.0f} GiB "
          f"(need {hw['min_free_disk_gib']})")
    todo = [r for r in plan if r[5] == "launch"]
    # resolve every config now: a bad combination fails before anything starts
    for d, p, m, s, *_ in todo:
        resolve(d, p, m, s, phase, "dryrun", a.smoke)
    if a.dry_run:
        print(f"dry run: {len(todo)} would launch; nothing started.")
        return 0
    if problems:
        raise SystemExit("refusing to launch:\n  " + "\n  ".join(problems))
    if not todo:
        print("nothing to launch.")
        return 0
    if free_disk < hw["min_free_disk_gib"]:
        raise SystemExit(f"only {free_disk:.0f} GiB free on disk; need {hw['min_free_disk_gib']}")
    if not a.yes and sys.stdin.isatty():
        if input(f"launch {len(todo)} run(s) with {jobs} job(s) on GPU {gpu}? [y/N] ").strip().lower() != "y":
            print("aborted; nothing started.")
            return 1
    return launch(todo, root, jobs, gpu, hw, phase, commit, dirty, a.smoke)


def launch(todo, root, jobs, gpu, hw, phase, commit, dirty, smoke, make_cmd=None, poll=5.0, resolver=None):
    resolver = resolver or resolve  # FedDMS v2 passes its own config resolver (scripts/feddms_v2_launch.py)
    threads = str(max(1, (os.cpu_count() or 1) // jobs))
    base_env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CUBLAS_WORKSPACE_CONFIG=":4096:8",
                    PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads,
                    OPENBLAS_NUM_THREADS=threads)
    env_rec = environment_record()
    running = {}  # pid -> (proc, key info)
    failures = []
    stop = {"flag": False}

    def on_signal(signum, _frame):
        stop["flag"] = True
        print(f"\nsignal {signum}: stopping {len(running)} run(s); they will be marked INTERRUPTED", flush=True)
        for proc, _ in running.values():
            if proc.poll() is None:
                proc.terminate()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    def finish(proc, info):
        kdir, adir, st, log = info
        log.close()
        rc = proc.returncode
        problems = R.validate_results(R.find_result_dir(adir), 5) if rc == 0 else []
        if rc == 0 and not problems:
            status = "COMPLETED"
        elif rc < 0 or stop["flag"]:
            status = "INTERRUPTED"
        else:
            status = "FAILED"
        st.update(status=status, exit_code=rc, ended=time.strftime("%Y-%m-%dT%H:%M:%S"),
                  seconds=time.time() - st["_t0"], validation_problems=problems)
        R.write_json_atomic(os.path.join(adir, "status.json"), {k: v for k, v in st.items() if k != "_t0"})
        release_lock(kdir)
        registry_event(root, event="end", run=st["name"], run_id=st["run_id"], status=status, exit_code=rc)
        print(f"{status}: {st['name']} (exit {rc}){' ' + '; '.join(problems) if problems else ''}", flush=True)
        if status == "FAILED":
            failures.append(st["name"])

    def reap():
        for pid, (proc, info) in list(running.items()):
            if proc.poll() is not None:
                running.pop(pid)
                finish(proc, info)

    for d, p, m, s, *_ in todo:
        if stop["flag"]:
            break
        while len(running) >= jobs and not stop["flag"]:
            reap()
            time.sleep(poll)
        # wait for GPU memory (other users, the other jobs warming up), then disk check
        waited = 0
        while not stop["flag"]:
            free = gpu_free_mib(gpu)
            if free is None or free >= hw["min_free_gpu_mib"]:
                break
            if waited % 300 == 0:
                print(f"waiting: GPU {gpu} has {free} MiB free, need {hw['min_free_gpu_mib']}", flush=True)
            reap()
            time.sleep(3 * poll)
            waited += 15
        if stop["flag"]:
            break
        if disk_free_gib(REPO) < hw["min_free_disk_gib"]:
            print(f"stopping launches: disk below {hw['min_free_disk_gib']} GiB", flush=True)
            break
        run_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + os.urandom(3).hex()  # sorts by start time
        kdir = R.key_dir(d, p, m, s, root)
        if not acquire_lock(kdir, run_id):
            print(f"skip (another launcher holds it): {run_name(d, p, m, s)}", flush=True)
            continue
        adir = os.path.join(kdir, run_id)
        os.makedirs(adir)
        cfg = resolver(d, p, m, s, phase, run_id, smoke)
        cfg["out_folder"] = os.path.relpath(adir, REPO)
        if "target_syn_dir" in cfg:  # TARGET's synthetic images live with the attempt
            cfg["target_syn_dir"] = os.path.relpath(os.path.join(adir, "target_syn"), REPO)
        sci = R.scientific_hash(cfg)
        cfg["launch"] = {"run_key": [d, p, m, s], "run_id": run_id, "phase": phase, "git_commit": commit,
                         "git_dirty": dirty, "scientific_config_sha256": sci,
                         "dataset_manifest_sha256": M.DATASETS[d]["record"]["manifest_sha256"],
                         **{k: cfg[k] for k in PROTOCOL_PINS}}
        cfg_path = os.path.join(adir, "resolved_config.yaml")
        with open(cfg_path, "w") as handle:
            yaml.safe_dump(cfg, handle, sort_keys=False)
        name = cfg["note"]
        cmd = make_cmd(cfg_path) if make_cmd else [sys.executable, "-B", "system/main.py", "--cfp", cfg_path]
        st = {"name": name, "run_id": run_id, "key": [d, p, m, s], "status": "RUNNING", "pid": os.getpid(),
              "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "command": " ".join(cmd), "_t0": time.time()}
        manifest = dict(cfg["launch"], config_sha256=sha256_file(cfg_path), command=cmd, gpu=gpu, jobs=jobs,
                        gpu_name=subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", gpu],
                                                capture_output=True, text=True).stdout.strip(),
                        environment=env_rec, wandb={k: cfg["wandb"][k] for k in ("entity", "project", "name", "group", "id")})
        R.write_json_atomic(os.path.join(adir, "manifest.json"), manifest)
        R.write_json_atomic(os.path.join(adir, "status.json"), {k: v for k, v in st.items() if k != "_t0"})
        log = open(os.path.join(adir, "train.log"), "w")
        proc = subprocess.Popen(cmd, cwd=REPO, env=base_env, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)  # Ctrl-C reaches the launcher only
        st["child_pid"] = proc.pid
        lock = R.read_json(os.path.join(kdir, "LOCK"), {})
        R.write_json_atomic(os.path.join(kdir, "LOCK"), dict(lock, child_pid=proc.pid))  # orphaned child still holds it
        R.write_json_atomic(os.path.join(adir, "status.json"), {k: v for k, v in st.items() if k != "_t0"})
        registry_event(root, event="start", run=name, run_id=run_id, child_pid=proc.pid)
        print(f"started: {name}  run_id {run_id}  log {os.path.relpath(adir, REPO)}/train.log", flush=True)
        running[proc.pid] = (proc, (kdir, adir, st, log))
    while running:
        reap()
        time.sleep(poll)
    if failures:
        print(f"{len(failures)} failed: {', '.join(failures)}. Inspect train.log; relaunch with --resume.")
        return 1
    return 130 if stop["flag"] else 0


if __name__ == "__main__":
    sys.exit(main())
