"""FedDMS v2 paper campaign behind run.sh: registry expansion, seed-first scheduling, status and collection.

    ./run.sh --all --seed 0,1,2 [--dry-run | --resume] [--jobs 1|2]
    ./run.sh --suite main|memory|stewardship|reconstruction|sensitivity --seed 0 [--method ..] [--dataset ..]
    ./run.sh --status [--seed 0]      ./run.sh --collect --seed 0,1,2      ./run.sh --list
    ./run.sh --priority|--remaining|--stage 1..5 [--dry-run] [--jobs 1|2]
    ./run.sh --extra a2|feat-f|clif|can|capacity|lander-r3 [--dry-run]

Single source of truth: configs/paper_v2/registry.yaml (+ baselines.yaml for readiness). A run is one
(scientific config sha256, seed); suites sharing a config share the run. Seeds execute strictly in the requested
order: a seed starts only when every required run of the previous seed is COMPLETED and verified. Within a seed,
stages A..E run in order, then seed-level collection (F). Nothing starts on import or with --dry-run.
Results: results/paper_v2/seed_<s>/runs/<display name>/<run_id>/ (manifest.json, status.json, train.log, results).
"""

import argparse
from contextlib import contextmanager
import datetime
import fcntl
import json
import math
import os
import re
import signal
import subprocess
import sys
import time

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feddms_launch as L  # noqa: E402
import feddms_results as R  # noqa: E402
import feddms_v2_launch as V  # noqa: E402

REPO = R.REPO
REG = yaml.safe_load(open(os.path.join(REPO, "configs", "paper_v2", "registry.yaml")))
READY = yaml.safe_load(open(os.path.join(REPO, "configs", "paper_v2", "baselines.yaml")))["methods"]
ROOT = os.path.join(REPO, REG["results_root"])
SUITES = list(REG["suites"])
STAGES = "ABCDE"
OOM = re.compile(r"CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED")
REUSE_ROOTS = [os.path.join(REPO, "outputs", "feddms_v2_runs")]  # earlier v2 launcher attempts (hash-checked)


# ---------------------------------------------------------------- seeds
def parse_seeds(text):
    """'0,1,2' -> [0, 1, 2]; rejects empty, non-integer, negative and duplicate entries."""
    parts = [p.strip() for p in str(text).split(",")]
    if not parts or any(not re.fullmatch(r"\d+", p) for p in parts):
        raise ValueError(f"--seed must be comma-separated non-negative integers, got {text!r}")
    seeds = [int(p) for p in parts]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"--seed has duplicates: {text!r}")
    return seeds


# --------------------------------------------------------------- configs
def base_config(base, dataset, protocol, seed):
    path = os.path.join(REPO, "configs", "experiments", dataset, protocol, f"{base}__s{seed}.yaml")
    if not os.path.isfile(path):
        raise SystemExit(f"missing verified baseline config {os.path.relpath(path, REPO)}")
    cfg = yaml.safe_load(open(path))
    for k in V.OWN:
        cfg.pop(k, None)
    return cfg


def resolve(method, dataset, protocol, seed, memory, cell=None, vary=None):
    """Complete scientific config of one paper run (no bookkeeping)."""
    spec = REG["methods"][method]
    cell = cell or spec.get("cell")
    if cell:
        cfg = V.v2_config(cell, dataset, protocol, seed, memory, (vary or {}).get("v2_concentration",
                                                                                    V.DEFAULT_CONC))
        cfg.update({k: v for k, v in (vary or {}).items() if k != "v2_concentration"})
    else:
        cfg = base_config(spec["base"], dataset, protocol, seed)
        cfg.update(spec.get("set", {}))
        if not spec.get("synthetic"):
            K, T = int(cfg["num_clients"]), int(cfg["num_tasks"])
            # matched memory: M real exemplars per client in total over the T-1 selecting boundaries
            cfg.update(cbdr_per_task=K * memory // (T - 1), cbdr_client_cap=memory, clif_per_task=memory // (T - 1))
    cfg["paper_protocol_version"] = REG["protocol_version"]
    return cfg


def variant(method, cfg, vary):
    if method in ("FedDMS", "UniformReplay") and cfg.get("algorithm") == "FedDMSv2":
        lab = REG["labels"]
        if cfg["method_id"] == "V2-R31":
            v = "Full"
        elif cfg["method_id"] == "V2-F00" and method == "UniformReplay":
            v = "Main"
        else:
            rec = "Rec" if cfg.get("v2_reconstruction", "off") != "off" else "NoRec"
            v = f"{lab['assignment'][cfg['v2_assignment']]}-{lab['aggregation'][cfg['v2_aggregation']]}-{rec}"
        for k, val in (vary or {}).items():
            v += f"_{lab['sensitivity'][k]}{val:g}"
        return v
    return "Main"


def display_name(run):
    """{Method}_{Dataset}_{Protocol}_{M<mem>|Syn<n>}_{Variant}_S{seed}, built from the resolved config."""
    cfg, spec = run["cfg"], REG["methods"][run["method"]]
    budget = f"Syn{cfg[spec['synthetic']]}" if spec.get("synthetic") else f"M{run['memory']}"
    return "_".join([run["method"], REG["datasets"][run["dataset"]]["name"], REG["protocols"][run["protocol"]], budget,
                     run["variant"], f"S{run['seed']}"])


# ------------------------------------------------------------------ plan
def expand(seeds, suites=None, methods=None, datasets=None, protocols=None, memories=None):
    """Deduplicated runs in execution order: seed, then stage, then first request."""
    runs, order = {}, 0
    for seed in seeds:
        for suite in suites or SUITES:
            for entry in REG["suites"][suite]:
                requests = []
                cells = entry.get("cells")
                for m in entry.get("methods", []):
                    requests.append((m, None))
                for c in cells or []:
                    requests.append(("FedDMS", c))
                varies = [None] + [{k: v} for k, vals in entry.get("vary", {}).items() for v in vals]
                for (m, cell) in requests:
                    if methods and m not in methods and not (cell and "FedDMS" in methods):
                        continue
                    for d in entry["datasets"]:
                        if datasets and d not in datasets:
                            continue
                        for p in entry["protocols"]:
                            if protocols and p not in protocols:
                                continue
                            for mem in entry.get("memory", [REG["datasets"][d]["memory"]]):
                                if memories and mem not in memories:
                                    continue
                                for vary in varies:
                                    cfg = resolve(m, d, p, seed, mem, cell, vary)
                                    ident = (R.scientific_hash(cfg), seed)
                                    method = "UniformReplay" if cfg.get("method_id") == "V2-F00" else m
                                    if ident not in runs:
                                        order += 1
                                        run = dict(seed=seed, method=method, dataset=d, protocol=p, memory=mem,
                                                   cell=cfg.get("method_id"), vary=vary, cfg=cfg, sci=ident[0],
                                                   suites=[], stage=entry["stage"], order=order)
                                        run["variant"] = variant(method, cfg, vary)
                                        run["name"] = display_name(run)
                                        runs[ident] = run
                                    run = runs[ident]
                                    if suite not in run["suites"]:
                                        run["suites"].append(suite)
                                    run["stage"] = min(run["stage"], entry["stage"])
    return sorted(runs.values(), key=lambda r: (seeds.index(r["seed"]), r["stage"], r["order"]))


def run_dir(run, root=ROOT):
    return os.path.join(root, f"seed_{run['seed']}", "runs", run["name"])


# --------------------------------------------------------------- readiness
def readiness(method):
    """None when the method may run, else why not (baselines.yaml status + required assets)."""
    info = READY.get(method, {})
    if info.get("status") == "blocked":
        return f"blocked: {info.get('reason', 'see configs/paper_v2/baselines.yaml')}"
    for asset in info.get("assets", []):
        path = os.path.join(REPO, asset["path"])
        if not os.path.isfile(path) or L.sha256_file(path) != asset["sha256"]:
            return f"asset missing or changed: {asset['path']}"
    return None


# ---------------------------------------------------------------- status
def attempts(rdir):
    if not os.path.isdir(rdir):
        return []
    return sorted(os.path.join(rdir, a) for a in os.listdir(rdir) if os.path.isdir(os.path.join(rdir, a)))


def paper_problems(rdir, num_tasks):
    """Shared result checks plus the paper matrix (seen-masked, post-boundary): finite, lower-triangular, one row per
    task. Unreadable or malformed output is a problem, never an exception."""
    problems = R.validate_results(rdir, num_tasks)
    try:
        import feddms_paper_collect as C
        A = C.read_matrix(os.path.join(rdir, "global_acc_matrix_post_seen_masked.csv")) if rdir else None
        ok = bool(A) and len(A) == num_tasks and all(len(A[t]) == t + 1 and all(map(math.isfinite, A[t]))
                                                     for t in range(num_tasks))
    except (OSError, ValueError):
        ok = False
    return problems + ([] if ok else ["paper matrix global_acc_matrix_post_seen_masked.csv missing or invalid"])


def verified(adir, num_tasks):
    st = R.read_json(os.path.join(adir, "status.json"), {}) or {}
    return st.get("status") == "COMPLETED" and not paper_problems(R.find_result_dir(adir), num_tasks)


def reusable(run):
    """A COMPLETED, result-valid attempt of an earlier launcher with the same scientific config sha256 and seed."""
    num_tasks = int(run["cfg"]["num_tasks"])
    for root in REUSE_ROOTS:
        base = os.path.join(root, run["dataset"], run["protocol"])
        if not os.path.isdir(base):
            continue
        for key in os.listdir(base):
            for adir in attempts(os.path.join(base, key, f"seed_{run['seed']}")):
                path = os.path.join(adir, "resolved_config.yaml")
                if not os.path.isfile(path):
                    continue
                cfg = yaml.safe_load(open(path))
                cfg.pop("mechanisms", None)
                cfg["paper_protocol_version"] = REG["protocol_version"]
                launch = cfg.get("launch", {})
                if (R.scientific_hash(cfg) == run["sci"] and launch.get("run_key", [None] * 4)[3] == run["seed"]
                        and all(launch.get(k) == run["cfg"][k] for k in L.PROTOCOL_PINS)
                        and verified(adir, num_tasks)
                        and V.evidence_problem(adir, V.resolve(run["dataset"], run["protocol"], key, run["seed"],
                                                               "exploratory", "check"), "exploratory")[0] is None):
                    return adir  # reused exploratory-phase attempt: reported as such by --status
    return None


def status(run, root=ROOT):
    """(status, detail): pending | running | completed | failed | interrupted | blocked."""
    why = readiness(run["method"])
    if why:
        return "blocked", why
    rdir = run_dir(run, root)
    lock = R.read_json(os.path.join(rdir, "LOCK"), None)
    if lock and (R.pid_alive(lock.get("pid")) or R.pid_alive(lock.get("child_pid"))):
        return "running", lock.get("run_id", "")
    last = None
    review = None
    for adir in reversed(attempts(rdir)):
        man = R.read_json(os.path.join(adir, "manifest.json"), {}) or {}
        exact = man.get("scientific_config_sha256") == run["sci"]
        needs_evidence = "implementation" in man or run["cfg"].get("baseline_revision") == 3
        if not exact:
            from feddms_remaining import older_baseline
            needs_evidence = older_baseline(run, adir)
        if not exact and not needs_evidence:
            continue  # an attempt of another config version is never evidence for this one
        st = (R.read_json(os.path.join(adir, "status.json"), {}) or {}).get("status", "INTERRUPTED")
        if st == "COMPLETED" and needs_evidence:
            from feddms_remaining import evidence, worker_matches
            problems = evidence(run, adir)
            if not problems and worker_matches(run, adir, man):
                return "completed", adir
            review = review or f"{adir}: " + "; ".join(problems or ["different or unverified training revision"])
            continue
        if verified(adir, int(run["cfg"]["num_tasks"])):
            return "completed", adir
        last = last or ("failed" if st == "FAILED" else "interrupted", adir)  # RUNNING without a live lock
    if review:
        return "blocked", review
    old = reusable(run)
    if old:
        return "completed", old
    return last or ("pending", "")


# --------------------------------------------------------------- W&B
def wandb_block(run, run_id, mode):
    w, c = REG["wandb"], run["cfg"]
    tags = [f"method:{run['method']}", f"dataset:{REG['datasets'][run['dataset']]['name']}",
            f"protocol:{REG['protocols'][run['protocol']]}", f"seed:{run['seed']}", f"variant:{run['variant']}",
            f"protocol-version:{REG['protocol_version']}", "precision:fp32"] + [f"suite:{s}" for s in run["suites"]]
    if not REG["methods"][run["method"]].get("synthetic"):
        tags.append(f"memory:{run['memory']}")
    slug = re.sub(r"[^a-z0-9_-]", "", run["name"].lower().replace(".", "p"))
    return dict(c.get("wandb", {}), enabled=True, mode=mode, entity=w["entity"], project=w["project"],
                name=run["name"], group=w["group"].format(seed=run["seed"]), id=f"{slug}__{run_id}"[:120],
                tags=tags, job_type="paper", artifact_files=[f for f in L.ARTIFACT_FILES if f != "resolved_config.json"])


# ------------------------------------------------------------- admission
def footprint(run):
    """(estimated peak MiB or None if unknown, exclusive)."""
    res = REG["resources"]
    est = (res["vram_mib"].get(run["method"]) or {}).get(run["dataset"])
    return est, run["method"] in res["exclusive"] or est is None


def admit(run, running, jobs, free_mib, alone=False, warm=True):
    """May ``run`` start now next to the scheduler's ``running`` runs (dicts with their own ``alone`` flag), with
    ``free_mib`` free on the GPU? ``warm``: every running job is past its warm-up, so free_mib shows its peak."""
    if len(running) >= jobs:
        return False
    est, exclusive = footprint(run)
    if exclusive or alone:
        return not running
    if any(footprint(r)[1] or r.get("_alone") for r in running) or (running and not warm):
        return False
    if free_mib is None:
        return not running
    return free_mib - est >= REG["resources"]["headroom_mib"]


# ------------------------------------------------------------- execution
def new_run_id():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + os.urandom(3).hex()


@contextmanager
def dispatch_lock(root):
    """Only one paper dispatcher may own this results root at a time."""
    os.makedirs(root, exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True
    finally:
        os.close(fd)


def start(run, root, gpu, jobs, commit, dirty, spawn, recheck=None):
    """Lock, write the attempt (config, manifest, status) atomically and spawn main.py. None if locked elsewhere."""
    rdir = run_dir(run, root)
    run_id = new_run_id()
    if not L.acquire_lock(rdir, run_id):
        return None
    adir = os.path.join(rdir, run_id)
    try:
        if recheck is not None and not recheck(run, rdir):
            L.release_lock(rdir)
            return None
        return _start_locked(run, gpu, jobs, commit, dirty, spawn, rdir, run_id, adir)
    except BaseException as error:
        try:
            if os.path.isdir(adir):
                R.write_json_atomic(os.path.join(adir, "status.json"), {
                    "status": "FAILED", "run_id": run_id, "launch_error": str(error), "ended": time.time(),
                })
        finally:
            L.release_lock(rdir)
        raise


def _start_locked(run, gpu, jobs, commit, dirty, spawn, rdir, run_id, adir):
    os.makedirs(adir)
    cfg = dict(run["cfg"], note=run["name"], out_folder=os.path.relpath(adir, REPO))
    cfg["wandb"] = wandb_block(run, run_id, os.environ.get("WANDB_MODE") or L.wandb_default_mode())
    cfg["launch"] = {"run_key": [run["dataset"], run["protocol"], run["name"], run["seed"]], "run_id": run_id,
                     "phase": "paper", "git_commit": commit, "git_dirty": dirty,
                     "scientific_config_sha256": run["sci"], **{k: cfg[k] for k in L.PROTOCOL_PINS}}
    if "implementation" in run:
        cfg["launch"]["implementation"] = run["implementation"]
    if "worker_git_diff_sha256" in run:
        cfg["launch"]["worker_git_diff_sha256"] = run["worker_git_diff_sha256"]
    path = os.path.join(adir, "resolved_config.yaml")
    with open(path, "w") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)
    cmd = [sys.executable, "-B", "system/main.py", "--cfp", path]
    R.write_json_atomic(os.path.join(adir, "manifest.json"), dict(
        cfg["launch"], name=run["name"], method=run["method"], cell=run["cell"], suites=run["suites"],
        stage=run["stage"], memory=run["memory"], vary=run["vary"], config_sha256=L.sha256_file(path), command=cmd,
        gpu=gpu, jobs=jobs, protocol_version=REG["protocol_version"], baseline=READY.get(run["method"], {}).get("source"),
        wandb={k: cfg["wandb"][k] for k in ("entity", "project", "name", "group", "id")}))
    proc = spawn(cmd, adir)
    try:
        R.write_json_atomic(os.path.join(rdir, "LOCK"), dict(R.read_json(os.path.join(rdir, "LOCK"), {}) or {},
                                                             child_pid=proc.pid))
        R.write_json_atomic(os.path.join(adir, "status.json"), {
            "status": "RUNNING", "run_id": run_id, "pid": os.getpid(), "child_pid": proc.pid, "started": time.time(),
        })
    except BaseException:
        _signal_group(proc, signal.SIGKILL)
        proc.wait()
        raise
    return {"run": run, "proc": proc, "adir": adir, "rdir": rdir}


def finish(job, stopping, validate=None):
    rc, adir = job["proc"].returncode, job["adir"]
    log = os.path.join(adir, "train.log")
    oom = rc != 0 and os.path.isfile(log) and bool(OOM.search(open(log, errors="replace").read()[-200000:]))
    problems = [] if rc != 0 else (
        validate(job["run"], adir) if validate else paper_problems(
            R.find_result_dir(adir), int(job["run"]["cfg"]["num_tasks"]))
    )
    st = "COMPLETED" if rc == 0 and not problems else "INTERRUPTED" if (rc < 0 or stopping) else "FAILED"
    R.write_json_atomic(os.path.join(adir, "status.json"), dict(
        R.read_json(os.path.join(adir, "status.json"), {}) or {}, status=st, exit_code=rc, oom=oom,
        ended=time.time(), validation_problems=problems))
    L.release_lock(job["rdir"])
    return st, oom


def popen(gpu, jobs):
    threads = str(max(1, (os.cpu_count() or 1) // jobs))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
               WANDB_CONSOLE="off", WANDB__DISABLE_META="true", WANDB_DISABLE_GIT="true", WANDB_DISABLE_CODE="true")

    def spawn(cmd, adir):
        with open(os.path.join(adir, "train.log"), "w") as log:
            return subprocess.Popen(cmd, cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
    return spawn


def run_seed(todo, root, jobs, gpu, commit, dirty, spawn, free_mib, poll=5.0, log=print, stop=None):
    """Execute one seed's runs (stage order, admission control, OOM retry). Returns {name: final status}."""
    stop = stop if stop is not None else {"flag": False}
    queue = [(r, False) for r in todo]  # (run, alone)
    retries = {r["name"]: dict(REG["resources"]["retries"]) for r in todo}
    running, final, waited = [], {}, {}
    while (queue or running) and not stop["flag"]:
        for job in list(running):
            if job["proc"].poll() is None:
                continue
            running.remove(job)
            st, oom = finish(job, stop["flag"])
            name = job["run"]["name"]
            kind = "oom" if oom else "other"
            if st == "FAILED" and retries[name][kind] > 0:
                retries[name][kind] -= 1
                queue.insert(0, (job["run"], True))  # an OOM retry runs alone; the config is unchanged
                log(f"retry ({kind}): {name}")
                continue
            final[name] = st.lower()
            log(f"{st}: {name}")
        if queue:
            run, alone = queue[0]
            # head of line: a later run never overtakes an earlier stage
            warm = all(time.time() - j["t0"] >= REG["resources"]["warmup_seconds"] for j in running)
            if admit(run, [dict(j["run"], _alone=j["alone"]) for j in running], jobs, free_mib(gpu), alone, warm):
                queue.pop(0)
                job = start(run, root, gpu, jobs, commit, dirty, spawn)
                if job is None:
                    final[run["name"]] = "running"  # another launcher holds it
                    log(f"skip (locked elsewhere): {run['name']}")
                else:
                    job.update(alone=alone, t0=time.time())
                    running.append(job)
                    log(f"started: {run['name']}  {os.path.relpath(job['adir'], REPO)}")
                continue
            if not running and time.time() - waited.setdefault(run["name"], time.time()) > 600:
                log(f"waiting: {run['name']} needs ~{footprint(run)[0]} MiB + headroom; GPU has {free_mib(gpu)} free")
                waited[run["name"]] = time.time()
        time.sleep(poll)
    for job in running:  # stopping: only the scheduler's own children (each leads its own session)
        if job["proc"].poll() is None:
            _signal_group(job["proc"], signal.SIGTERM)
    for job in running:
        try:
            job["proc"].wait(timeout=120)
        except subprocess.TimeoutExpired:
            _signal_group(job["proc"], signal.SIGKILL)
            job["proc"].wait()
        final[job["run"]["name"]] = finish(job, True)[0].lower()
    return final


def _signal_group(proc, sig):
    """Signal the process group of a child this scheduler started (start_new_session=True), workers included."""
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError):
        proc.send_signal(sig) if hasattr(proc, "send_signal") else proc.terminate()


def write_queue(seed, runs, root, extra=None):
    path = os.path.join(root, f"seed_{seed}")
    os.makedirs(path, exist_ok=True)
    rows = []
    for r in runs:
        st, det = status(r, root)
        rows.append(dict(name=r["name"], method=r["method"], dataset=r["dataset"], protocol=r["protocol"],
                         memory=r["memory"], cell=r["cell"], vary=r["vary"], suites=r["suites"], stage=r["stage"],
                         scientific_config_sha256=r["sci"], status=st, detail=os.path.relpath(det, REPO)
                         if det.startswith(REPO) else det))
    R.write_json_atomic(os.path.join(path, "queue_state.json"), dict(extra or {}, seed=seed, runs=rows,
                                                                    updated=time.time()))
    return rows


def campaign(runs, seeds, root, jobs, gpu, resume, spawn, free_mib, collect, log=print, poll=5.0):
    """Strict seed-first execution. Returns 0 when every requested seed completed, else 1 (blocking report)."""
    commit, dirty = L.git("rev-parse", "HEAD"), bool(L.git("status", "--porcelain", "--untracked-files=no"))
    stop = {"flag": False}

    def on_signal(signum, _frame):
        stop["flag"] = True
        log(f"signal {signum}: stopping the scheduler's own runs")
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    for seed in seeds:
        mine = [r for r in runs if r["seed"] == seed]
        states = {r["name"]: status(r, root) for r in mine}
        todo = [r for r in mine if states[r["name"]][0] == "pending"
                or (resume and states[r["name"]][0] in ("failed", "interrupted"))]
        blocked = [r for r in mine if states[r["name"]][0] == "blocked"]
        if blocked:
            write_queue(seed, mine, root, {"blocking": [r["name"] for r in blocked]})
            log(f"seed {seed} blocked: {len(blocked)} run(s) not ready (see --status); nothing started")
            return 1
        log(f"seed {seed}: {len(todo)} to run, {sum(s[0] == 'completed' for s in states.values())} completed")
        run_seed(todo, root, jobs, gpu, commit, dirty, spawn, free_mib, poll, log, stop)
        rows = write_queue(seed, mine, root)
        bad = [r["name"] for r in rows if r["status"] != "completed"]
        if bad or stop["flag"]:
            R.write_json_atomic(os.path.join(root, f"seed_{seed}", "blocking_report.json"),
                                {"seed": seed, "not_completed": bad, "time": time.time()})
            log(f"seed {seed} incomplete ({len(bad)} runs: {', '.join(bad[:5])}...); later seeds not started. "
                f"Fix, then rerun with --resume.")
            return 1
        collect([seed])
    collect(seeds)
    return 0


# ------------------------------------------------------------------- CLI
def build(a, ap):
    try:
        seeds = parse_seeds(a.seed if a.seed is not None else "0")
    except ValueError as e:
        ap.error(str(e))
    suites = SUITES if a.all else [s.strip() for s in a.suite.split(",")] if a.suite else None
    for s in suites or []:
        if s not in SUITES:
            ap.error(f"unknown suite {s!r} (choose from {', '.join(SUITES)})")
    names = {v["name"].lower(): k for k, v in REG["datasets"].items()}
    names.update({k: k for k in REG["datasets"]})
    pmap = {v.lower(): k for k, v in REG["protocols"].items()}
    pmap.update({k: k for k in REG["protocols"]})

    def pick(text, table, what):
        if not text:
            return None
        out = []
        for x in text.split(","):
            if x.lower() not in table:
                ap.error(f"unknown {what} {x!r}")
            out.append(table[x.lower()])
        return out
    methods = None
    if a.method:
        methods = [m.strip() for m in a.method.split(",")]
        for m in methods:
            if m not in REG["methods"]:
                ap.error(f"unknown method {m!r} (choose from {', '.join(REG['methods'])})")
    memories = [int(x) for x in a.memory.split(",")] if a.memory else None
    return seeds, expand(seeds, suites, methods, pick(a.dataset, names, "dataset"), pick(a.protocol, pmap, "protocol"),
                         memories)


def validate(run):
    """main.py's checks without building anything."""
    sys.path.insert(0, os.path.join(REPO, "system"))
    import types
    from flcore.common import protocol
    cfg = run["cfg"]
    if cfg.get("algorithm") == "FedDMSv2":
        V.validate_config(cfg)
        V.check_inherited(cfg, run["dataset"], run["protocol"], run["seed"])
    else:
        protocol.validate(types.SimpleNamespace(**cfg), sorted(cfg))


def print_list():
    print(f"paper methods ({REG['protocol_version']}; configs/paper_v2/registry.yaml):")
    for m, spec in REG["methods"].items():
        info = READY.get(m, {})
        print(f"  {m:14s} {spec.get('cell') or spec.get('base'):8s} {info.get('status', '?'):28s} "
              f"{info.get('paper', '')}")
    print("suites: " + ", ".join(SUITES))
    print("datasets: " + ", ".join(f"{v['name']} (M{v['memory']})" for v in REG["datasets"].values())
          + "   protocols: " + ", ".join(REG["protocols"].values()))


def report(seeds, runs, root, jobs):
    print(f"paper campaign {REG['protocol_version']} | seeds {seeds} (strict order) | jobs {jobs} | "
          f"results {os.path.relpath(root, REPO)}/seed_<s>/")
    for m in REG["methods"]:
        why = readiness(m)
        print(f"  readiness {m:14s} {'ready' if not why else why}")
    total = {}
    for seed in seeds:
        mine = [r for r in runs if r["seed"] == seed]
        states = [status(r, root)[0] for r in mine]
        per_suite = {s: sum(s in r["suites"] for r in mine) for s in SUITES}
        print(f"seed {seed}: {len(mine)} unique runs | per suite {per_suite} | per stage "
              f"{ {st: sum(r['stage'] == st for r in mine) for st in STAGES} }")
        for st in ("completed", "running", "failed", "interrupted", "blocked", "pending"):
            total[st] = total.get(st, 0) + states.count(st)
        print("   " + ", ".join(f"{st} {states.count(st)}" for st in ("completed", "pending", "failed", "interrupted",
                                                                       "running", "blocked")))
    print(f"total {len(runs)} unique runs: " + ", ".join(f"{k} {v}" for k, v in total.items()))
    return total


def main(argv=None):
    ap = argparse.ArgumentParser(prog="./run.sh", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="every paper suite, then collection")
    ap.add_argument("--suite", nargs="+", help=f"comma-separated: {', '.join(SUITES)}")
    ap.add_argument("--method", nargs="+", help=f"filter: {', '.join(REG['methods'])}")
    ap.add_argument("--dataset", nargs="+", help="filter: CIFAR10, CIFAR100, ImageNet100")
    ap.add_argument("--protocol", nargs="+", help="filter: iid, dir0.5, dir0.1")
    ap.add_argument("--memory", nargs="+", help="filter: memory capacities, e.g. 100,500")
    ap.add_argument("--seed", "--seeds", dest="seed", help="ordered comma-separated seeds, e.g. 0,1,2 (default 0)")
    ap.add_argument("--jobs", type=int, default=2, choices=[1, 2], help="concurrent runs (default 2)")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--dry-run", action="store_true", help="plan and validate only; starts nothing")
    ap.add_argument("--resume", action="store_true", help="also relaunch failed / interrupted runs")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--collect", action="store_true", help="collect results of the given seeds; starts nothing")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--yes", action="store_true", help="no confirmation prompt")
    a = ap.parse_args(argv)
    for f in ("suite", "method", "dataset", "protocol", "memory"):  # "CAN, FedCBDR" (shell-split) == "CAN,FedCBDR"
        if getattr(a, f):
            setattr(a, f, ",".join(getattr(a, f)).replace(",,", ","))
    if a.list:
        print_list()
        return 0
    if sum(map(bool, (a.collect, a.status, a.all or a.suite))) > 1 or (a.dry_run and (a.collect or a.status)):
        ap.error("choose one of --all/--suite, --status, --collect (--dry-run only with --all/--suite)")
    import feddms_paper_collect as C
    if a.collect:
        seeds = parse_seeds(a.seed or "0")
        from feddms_remaining import collection_runs
        return C.collect(collection_runs(expand(seeds), seeds, ROOT), seeds, ROOT)
    if a.status:
        seeds = parse_seeds(a.seed) if a.seed else sorted(int(d[5:]) for d in os.listdir(ROOT)
                                                          if d.startswith("seed_")) if os.path.isdir(ROOT) else [0]
        runs = expand(seeds)
        report(seeds, runs, ROOT, a.jobs)
        for r in runs:
            st, det = status(r, ROOT)
            print(f"  {st:11s} {r['stage']} {r['name']:58s} {os.path.relpath(det, REPO) if det.startswith(REPO) else det}")
        return 0
    if not (a.all or a.suite):
        ap.print_help()
        return 0
    seeds, runs = build(a, ap)
    total = report(seeds, runs, ROOT, a.jobs)
    for r in runs:
        validate(r)
    names = [r["name"] for r in runs]
    assert len(set(names)) == len(names), "display names must identify runs uniquely"
    print(f"validated {len(runs)} configs (protocol pins, switches, inherited optimization).")
    for r in runs[:3] + [r for r in runs if r["vary"]][:1] + [r for r in runs if REG['methods'][r['method']].get("synthetic")][:1]:
        print(f"  e.g. {r['name']}  ->  {os.path.relpath(run_dir(r), REPO)}/<run_id>")
    if a.dry_run:
        print("dry run: nothing started, no W&B run created.")
        return 0
    if total.get("blocked"):
        raise SystemExit("refusing to start: blocked runs in the selection (readiness above)")
    if os.environ.get("CONDA_DEFAULT_ENV") != "feddms":
        raise SystemExit("conda env is not feddms: run 'conda activate feddms'")
    if L.disk_free_gib(REPO) < REG["resources"]["min_free_disk_gib"]:
        raise SystemExit(f"less than {REG['resources']['min_free_disk_gib']} GiB free on disk")
    if not a.yes and sys.stdin.isatty():
        if input(f"start the paper campaign for seeds {seeds}, {a.jobs} job(s) on GPU {a.gpu}? [y/N] ").strip().lower() != "y":
            print("aborted; nothing started.")
            return 1
    with dispatch_lock(ROOT) as acquired:
        if not acquired:
            print("another paper dispatcher owns this results root", file=sys.stderr)
            return 1
        return campaign(runs, seeds, ROOT, a.jobs, str(a.gpu), a.resume, popen(str(a.gpu), a.jobs), L.gpu_free_mib,
                        lambda s: C.collect(expand(s), s, ROOT))


if __name__ == "__main__":
    sys.exit(main())
