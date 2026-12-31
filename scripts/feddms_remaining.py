"""Manual IJCAI queue. All planning, including --extra, is local and read-only."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import sys
import time

import yaml

import feddms_paper as P
import feddms_paper_collect as C

REPO = Path(P.REPO)
SEEDS = range(3)
DATASETS = ("cifar100", "imagenet100_64", "cifar10")
SPLITS = ("iid", "dir01", "dir05")
CELLS = {"A1": "V2-A00", "A2": "V2-A10", "A3": "V2-A20", "A4": "V2-A01", "A5": "V2-A11", "A6": "V2-A21",
         "A8": "V2-R01", "A9": "V2-R11", "A10": "V2-R21", "A11": "V2-R31"}
EXTRAS = ("a2", "feat-f", "clif", "can", "capacity", "lander-r3")
EXTRA_METHOD = {"feat-f": "FEAT-F", "clif": "CLIF", "can": "CAN", "lander-r3": "LANDER"}
# These two audited revisions differ in main.py's FedL2P branch and an unused
# legacy-server helper. Neither change affects the methods scheduled here.
EQUIVALENT_COMMON = ("45336134", "495e975")
COMMON = ("system/main.py", "system/flcore/common", "system/flcore/tracking", "system/utils",
          "system/flcore/trainmodel/models.py", "system/flcore/clients/clientbase.py",
          "system/flcore/clients/client_genreplay.py", "system/flcore/servers/serverbase.py",
          "system/flcore/servers/server_genreplay.py")
EXEMPLAR = ("system/flcore/clients/client_exemplar.py", "system/flcore/servers/server_exemplar.py")
SOURCES = {
    "FedDMS": ("system/flcore/feddms_v2", "system/flcore/clients/client_feddms_v2.py",
               "system/flcore/servers/server_feddms_v2.py"),
    "FedCBDR": EXEMPLAR, "FEAT-F": EXEMPLAR, "CLIF": EXEMPLAR,
    "CAN": ("system/flcore/clients/client_can.py", "system/flcore/servers/server_can.py"),
    "LANDER": ("system/flcore/clients/client_lander.py", "system/flcore/servers/server_lander.py"),
}
SOURCES["UniformReplay"] = SOURCES["FedDMS"]
LAUNCHABLE = {"planned", "restart"}


@lru_cache(maxsize=None)
def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def source_paths(method):
    return (*COMMON, *SOURCES[method], "requirements.lock")


@lru_cache(maxsize=None)
def implementation(method, revision=None):
    """Fingerprint training sources, without treating changes to this launcher as model changes."""
    paths = source_paths(method)
    try:
        names = git("ls-tree", "-r", "--name-only", revision, "--", *paths) if revision else \
            git("ls-files", "--cached", "--others", "--exclude-standard", "--", *paths)
        digest = hashlib.sha256()
        for name in sorted(set(names.splitlines())):
            if name in ("system/main.py", "system/flcore/servers/serverbase.py"):
                blob = git("rev-parse", f"{revision}:{name}") if revision else git("hash-object", "--", name)
                reviewed = [git("rev-parse", f"{ref}:{name}") for ref in EQUIVALENT_COMMON]
                value = reviewed[0] if blob in reviewed else blob
            else:
                value = git("rev-parse", f"{revision}:{name}") if revision else git("hash-object", "--", name)
            digest.update(f"{name}\0{value}\n".encode())
        return digest.hexdigest()
    except (OSError, subprocess.CalledProcessError):
        return None


def job(method, dataset, split, seed, budget=None, stage=None):
    budget = budget if budget is not None else P.REG["datasets"][dataset]["memory"]
    real_method = "FedDMS" if method in CELLS else method
    try:
        cfg = P.resolve(real_method, dataset, split, seed, budget, CELLS.get(method))
    except (SystemExit, KeyError, OSError, ValueError, yaml.YAMLError) as error:
        cfg = dict(unresolved=method, dataset=dataset, protocol=split, memory=budget)
        return dict(name=f"{method}_{dataset}_{split}_M{budget}_S{seed}", label=method, method=real_method,
                    cell=CELLS.get(method), dataset=dataset, protocol=split, seed=seed, memory=budget,
                    cfg=cfg, stage=stage, error=f"cannot resolve configuration: {error}")
    suites = (["reconstruction"] if method in ("A8", "A9", "A10") else ["stewardship"]) if method in CELLS else []
    if method not in CELLS and budget == P.REG["datasets"][dataset]["memory"]:
        suites.append("main")
    if method in ("FedCBDR", "UniformReplay") and dataset == "cifar100" and split == "iid":
        suites.append("memory")
    run = dict(method=real_method, label=method, dataset=dataset, protocol=split, seed=seed, memory=budget,
               cfg=cfg, cell=cfg.get("method_id"), sci=P.R.scientific_hash(cfg), stage=stage, suites=suites, vary=None)
    run["variant"] = P.variant(real_method, cfg, None)
    run["name"] = P.display_name(run)
    return run


def stages():
    queue = {1: [job(m, "cifar100", "iid", s, stage=1) for s in SEEDS for m in ("A1", "A3")]}

    def baselines(d, p, stage, uniform=(1, 2)):
        return [job("UniformReplay", d, p, s, stage=stage) for s in uniform] + [job("FedCBDR", d, p, 2, stage=stage)]

    queue[2] = baselines("cifar100", "iid", 2, (2,)) + [
        r for p in ("dir01", "dir05") for r in baselines("cifar100", p, 2)]
    for stage, split in ((3, "dir01"), (4, "dir05")):
        queue[stage] = [job(m, "imagenet100_64", split, s, stage=stage)
                        for s in SEEDS for m in ("A8", "A9", "A10")] + baselines("imagenet100_64", split, stage)
    queue[5] = baselines("imagenet100_64", "iid", 5) + [r for p in SPLITS for r in baselines("cifar10", p, 5)]
    return queue


def extras(group):
    if group == "a2":
        return [job("A2", "cifar100", "iid", s) for s in SEEDS]
    if group == "capacity":
        return [job(m, "cifar100", "iid", s, budget=b) for b in (100, 200, 1000)
                for m, s in (("UniformReplay", 2), ("FedCBDR", 1), ("FedCBDR", 2))]
    return [job(EXTRA_METHOD[group], d, p, s) for d in DATASETS for p in SPLITS for s in SEEDS]


def collection_runs(registered, seeds, root):
    """Include recorded manual ablations in explicit paper result collection."""
    seen = {(identity(r["cfg"]), r["seed"]) for r in registered}
    inventory = Inventory(root)
    manual = [r for group in stages().values() for r in group if r["label"] in CELLS] + extras("a2")
    added = []
    for run in manual:
        key = identity(run["cfg"]), run["seed"]
        if run["seed"] in seeds and key not in seen:
            state, path = inventory.state(run)
            if state == "complete":
                seen.add(key)
                added.append(dict(run, verified_attempt=path))
    return registered + added


def identity(cfg):
    """Canonical v2 aliases share the same scientific identity."""
    cfg = dict(cfg)
    if cfg.get("method_id") in P.V.METHODS:
        cfg["method_id"] = P.V.canonical(cfg["method_id"])
    if cfg.get("method_id") in ("B09", "B13", "B14", "B15") and cfg.get("baseline_revision") == 2:
        # The revision label was added after the original manifests; the
        # executed source fingerprint is still checked independently.
        cfg.pop("baseline_revision")
    return P.R.scientific_hash(cfg)


def read_config(path):
    with path.open() as handle:
        return yaml.safe_load(handle)


def jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def inner_manifest(attempt):
    result = P.R.find_result_dir(attempt)
    return P.R.read_json(Path(result) / "run_manifest.json", {}) if result else {}


def worker_matches(run, attempt, manifest, historical=False):
    inner = inner_manifest(attempt) or {}
    method = run["method"]
    worker_commit = inner.get("git_commit")
    worker = implementation(method, worker_commit) if worker_commit else None
    if not worker:
        return False
    current = implementation(method)
    if "worker_git_diff_sha256" in manifest:
        return (worker_commit == manifest.get("git_commit") and manifest.get("implementation") == current == worker
                and inner.get("git_dirty_diff_sha256") == manifest["worker_git_diff_sha256"])
    if not inner.get("git_dirty_diff_sha256"):
        return historical or worker == current
    return worker_commit == manifest.get("git_commit") and manifest.get("implementation") == current == worker


def older_baseline(run, attempt):
    """Recognize only equivalent configs missing the historical revision label."""
    if run["cfg"].get("baseline_revision") != 2:
        return False
    try:
        config = read_config(Path(attempt) / "resolved_config.yaml")
        return "baseline_revision" not in config and identity(config) == identity(run["cfg"])
    except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError):
        return False


def evidence(run, attempt, finishing=False):
    """Check actual config, evaluation log and raw matrix together."""
    cfg = run["cfg"]
    try:
        adir = Path(attempt)
        launch_cfg = read_config(adir / "resolved_config.yaml")
        manifest = P.R.read_json(adir / "manifest.json", {}) or {}
        inner = inner_manifest(adir) or {}
        result = Path(P.R.find_result_dir(adir))
        actual = P.R.read_json(result / "resolved_config.json", {}) or {}
        actual["model"] = actual.get("model_str", actual.get("model"))
        st = P.R.read_json(adir / "status.json", {}) or {}
        key = manifest["run_key"]
        if (len(key) != 4 or key[:2] != [run["dataset"], run["protocol"]] or key[3] != run["seed"]
                or manifest.get("seed", run["seed"]) != run["seed"]
                or manifest.get("run_id") != adir.name or st.get("run_id") != adir.name
                or manifest.get("method") != run["method"] or manifest.get("memory") != run["memory"]
                or manifest.get("phase") != "paper" or manifest.get("protocol_version") != cfg["paper_protocol_version"]
                or manifest.get("scientific_config_sha256") != P.R.scientific_hash(launch_cfg)
                or manifest.get("config_sha256") != P.L.sha256_file(adir / "resolved_config.yaml")
                or identity(launch_cfg) != identity(cfg)
                or any(actual.get(k) != v for k, v in launch_cfg.items()
                       if k not in P.R.VOLATILE_KEYS and k != "method_id")
                or actual.get("seed") != run["seed"] or actual.get("method_id") != launch_cfg["method_id"]
                or launch_cfg.get("seed") != run["seed"]
                or inner.get("seed") != run["seed"] or inner.get("method_id") != launch_cfg["method_id"]
                or inner.get("config_sha256") != manifest["config_sha256"]
                or any(obj.get(k) != cfg[k] for k in P.L.PROTOCOL_PINS
                       for obj in (manifest, launch_cfg, actual, inner))):
            return ["configuration, protocol pins or manifest disagree"]
        if not inner.get("git_commit") or not implementation(run["method"], inner["git_commit"]):
            return ["worker's implementation revision is unavailable"]
        if finishing and not worker_matches(run, attempt, manifest):
            return ["worker checkout differs from the recorded launch checkout"]
        if not finishing and st.get("exit_code") != 0:
            return ["missing successful worker exit status"]
        if (finishing and P.paper_problems(result, cfg["num_tasks"])) or (
                not finishing and not P.verified(adir, cfg["num_tasks"])):
            return ["completion checker rejected the result"]
        matrix = C.read_matrix(result / "global_acc_matrix_post_seen_masked.csv")
        if not all(0 <= v <= 1 for row in matrix for v in row):
            return ["accuracy outside [0, 1]"]
        records = [r for r in jsonl(result / "global_eval.jsonl") if r["phase"] == "post"]
        rounds = cfg["global_rounds"]
        if ([(r["task"], r["global_round"]) for r in records] != [(t, (t + 1)*rounds - 1) for t in range(5)]
                or [r["acc_seen_masked"] for r in records] != matrix):
            return ["five post-task evaluations do not match the seen-class matrix"]
        if cfg["algorithm"] == "FedDMSv2":
            _, problem = P.V.evidence_problem(adir, launch_cfg, "paper")
            posts = [r["task_acc_seen"] for r in jsonl(result / "v2_global_eval.jsonl") if r["phase"] == "post"]
            if problem or posts != matrix:
                return [problem or "v2 post-task evaluations disagree with the matrix"]
    except (ValueError, KeyError, AttributeError, IndexError, TypeError, OSError, yaml.YAMLError) as error:
        return [f"unreadable evidence: {error}"]
    return []


def active_pid(value):
    if not isinstance(value, int) or value <= 1:
        return False
    try:
        parts = (Path("/proc") / str(value) / "stat").read_text().rsplit(")", 1)[1].split()
        return parts[0] != "Z"
    except (OSError, IndexError):
        return P.R.pid_alive(value)


def live(record):
    return any(active_pid(record.get(key)) for key in ("pid", "child_pid", "owner_pid"))


class Inventory:
    """Index attempts by name and scientific configuration, and check ledgers separately."""

    def __init__(self, root, report=None, own_queue=None):
        self.root = Path(root)
        default_root = self.root.resolve() == Path(P.ROOT).resolve()
        report_path = REPO / "FedDMS_results.md"
        if report is None and default_root and report_path.is_file():
            report = report_path.read_text()
        self.report = report or ""
        self.by_name = defaultdict(set)
        self.by_config = defaultdict(set)
        self.ledger = defaultdict(list)
        for path in self.root.glob("seed_*/runs/*"):
            for attempt in P.attempts(path):
                self.add(Path(attempt), path.name)
        ledgers = list(self.root.glob("seed_*/summary.json")) + list(self.root.glob("seed_*/queue_state.json"))
        ledgers.extend(self.root.glob("manual_queues/*.json"))
        for path in ledgers:
            if path == own_queue:
                continue
            records = P.R.read_json(path, {}) or {}
            rows = records.get("runs", []) if isinstance(records, dict) else records
            for entry in rows:
                if isinstance(entry, dict) and entry.get("name"):
                    owner = records.get("pid") if isinstance(records, dict) else None
                    if path.parent.name == "manual_queues" and (
                            records.get("host") != socket.gethostname() or not active_pid(owner)):
                        continue  # persistent records of ended dispatchers are not active reservations
                    self.ledger[entry["name"]].append(dict(owner_pid=owner, **{
                        k: v for k, v in entry.items() if k != "owner_pid"
                    }))
        # The older v2 launcher writes to an alternate layout. Equivalent attempts
        # there are reviewed as conflicts, rather than silently duplicated.
        if default_root:
            for root in map(Path, P.REUSE_ROOTS):
                for manifest in root.glob("*/*/*/seed_*/*/manifest.json"):
                    self.add(manifest.parent, None, legacy=True)

    def add(self, attempt, name, legacy=False):
        if name:
            self.by_name[name].add(attempt)
        try:
            cfg = read_config(attempt / "resolved_config.yaml")
            if legacy:
                cfg = dict(cfg, paper_protocol_version=P.REG["protocol_version"])
                cfg.pop("mechanisms", None)
            self.by_config[(identity(cfg), cfg["seed"])].add(attempt)
        except (ValueError, KeyError, TypeError, OSError, yaml.YAMLError):
            pass

    def attempts(self, run):
        name = run["name"]
        key = identity(run["cfg"]), run["seed"]
        return sorted(self.by_name.get(name, set()) | self.by_config.get(key, set()), reverse=True)

    def reported(self, run):
        if run["method"] == "LANDER" and "LANDER revision 2 · historical results only" in self.report:
            return False
        name = run["name"]
        slug = re.sub(r"[^a-z0-9_-]", "", name.lower().replace(".", "p"))
        return f"/runs/{name}/" in self.report or f"/runs/{slug}__" in self.report

    def state(self, run, own_lock=None, historical=False):
        if "error" in run:
            return "blocked", run["error"]
        rdir = Path(P.run_dir(run, self.root))
        attempts = self.attempts(run)
        dirs = {rdir, *(a.parent for a in attempts)}
        for folder in sorted(dirs):
            path = folder / "LOCK"
            if folder == own_lock or not path.is_file():
                continue
            lock = P.R.read_json(path, {}) or {}
            if live(lock):
                return "active", str(path)
            if not lock.get("pid") or lock.get("host") not in (None, socket.gethostname()):
                return "review", f"ambiguous lock {path}"
        records = self.ledger[run["name"]]
        queued = any(r.get("status", "").lower() in ("queued", "running", "pending") and live(r) for r in records)
        review, incomplete = [], []
        for attempt in attempts:
            st = P.R.read_json(attempt / "status.json", {}) or {}
            if live(st) and st.get("status") == "RUNNING":
                return "active", str(attempt)
            try:
                old_cfg = read_config(attempt / "resolved_config.yaml")
                manifest = P.R.read_json(attempt / "manifest.json", {}) or {}
                key = manifest.get("run_key")
                if (run["method"] == "LANDER" and old_cfg.get("baseline_revision") == 2
                        and old_cfg.get("algorithm") == run["cfg"]["algorithm"]
                        and old_cfg.get("seed") == run["seed"]
                        and key and key[:2] == [run["dataset"], run["protocol"]]):
                    continue  # explicitly excluded historical revision
                if (identity(old_cfg) != identity(run["cfg"]) or old_cfg.get("seed") != run["seed"]
                        or key != [run["dataset"], run["protocol"], attempt.parent.name, run["seed"]]
                        or manifest.get("phase") != "paper" or manifest.get("run_id") != attempt.name
                        or manifest.get("method") != run["method"] or manifest.get("memory") != run["memory"]
                        or manifest.get("scientific_config_sha256") != P.R.scientific_hash(old_cfg)
                        or manifest.get("config_sha256") != P.L.sha256_file(attempt / "resolved_config.yaml")
                        or any(obj.get(k) != run["cfg"][k] for k in P.L.PROTOCOL_PINS for obj in (manifest, old_cfg))):
                    review.append(f"conflicting identity in {attempt}")
                    continue
            except (OSError, ValueError, TypeError, AttributeError, KeyError, yaml.YAMLError):
                review.append(f"missing or unreadable metadata in {attempt}")
                continue
            if st.get("status") == "COMPLETED":
                errors = evidence(run, attempt)
                if not errors and worker_matches(run, attempt, manifest, historical):
                    return "complete", str(attempt)
                review.append(f"{attempt}: " + "; ".join(errors or ["unverified or different worker implementation"]))
            elif st.get("status") in ("FAILED", "INTERRUPTED", "RUNNING") and st.get("run_id") == attempt.name:
                result = P.R.find_result_dir(attempt)
                try:
                    matrix = C.read_matrix(Path(result) / "global_acc_matrix_post_seen_masked.csv") if result else None
                    final_written = matrix and list(map(len, matrix)) == list(range(1, 6))
                except (OSError, ValueError):
                    final_written = False
                if st["status"] == "RUNNING" and final_written:
                    review.append(f"all task rows exist but worker exit is unknown in {attempt}")
                else:
                    incomplete.append(attempt)
            else:
                review.append(f"ambiguous attempt status in {attempt}")
        if queued:
            return "active", "owned by an active queue"
        if self.reported(run) or any(r.get("status", "").lower() in ("complete", "completed", "queued")
                                     and not (run["method"] == "LANDER" and r.get("baseline_revision") == 2)
                                     for r in records):
            review.append("ledger entry lacks verified local completion or live ownership")
        if review:
            return "review", "; ".join(review)
        if incomplete:
            return "restart", f"confirmed incomplete: {incomplete[0]}; fresh attempt, no resumable state"
        return "planned", "no matching attempt"


def reference(run):
    label = {"A1": "A4", "A2": "A5", "A3": "A6", "A8": "A11", "A9": "A11", "A10": "A11"}.get(run["label"])
    return job(label, run["dataset"], run["protocol"], run["seed"]) if label else None


def check_controls(run, ref):
    cfg = run["cfg"]
    if run["dataset"] == "imagenet100_64" and P.L.M.DATASETS[run["dataset"]]["record"]["image_size"] != 64:
        return "ImageNet-100 dataset manifest must describe 64 × 64 inputs"
    if not cfg.get("global_eval") or cfg.get("num_tasks") != 5 or cfg.get("global_rounds") != 20:
        return "the paper protocol requires five post-task evaluations at 20 rounds per task"
    if run["label"] in CELLS:
        expected = dict(num_clients=20, num_tasks=5, join_ratio=1.0, random_join_ratio=False, client_drop_rate=0.0,
                        model="ResNet18", global_rounds=20, local_epochs=5, optimizer="adam", local_learning_rate=.001,
                        batch_size=64, replay_real_synth_ratio="1:1", local_replay_weight=1.0, v2_concentration=.5,
                        v2_redundancy=2, v2_m_min=1, v2_lambda_I=1.0, v2_rec_iters=10, v2_rec_lr_scale=1.0,
                        v2_rec_mu=.01, global_eval=True, v2_replay_source="real", v2_memory_budget=run["memory"])
        if any(cfg.get(k) != v for k, v in expected.items()):
            return "FedDMS protocol defaults differ from the requested controls"
    if ref:
        other = ref["cfg"]
        differing = {k for k in cfg.keys() | other.keys() if cfg.get(k) != other.get(k)}
        if run["label"] in ("A1", "A2", "A3"):
            if (differing != {"method_id", "v2_aggregation"} or cfg["v2_aggregation"] != "ordinary"
                    or other["v2_aggregation"] != "steward" or cfg["v2_reconstruction"] != "off"):
                return f"ordinary versus selective controls disagree: {sorted(differing)}"
        elif (differing != {"method_id", "v2_assignment"} or cfg["v2_aggregation"] != "steward"
              or cfg["v2_reconstruction"] != "boundary"):
            return f"JCR controls disagree: {sorted(differing)}"
    return None


def baseline_revision_problem(run, inventory):
    method = run["method"]
    if method not in ("UniformReplay", "FedCBDR", "FEAT-F", "CLIF", "CAN"):
        return None
    current = implementation(method)
    # The inner manifest is the executing checkout. Imported launch manifests
    # can name the older checkout that prepared the configuration.
    for seed in SEEDS:
        reference_run = job(method, run["dataset"], run["protocol"], seed, run["memory"])
        state, detail = inventory.state(reference_run, historical=True)
        if state == "complete":
            worker = inner_manifest(detail)["git_commit"]
            if implementation(method, worker) != current:
                return f"worker revision {worker[:8]} for seed {seed} differs on training sources"
        elif state == "review" and "conflicting identity" in detail:
            return f"baseline configuration requires review for seed {seed}: {detail}"
    return None


def assess(run, inventory, own_lock=None):
    state, reason = inventory.state(run, own_lock)
    if state not in LAUNCHABLE:
        return state, reason
    ref = reference(run)
    if ref and "error" in ref:
        return "blocked", f"{ref['label']}: {ref['error']}"
    try:
        problem = P.readiness(run["method"]) or check_controls(run, ref)
        if not problem:
            P.validate(run)
    except (SystemExit, ValueError, OSError, RuntimeError) as error:
        return "blocked", str(error)
    if problem:
        return "blocked", problem
    if ref and run["label"] != "A2":
        ref_state, detail = inventory.state(ref)
        if ref_state != "complete":
            return "blocked", f"{ref['label']} {ref['name']} lacks verified matching local evidence ({ref_state}: {detail})"
        reason += f"; {ref['label']} verified at {detail}"
    if run["method"] == "LANDER":
        if (run["cfg"].get("baseline_revision"), run["cfg"].get("optimizer"),
                run["cfg"].get("local_learning_rate")) != (3, "sgd", .04) or not implementation("LANDER") or (
                implementation("LANDER") != implementation("LANDER", "c03d72a")):
            return "blocked", "LANDER revision-3 loss/SGD source or configuration differs from the audited revision"
    problem = baseline_revision_problem(run, inventory)
    return ("blocked", problem) if problem else (state, reason)


def command(run, root, gpu):
    if "error" in run:
        return "(no resolved command)"
    path = Path(P.run_dir(run, root)) / "<new-run-id>" / "resolved_config.yaml"
    return "CUDA_VISIBLE_DEVICES=" + shlex.quote(gpu) + " " + shlex.join(
        [sys.executable, "-B", "system/main.py", "--cfp", os.path.relpath(path, REPO)])


def summarize(queue, inventory, gpu):
    states = {}
    for run in queue:
        state, reason = assess(run, inventory)
        states[run["name"]] = state
        print(f"{run['stage'] or 'extra'} {state:9} {run['label']:13} {run['name']} [{run['cell']}]"
              f" — {reason}\n  {command(run, inventory.root, gpu)}")
    for stage in dict.fromkeys(run["stage"] for run in queue):
        totals = Counter(states[r["name"]] for r in queue if r["stage"] == stage)
        print(f"{'Stage ' + str(stage) if stage else 'Extra'} ({sum(totals.values())} candidates): " +
              ", ".join(f"{key}={totals[key]}" for key in ("planned", "restart", "complete", "active", "review", "blocked")))
    return states


def report_extras(inventory):
    recorded = [inventory.state(job("FedCBDR", d, p, 1)) for d in DATASETS for p in SPLITS]
    print(f"FedCBDR seed-1 main runs outside the 50: {sum(s == 'complete' for s, _ in recorded)}/9 verified locally.")
    print("Separate opt-in groups (excluded from the five stages):")
    for group in EXTRAS:
        remaining = []
        for run in extras(group):
            state, _ = inventory.state(run, historical=True)
            if state != "complete":
                remaining.append(run["name"])
        print(f"  {group}: {len(remaining)} gaps or review items" +
              (f" — {', '.join(remaining)}" if remaining else ""))
    print("  LANDER revision 2 is historical; lander-r3 checks the corrected revision independently.")
    print("  Sensitivity and dropout are outside this queue.")
    print("  Matched-memory pre-allocation task-four A10 states (presence only):")
    for split in ("dir05", "dir01"):
        for seed in SEEDS:
            run = job("A10", "cifar100", split, seed)
            found = []
            for attempt in inventory.attempts(run):
                for path in attempt.rglob("b3_pre/meta.json"):
                    meta = P.R.read_json(path, {}) or {}
                    files = meta.get("files") or {}
                    if (meta.get("task") == 3 and meta.get("global_round") == 79
                            and {"global_model.pt", "uploads.pt", "clients.pt", "rng.pt"} <= files.keys()
                            and all((path.parent / name).is_file() for name in files)):
                        found.append(f"{path.parent} (snapshot present; no full replay/optimizer state evidenced)")
            print(f"    {split} seed {seed}: {', '.join(found) if found else 'no local state found'}")


def gpus_in_use(gpu):
    output = subprocess.run(["nvidia-smi", "-i", gpu, "--query-compute-apps=pid",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10, check=True)
    return {int(line) for line in output.stdout.splitlines() if line.strip()}


def footprint(run, inventory):
    gpu, host = [], []
    for seed in SEEDS:
        candidate = job(run["label"], run["dataset"], run["protocol"], seed, run["memory"])
        status, path = inventory.state(candidate)
        if status == "complete":
            result = P.R.find_result_dir(path)
            data = P.R.read_json(Path(result) / "run_summary.json", {}) or {}
            if data.get("peak_gpu_allocated_mib") and data.get("peak_cpu_rss_mib"):
                gpu.append(data["peak_gpu_allocated_mib"])
                host.append(data["peak_cpu_rss_mib"])
    return (max(gpu), max(host)) if gpu else None


def admission(run, workers, args, inventory):
    """None means admit, 'wait' means drain owned children, otherwise block this job."""
    own = {item["proc"].pid for item in workers}
    if P.L.disk_free_gib(P.REPO) < P.REG["resources"]["min_free_disk_gib"]:
        return "insufficient free disk space"
    try:
        if gpus_in_use(args.gpu) - own:
            return "wait" if workers else "GPU has an unrelated compute process"
        free = P.L.gpu_free_mib(args.gpu)
        host = int(re.search(r"^MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text(), re.M)[1]) / 1024
    except (OSError, TypeError, ValueError, subprocess.SubprocessError):
        return "wait" if workers else "cannot verify free GPU or host memory"
    if free is None:
        return "wait" if workers else "cannot verify GPU memory"
    estimate = footprint(run, inventory)
    reserve = P.REG["resources"]["headroom_mib"]
    if not workers:
        minimum_gpu, minimum_host = estimate or (0, 4096)
        if free < minimum_gpu + reserve or host < minimum_host + 4096:
            return "insufficient measured GPU or host memory"
        return None
    prior = workers[0]
    if (not estimate or not prior["footprint"] or run["method"] in P.REG["resources"]["exclusive"]
            or prior["run"]["method"] in P.REG["resources"]["exclusive"]
            or time.monotonic() - prior["started"] < P.REG["resources"]["warmup_seconds"]):
        return "wait"
    # Whole-process RSS plus a margin for loaders and non-PyTorch allocations.
    return None if free >= estimate[0] + reserve and host >= 1.5 * estimate[1] + 4096 else "wait"


def dispatch(queue, args, root, spawn, admit=admission, poll=3, queue_record=None):
    failures, workers = [], []
    stop = False

    def interrupt(_signum, _frame):
        nonlocal stop
        stop = True

    def reap(worker, stopping=False):
        try:
            status, _ = P.finish(worker, stopping, lambda r, a: evidence(r, a, finishing=True))
        except (OSError, ValueError) as error:
            status = "FAILED"
            P.L.release_lock(worker["rdir"])
            print(f"could not record completion for {worker['adir']}: {error}", file=sys.stderr)
        print(f"{status}: {worker['run']['name']} ({worker['adir']})", flush=True)
        if status != "COMPLETED":
            failures.append(worker["run"]["name"])
        workers.remove(worker)

    old_signals = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
    last_stage = None
    try:
        for run in queue:
            while not stop:
                for worker in workers[:]:
                    if worker["proc"].poll() is not None:
                        reap(worker)
                if workers and (len(workers) >= args.jobs or last_stage != run["stage"]):
                    time.sleep(poll)
                    continue
                inventory = Inventory(root, own_queue=queue_record)
                state, detail = assess(run, inventory)
                if state not in LAUNCHABLE:
                    print(f"{state}: {run['name']} — {detail}", flush=True)
                    if state in ("review", "blocked"):
                        failures.append(run["name"])
                    break
                problem = admit(run, workers, args, inventory)
                if problem == "wait":
                    time.sleep(poll)
                    continue
                if problem:
                    print(f"blocked: {run['name']} — {problem}", flush=True)
                    failures.append(run["name"])
                    break
                def recheck(item, lock):
                    nonlocal state, detail
                    implementation.cache_clear()
                    git.cache_clear()
                    state, detail = assess(item, Inventory(root, own_queue=queue_record), own_lock=Path(lock))
                    if state not in LAUNCHABLE:
                        return False
                    if stop:
                        return False
                    problem = admit(item, workers, args, inventory)
                    if problem:
                        state, detail = ("planned", problem) if problem == "wait" else ("blocked", problem)
                        return False
                    item["implementation"] = implementation(item["method"])
                    if (not commit or not item["implementation"]
                            or item["implementation"] != implementation(item["method"], commit)):
                        state, detail = "blocked", "training sources differ from the committed implementation"
                        return False
                    return True

                try:
                    commit = P.L.git("rev-parse", "HEAD")
                    diff = subprocess.run(["git", "diff", "HEAD"], cwd=REPO, check=True,
                                          capture_output=True, text=True).stdout
                    dirty = bool(diff)
                    run["worker_git_diff_sha256"] = hashlib.sha256(diff.encode()).hexdigest() if dirty else None
                    worker = P.start(run, root, args.gpu, args.jobs, commit, dirty, spawn, recheck=recheck)
                except Exception as error:  # P.start records failures before releasing the lock
                    print(f"failed: {run['name']} — {error}", flush=True)
                    failures.append(run["name"])
                    break
                if worker:
                    worker.update(started=time.monotonic(), footprint=footprint(run, inventory))
                    workers.append(worker)
                    last_stage = run["stage"]
                    print(f"started: {run['name']} ({worker['adir']})", flush=True)
                elif state in ("review", "blocked"):
                    print(f"{state}: {run['name']} — {detail}", flush=True)
                    failures.append(run["name"])
                elif state == "planned" and detail == "wait" and not stop:
                    time.sleep(poll)
                    continue
                else:
                    print(f"skip: {run['name']} — {detail if state not in LAUNCHABLE else 'job lock is held'}", flush=True)
                break
            if stop:
                break
        while workers and not stop:
            for worker in workers[:]:
                if worker["proc"].poll() is not None:
                    reap(worker)
            if workers:
                time.sleep(poll)
    finally:
        for worker in workers:
            if worker["proc"].poll() is None:
                P._signal_group(worker["proc"], signal.SIGTERM)
        for worker in workers[:]:
            try:
                worker["proc"].wait(timeout=30)
            except subprocess.TimeoutExpired:
                P._signal_group(worker["proc"], signal.SIGKILL)
                worker["proc"].wait()
            reap(worker, stopping=True)
        for signum, handler in old_signals.items():
            signal.signal(signum, handler)
    return 130 if stop else int(bool(failures))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="bash run.sh", description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--priority", action="store_true", help="stages 1 and 2")
    mode.add_argument("--remaining", action="store_true", help="stages 1 to 5")
    mode.add_argument("--stage", choices=range(1, 6), type=int)
    mode.add_argument("--extra", choices=EXTRAS)
    parser.add_argument("--job", help="select one exact job identity printed by the dry run")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    parser.add_argument("--gpu", default="0", help="one GPU index")
    args = parser.parse_args(argv)
    if not args.gpu.isdecimal():
        parser.error("--gpu must select one GPU by index")
    groups = stages()
    selected = ([args.stage] if args.stage else [1, 2] if args.priority else list(groups))
    queue = extras(args.extra) if args.extra else [run for stage in selected for run in groups[stage]]
    if args.job:
        queue = [run for run in queue if run["name"] == args.job]
        if not queue:
            parser.error("--job does not identify a run in this selection")
    if len({(identity(r["cfg"]), r["seed"]) for r in queue}) != len(queue):
        parser.error("duplicate scientific configurations in the selection")
    if args.dry_run:
        inventory = Inventory(P.ROOT)
        states = summarize(queue, inventory, args.gpu)
        if any(run["stage"] == 1 for run in queue):
            print("Stage 1 contrast per seed: (FAA_A6 - FAA_A3) - (FAA_A4 - FAA_A1).")
        if not args.extra and not args.job:
            report_extras(inventory)
        return int(any(s in ("review", "blocked") for s in states.values()))
    if os.environ.get("CONDA_DEFAULT_ENV") != "feddms":
        parser.error("activate the feddms environment")
    if P.L.disk_free_gib(P.REPO) < P.REG["resources"]["min_free_disk_gib"]:
        parser.error("insufficient free disk space")
    with P.dispatch_lock(P.ROOT) as acquired:
        if not acquired:
            print("another paper dispatcher owns this results root", file=sys.stderr)
            return 1
        states = summarize(queue, Inventory(P.ROOT), args.gpu)
        if not any(state in LAUNCHABLE for state in states.values()):
            return int(any(state in ("review", "blocked") for state in states.values()))
        folder = Path(P.ROOT) / "manual_queues"
        folder.mkdir(exist_ok=True)
        record = folder / f"{P.new_run_id()}.json"
        journal = {"pid": os.getpid(), "host": socket.gethostname(),
                   "runs": [{"name": run["name"], "status": "queued", "stage": run["stage"]} for run in queue]}
        P.R.write_json_atomic(record, journal)
        result = 1
        try:
            result = dispatch(queue, args, P.ROOT, P.popen(args.gpu, args.jobs), queue_record=record)
            return result
        finally:
            P.R.write_json_atomic(record, dict(journal, pid=None, exit_code=result))


if __name__ == "__main__":
    sys.exit(main())
