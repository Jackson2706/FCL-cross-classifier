"""FedDMS v2 manual launcher behind run.sh (docs/FedDMS_V2_MANUAL_RUN_GUIDE.md). Never starts anything on
import; launches only on an explicit command without --dry-run, one GPU job at a time by default.

Inherits the verified optimization config from the materialized A01 config
(configs/experiments/<dataset>/<protocol>/A01__s<seed>.yaml). Reuses the v1 launcher's locking, status, registry, validation and process handling (feddms_launch.launch)
with its own config resolver and result root (outputs/feddms_v2_runs/<dataset>/<protocol>/<key>/seed_<s>/<run_id>).
Run key = method [__M<budget>] [__B<concentration>], e.g. V2-A21__M50; alias cells share their target's key.
"""

import argparse
import glob
import json
import math
import os
import sys
import types

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feddms_launch as L  # noqa: E402
import feddms_results as R  # noqa: E402
import feddms_run_matrix as M  # noqa: E402

REPO = R.REPO
ROOT = os.path.join(REPO, "outputs", "feddms_v2_runs")
CONF = os.path.join(REPO, "configs", "feddms_v2")
BASE = yaml.safe_load(open(os.path.join(CONF, "base.yaml")))
SPEC = yaml.safe_load(open(os.path.join(CONF, "methods.yaml")))
METHODS, SUITES = SPEC["methods"], SPEC["suites"]
OWN = ("note", "wandb", "out_folder", "launch")  # bookkeeping of the A01 run, never inherited
BUDGETS = (20, 50, 100, 200)
FRACTIONS = (0.25, 0.5, 0.75, 1.0)
DEFAULT_CONC = float(BASE["v2_concentration"])
EXAMPLES = """examples (nothing starts without an explicit command; add --dry-run to only resolve and validate):
  bash run.sh --v2 --list
  bash run.sh --method V2-A00 --dataset cifar10 --protocol iid --seed 0 --memory-budget 50 --dry-run
  bash run.sh --suite feddms_v2_replay_gate --seed 0 --memory-budget 50 --dry-run
  bash run.sh --suite feddms_v2_memory_factorial --seed 0 --memory-budget 50
  bash run.sh --v2 --status
"""


# ------------------------------------------------------------------ keys
def uses_budget(method):
    return METHODS[method].get("budget", True) is not False


def cell(method):
    """Switch overrides of a method on top of base.yaml."""
    return dict(METHODS[method]["set"])


def uses_concentration(method):
    return cell(method).get("v2_assignment", BASE["v2_assignment"]) != "uniform"


def canonical(method):
    """Alias cells (identical resolved config) map to their target: the same run, never launched twice."""
    target = METHODS[method].get("alias_of")
    assert target is None or cell(target) == cell(method), f"{method} is not an exact alias of {target}"
    return target or method


def run_key(method, budget, conc):
    method = canonical(method)
    key = method + (f"__M{int(budget)}" if uses_budget(method) else "")
    if uses_concentration(method) and float(conc) != DEFAULT_CONC:
        key += f"__B{float(conc):g}"
    return key


def parse_key(key):
    parts = key.split("__")
    method, budget, conc = parts[0], int(BASE["v2_memory_budget"]), DEFAULT_CONC
    if method not in METHODS:
        raise SystemExit(f"unknown v2 method {method!r}; see --list")
    for p in parts[1:]:
        if p.startswith("M"):
            budget = int(p[1:])
        elif p.startswith("B"):
            conc = float(p[1:])
        else:
            raise SystemExit(f"bad run key {key!r}")
    return method, budget, conc


# --------------------------------------------------------------- configs
def a01_config(dataset, protocol, seed):
    """The verified, materialized A01 config of the setting (optimization, protocol, augmentation), unchanged."""
    path = os.path.join(REPO, "configs", "experiments", dataset, protocol, f"A01__s{seed}.yaml")
    if not os.path.isfile(path):
        raise SystemExit(f"missing verified base config {os.path.relpath(path, REPO)}")
    cfg = yaml.safe_load(open(path))
    for k in OWN:
        cfg.pop(k, None)
    return cfg


def v2_config(method, dataset, protocol, seed, budget, conc):
    cfg = a01_config(dataset, protocol, seed)
    cfg.update(BASE)
    cfg.update(cell(method))
    cfg["method_id"] = method
    cfg["generator_replay"] = cfg["v2_replay_source"] == "synthetic"
    cfg["v2_memory_budget"] = int(budget) if uses_budget(method) else 0
    cfg["v2_concentration"] = float(conc)
    return cfg


def wandb_name(dataset, protocol, key, seed):
    method, budget, conc = parse_key(key)
    mem = f"_M{budget}" if uses_budget(method) else ""
    extra = f"_B{conc:g}" if uses_concentration(method) and conc != DEFAULT_CONC else ""
    return (f"FedDMSv2_{method}_{dataset}_{protocol}{mem}{extra}_seed{seed}_{BASE['config_version']}"
            f"_{L.git('rev-parse', '--short=8', 'HEAD')}")


def resolve(dataset, protocol, key, seed, phase, run_id, smoke=False, snapshots=False):
    if snapshots:
        raise SystemExit("--snapshots is not supported for FedDMS v2 runs")
    method, budget, conc = parse_key(key)
    cfg = v2_config(method, dataset, protocol, seed, budget, conc)
    if smoke:
        cfg.update(L.SMOKE)
    name = wandb_name(dataset, protocol, key, seed)
    cfg["note"] = name
    cfg["mechanisms"] = mechanisms(cfg)
    group = METHODS[method]["group"]
    if protocol != "iid":
        group = "v2_noniid"
    elif (uses_budget(method) and budget != BASE["v2_memory_budget"]) or conc != DEFAULT_CONC:
        group = "v2_memory_sensitivity"
    cfg["wandb"] = dict(
        cfg.get("wandb", {}), enabled=True, mode=os.environ.get("WANDB_MODE") or L.wandb_default_mode(),
        entity=os.environ.get("WANDB_ENTITY", "jackson2706"), project=os.environ.get("WANDB_PROJECT", "FedDMS"),
        name=name, group=group, id=f"{name}__{run_id}".replace(".", "").lower()[:120],
        tags=[dataset, protocol, "feddms_v2", group, phase, key] + (["smoke"] if smoke else []),
        job_type=phase, artifact_files=[f for f in L.ARTIFACT_FILES if f != "resolved_config.json"])  # local paths
    return cfg


def mechanisms(cfg):
    """Every mechanism of the run, recorded in the resolved config / manifest (spec §19)."""
    return {"method": cfg["method_id"], "config_version": cfg["config_version"],
            "replay_source": cfg["v2_replay_source"], "memory_budget": cfg["v2_memory_budget"],
            "assignment": cfg["v2_assignment"], "solver": cfg["v2_solver"], "interference": cfg["v2_interference"],
            "concentration": cfg["v2_concentration"], "redundancy": cfg["v2_redundancy"],
            "aggregation": cfg["v2_aggregation"], "loss_mask": cfg["v2_loss_mask"],
            "freeze_inactive_rows": cfg["v2_freeze_inactive_rows"], "kd_weight": cfg["v2_kd_weight"],
            "reconstruction": cfg["v2_reconstruction"], "rec_iters": cfg["v2_rec_iters"], "rec_mu": cfg["v2_rec_mu"],
            "rec_weighting": cfg["v2_rec_weighting"], "global_margin_qp": False}


def uniform_capacity_problem(cfg):
    """Uniform memory must hold every eligible class at every non-final boundary (Codex R3 #7). Eligible classes of
    client k at the boundary closing task t = seen classes whose rows on k number >= m_min (uniform keeps them all).
    Returns a message, or None if the cell fits."""
    if cfg["v2_replay_source"] != "real" or cfg["v2_assignment"] != "uniform":
        return None
    proto = os.path.join(REPO, cfg["protocol_dir"])
    assign = np.load(os.path.join(proto, "train_assign.npy"), allow_pickle=False)
    order = np.load(os.path.join(proto, "class_order.npy"), allow_pickle=False)
    order = order[0] if order.ndim == 2 else order
    m_min, cap = int(cfg["v2_m_min"]), int(cfg["v2_memory_budget"]) // int(cfg["v2_m_min"])
    cpt, T, K = int(cfg["cpt"]), int(cfg["num_tasks"]), int(cfg["num_clients"])
    for t in range(T - 1):
        seen = order[:(t + 1) * cpt]
        need = max(int(sum((assign[int(c)] == k).sum() >= m_min for c in seen)) for k in range(K))
        if need > cap:
            return (f"uniform memory needs {need} classes at the boundary closing task {t} but the cap is "
                    f"floor(M/m_min) = {cap}; raise --memory-budget or use a concentrated policy")
    return None


def _jsonl(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def expected_reconstructions(cfg):
    sys.path.insert(0, os.path.join(REPO, "system"))
    from flcore.feddms_v2.reconstruction import due  # the server's own schedule, not a copy
    T, R_ = int(cfg["num_tasks"]), int(cfg["global_rounds"])
    return {(t, t * R_ + r) for t in range(T) for r in range(R_)
            if due(cfg["v2_reconstruction"], r, R_, int(cfg["v2_rec_every"]))}  # exact (task, global_round) keys


def evidence_problem(attempt, cfg, phase):
    """The single v2 validity check behind planning and --status (Codex R3 #8, R4 #2). A COMPLETED attempt counts only
    if it was run with the same scientific config, protocol and phase, and its v2 logs show every intervention
    actually ran: one post-boundary evaluation per task with finite accuracies, one memory record per non-final
    boundary, and every scheduled reconstruction succeeded. Unreadable evidence makes the attempt FAILED."""
    try:
        rec = yaml.safe_load(open(os.path.join(attempt, "resolved_config.yaml"))) or {}
        launch = rec.get("launch", {})
        if launch.get("scientific_config_sha256") != R.scientific_hash(cfg):
            return "STALE", "config changed since this attempt (scientific hash differs; bump config_version " \
                            "when code semantics change)"
        proto = os.path.join(REPO, cfg["protocol_dir"], "protocol.json")
        if launch.get("protocol_json_sha256") != L.sha256_file(proto):
            return "STALE", "protocol changed since this attempt"
        if phase == "final" and launch.get("phase") != "final":
            return "STALE", "completed as exploratory; --phase final needs a final attempt"
        res = R.find_result_dir(attempt)
        T = int(cfg["num_tasks"])
        def finite_list(v, n=None):
            return isinstance(v, list) and len(v) > 0 and (n is None or len(v) == n) and \
                all(isinstance(a, (int, float)) and math.isfinite(a) for a in v)
        R_ = int(cfg["global_rounds"])
        posts = [r for r in _jsonl(os.path.join(res, "v2_global_eval.jsonl")) if r.get("phase") == "post"]
        post = {r.get("task"): r for r in posts}  # unique tasks, each at its boundary round (Codex R6)
        if len(posts) != T or sorted(post) != list(range(T)) or \
                not all(post[t].get("global_round") == t * R_ + R_ - 1 and finite_list(post[t].get("task_acc_all"), t + 1)
                        and finite_list(post[t].get("task_acc_seen"), t + 1) for t in post):
            return "FAILED", f"v2_global_eval: post-boundary tasks {sorted(post)} (need 0..{T - 1}, finite, t+1 each)"
        if cfg["v2_replay_source"] == "real":
            mems = [r for r in _jsonl(os.path.join(res, "v2_memory.jsonl")) if "assign" in r]
            mem = {r.get("boundary"): r for r in mems}
            ids = sorted(str(k) for k in range(int(cfg["num_clients"])))  # JSON object keys are strings
            man = _jsonl(os.path.join(res, "v2_memory_manifest.jsonl"))
            if len(mems) != T - 1 or sorted(mem) != list(range(T - 1)) or \
                    any(not isinstance(r.get("alloc"), dict) or sorted(r["alloc"]) != ids for r in mems) or \
                    sorted(r.get("boundary") for r in man) != list(range(T - 1)) or \
                    any(not isinstance(r.get("clients"), dict) or sorted(r["clients"]) != ids for r in man):
                return "FAILED", f"v2_memory: boundaries {sorted(mem)} / manifest incomplete (need 0..{T - 2}, {len(ids)} clients)"
        if cfg["v2_reconstruction"] != "off":
            recs = _jsonl(os.path.join(res, "v2_reconstruction.jsonl"))
            got = {(r.get("task"), r.get("global_round")) for r in recs
                   if "failed" not in r and "skipped" not in r and finite_list(r.get("F"))}
            need = expected_reconstructions(cfg)
            if got != need or len(recs) != len(need):
                return "FAILED", f"reconstruction ran {len(got)}/{len(need)} scheduled times successfully"
    except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError) as err:
        return "FAILED", f"unreadable evidence ({type(err).__name__}: {err})"
    return None, None


def validate_config(cfg):
    """The checks main.py runs before training (protocol + v2 switches), without building anything."""
    sys.path.insert(0, os.path.join(REPO, "system"))
    from flcore.common import protocol
    from flcore.servers.server_feddms_v2 import NUMERIC, SWITCHES, check_v2
    args = types.SimpleNamespace(**dict(cfg, protocol_dir=os.path.join(REPO, cfg["protocol_dir"])))
    protocol.validate(args, sorted(cfg), extra_switches=(*SWITCHES, *NUMERIC))
    check_v2(args)
    problem = uniform_capacity_problem(cfg)
    if problem:
        raise SystemExit(f"{cfg['method_id']}: {problem}")


PROTECTED = ("optimizer", "local_learning_rate", "batch_size", "local_epochs", "global_rounds", "model", "num_clients",
             "num_tasks", "cpt", "replay_real_synth_ratio", "local_loss_reduction", "local_replay_weight",
             "bn_buffer_policy", "learning_rate_decay", "required_n_train", "cifar_data_mode", "test_images_per_class")


def check_inherited(cfg, dataset, protocol, seed, smoke=False):
    """The v2 overrides must not touch the verified optimization / protocol settings."""
    ref = a01_config(dataset, protocol, seed)
    if smoke:
        ref.update(L.SMOKE)
    bad = {k: (ref.get(k), cfg.get(k)) for k in PROTECTED if ref.get(k) != cfg.get(k)}
    if bad:
        raise SystemExit(f"v2 config changes verified settings: {bad}")


# ---------------------------------------------------------------- CLI
def selection(a, ap):
    methods = []
    if a.suite:
        for s in a.suite.split(","):
            if s not in SUITES:
                ap.error(f"unknown suite {s!r}; see --list")
            methods += SUITES[s]
    if a.method:
        for m in a.method.split(","):
            if m not in METHODS:
                ap.error(f"unknown v2 method {m!r}; see --list")
            methods.append(m)
    datasets = (a.dataset or "cifar10").split(",")
    protocols = (a.protocol or "iid").split(",")
    seeds = [int(s) for s in (a.seed or "0").split(",")]
    budgets = [int(b) for b in (a.memory_budget or str(BASE["v2_memory_budget"])).split(",")]
    concs = [float(c) for c in (a.concentration or str(DEFAULT_CONC)).split(",")]
    for b in budgets:
        if b < 1:
            ap.error("--memory-budget must be >= 1")
    for c in concs:
        if not 0 < c <= 1:
            ap.error("--concentration must be in (0, 1]")
    for d in datasets:
        if d not in M.DATASETS:
            ap.error(f"unknown dataset {d}")
    for p in protocols:
        if p not in M.PROTOCOLS:
            ap.error(f"unknown protocol {p}")
    keys = []
    for m in dict.fromkeys(methods):
        for b in (budgets if uses_budget(m) else [None]):
            for c in (concs if uses_concentration(m) else [DEFAULT_CONC]):
                keys.append(run_key(m, b, c))
    return [(d, p, k, s) for d in datasets for p in protocols for k in dict.fromkeys(keys) for s in seeds]


def print_list():
    print("FedDMS v2 methods (configs/feddms_v2/methods.yaml; alias cells share their target's run):")
    for m, spec in METHODS.items():
        c = cell(m)
        sw = ", ".join(f"{k.replace('v2_', '')}={v}" for k, v in c.items())
        alias = f" (= {spec['alias_of']})" if spec.get("alias_of") else ""
        print(f"  {m:22s} {spec['group']:28s} {spec['desc']}{alias}   [{sw}]")
    print("suites:")
    for s, ms in SUITES.items():
        print(f"  {s:38s} {' '.join(ms)}")
    print(f"memory budgets: {', '.join(map(str, BUDGETS))} (screening 50)   concentration fractions: "
          f"{', '.join(map(str, FRACTIONS))} (default {DEFAULT_CONC})")
    print("v1 methods: bash run.sh --list-methods")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bash run.sh (FedDMS v2)", formatter_class=argparse.RawDescriptionHelpFormatter,
                                 description=__doc__, epilog=EXAMPLES)
    ap.add_argument("--v2", action="store_true", help="route to this launcher (implied by v2 options/methods)")
    ap.add_argument("--list", action="store_true", help="v2 methods and suites")
    ap.add_argument("--status", action="store_true", help="status of v2 runs (with a selection: of those)")
    ap.add_argument("--method", help="comma-separated v2 methods (G00, V2-A21, FedDMS-v2-Core, ...)")
    ap.add_argument("--suite", help="comma-separated suites")
    ap.add_argument("--dataset", help="default cifar10")
    ap.add_argument("--protocol", help="iid | dir05 | dir01 (default iid)")
    ap.add_argument("--seed", "--seeds", dest="seed", help="comma-separated (default 0)")
    ap.add_argument("--memory-budget", help="exemplars per client, comma-separated (default 50)")
    ap.add_argument("--concentration", help="fraction for B = max(1, ceil(f*C_old)), comma-separated (default 0.5)")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--jobs", type=int, default=1, help="concurrent runs (default 1)")
    ap.add_argument("--hardware", default="single_gpu")
    ap.add_argument("--phase", default="exploratory", choices=["exploratory", "final"])
    ap.add_argument("--resume", action="store_true", help="relaunch FAILED / INTERRUPTED runs (from the start)")
    ap.add_argument("--rerun", action="store_true", help="new attempt even for COMPLETED runs (old ones are kept)")
    ap.add_argument("--smoke", action="store_true", help="tiny budgets under outputs/feddms_v2_smoke (never results)")
    ap.add_argument("--dry-run", action="store_true", help="resolve, validate and print; launch nothing")
    ap.add_argument("--allow-env", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--materialize", action="store_true",
                    help="write the resolved configs of the selection to configs/experiments_v2/ (launches nothing)")
    a = ap.parse_args(argv)
    if a.list:
        print_list()
        return 0
    root = os.path.join(REPO, "outputs", "feddms_v2_smoke") if a.smoke else ROOT
    has_sel = bool(a.method or a.suite)
    if a.status:
        return print_status(root, selection(a, ap) if has_sel else None)
    if not has_sel:
        ap.print_help()
        return 0
    runs = selection(a, ap)
    if a.materialize and a.dry_run:
        ap.error("--materialize writes files; it cannot be combined with --dry-run")
    if a.materialize:
        for d, p, k, s in runs:
            path = os.path.join(REPO, "configs", "experiments_v2", d, p, f"{k}__s{s}.yaml")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            cfg = resolve(d, p, k, s, "exploratory", "RUNID")
            cfg["wandb"]["mode"] = "online"
            with open(path, "w") as handle:
                handle.write("# Generated by `bash run.sh --materialize` from configs/feddms_v2 + the verified A01 "
                             "config. Reference copy; do not edit.\n")
                yaml.safe_dump(cfg, handle, sort_keys=False)
        print(f"wrote {len(runs)} configs under configs/experiments_v2/")
        return 0
    hw = yaml.safe_load(open(os.path.join(REPO, "configs", "hardware", f"{a.hardware}.yaml")))
    gpu = str(a.gpu if a.gpu is not None else hw["gpu"])
    phase = "smoke" if a.smoke else a.phase
    commit, dirty = L.git("rev-parse", "HEAD"), bool(L.git("status", "--porcelain", "--untracked-files=no"))
    problems = []
    if phase == "final" and dirty:
        problems.append("--phase final needs a clean git tree")
    env = os.environ.get("CONDA_DEFAULT_ENV")
    if env != "feddms" and not a.allow_env:
        problems.append(f"conda env is {env!r}: run 'conda activate feddms' (or pass --allow-env)")
    data_problem = {d: L.check_data(d) for d in {r[0] for r in runs}}
    plan = []
    for d, p, k, s in runs:
        st, det = L.key_status(d, p, k, s, 5, {}, root)
        if st == "COMPLETED" and det.get("attempt"):
            bad, why = evidence_problem(det["attempt"], resolve(d, p, k, s, phase, "check", a.smoke), phase)
            if bad:
                st, det = bad, dict(det, reason=why)
        if data_problem[d]:
            st, det = "BLOCKED", {"reason": data_problem[d]}
        action = ("launch" if st == "PENDING" or (a.resume and st in ("FAILED", "INTERRUPTED"))
                  or (a.rerun and st in ("COMPLETED", "STALE", "FAILED", "INTERRUPTED")) else "skip")
        plan.append((d, p, k, s, st, action, det))
    print(f"FedDMS v2 selection: {len(runs)} runs | phase {phase} | GPU {gpu} | jobs {a.jobs} | commit {commit[:10]}"
          f"{' (dirty tree)' if dirty else ''} | root {os.path.relpath(root, REPO)}")
    for d, p, k, s, st, action, det in plan:
        print(f"  {action:6s} {wandb_name(d, p, k, s):48s} {d}/{p}/{k}/seed_{s}  {st} {det.get('reason', '')}")
    todo = [r for r in plan if r[5] == "launch"]
    for d, p, k, s, *_ in todo:  # every config resolves and passes main.py's checks before anything starts
        cfg = resolve(d, p, k, s, phase, "dryrun", a.smoke)
        validate_config(cfg)
        check_inherited(cfg, d, p, s, a.smoke)
    print(f"validated {len(todo)} config(s) (protocol hashes, switches, v2 consistency).")
    free_gpu, free_disk = L.gpu_free_mib(gpu), L.disk_free_gib(REPO)
    print(f"GPU {gpu} free: {free_gpu} MiB (need {hw['min_free_gpu_mib']})  |  disk free: {free_disk:.0f} GiB "
          f"(need {hw['min_free_disk_gib']})")
    if a.dry_run:
        print(f"dry run: {len(todo)} would launch; nothing started.")
        return 0
    if problems:
        raise SystemExit("refusing to launch:\n  " + "\n  ".join(problems))
    if not todo:
        print("nothing to launch (completed runs are skipped; --resume / --rerun to start new attempts).")
        return 0
    if free_disk < hw["min_free_disk_gib"]:
        raise SystemExit(f"only {free_disk:.0f} GiB free on disk; need {hw['min_free_disk_gib']}")
    if not a.yes and sys.stdin.isatty():
        if input(f"launch {len(todo)} FedDMS v2 run(s), {a.jobs} at a time, on GPU {gpu}? [y/N] ").strip().lower() != "y":
            print("aborted; nothing started.")
            return 1
    # forced, not defaulted: console lines (client ids), host/argv metadata, git and code stay local (Codex R5 #4)
    os.environ.update(WANDB_CONSOLE="off", WANDB__DISABLE_META="true", WANDB_DISABLE_GIT="true",
                      WANDB_DISABLE_CODE="true")
    return L.launch(todo, root, max(1, a.jobs), gpu, hw, phase, commit, dirty, a.smoke, resolver=resolve)


def print_status(root, runs):
    rows = []
    if runs is None:
        # seed folders only; files such as the launcher's registry.jsonl are skipped (Codex R5 #2)
        for sd in sorted(glob.glob(os.path.join(root, "*", "*", "*", "seed_*"))):
            d, p, k, name = os.path.relpath(sd, root).split(os.sep)
            if os.path.isdir(sd) and name[5:].isdigit():
                rows.append((d, p, k, int(name[5:])))
    else:
        rows = runs
    if not rows:
        print(f"no FedDMS v2 runs under {os.path.relpath(root, REPO)}")
        return 0
    for d, p, k, s in rows:
        st, det = L.key_status(d, p, k, s, 5, {}, root)
        att = det.get("attempt")
        if st == "COMPLETED" and att:  # the same v2 check as planning, not only the shared result files
            bad, why = evidence_problem(att, resolve(d, p, k, s, "exploratory", "check"), "exploratory")
            st, det = (bad, dict(det, reason=why)) if bad else (st, det)
        print(f"  {st:12s} {d}/{p}/{k}/seed_{s}  {os.path.relpath(att, REPO) if att else ''}  {det.get('reason', '')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
