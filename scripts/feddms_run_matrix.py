#!/usr/bin/env python3
"""Resumable runner for FedDMS run matrices (--jobs N runs share the GPU; default 1).

    python -B scripts/feddms_run_matrix.py plan   --matrix screening_seed0 [--hours-per-run 4]
    python -B scripts/feddms_run_matrix.py run    --matrix screening_seed0 [--dry-run]

A matrix is methods x settings x seeds. Each run gets a generated config under
``outputs/feddms_v1/matrices/<matrix>/configs/`` (base config + method overrides +
protocol + seed), a log, and a ``DONE`` marker holding the exit status; finished
runs are skipped on resume. ``plan`` prints the run list and a GPU-hour estimate
(measured seconds per run from finished runs when available).

Refuses to start outside the ``feddms`` conda env unless --allow-env is given
(recorded in the matrix manifest). Sets CUBLAS_WORKSPACE_CONFIG=:4096:8.
Confirmatory matrices also need --confirmed-by-jackson.

``--jobs N`` keeps N runs on the GPU at once (each is its own process with its own seed, so a
run's result does not depend on N); CPU threads are split evenly between them. Check
``nvidia-smi`` memory before raising N: a run that hits CUDA OOM fails and is retried on resume.
"""

import argparse
import copy
import json
import os
import subprocess
import sys
import time
import types

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(REPO, "configs", "feddms_v1", "a01_dir05_diag.yaml")

FEDDMS_OFF = {"feddms_assignment": "none", "feddms_projection": "none", "feddms_projection_scope": "personalized",
              "feddms_replay": "uniform", "feddms_transfer": "uploads"}
# Pre-registered constants (Round 2/3): probes per class, rho, gamma clip, top-m; conflict search limits
# (addendum: max 5 passes; the candidate cap is configurable and logged).
FEDDMS_COMMON = {"feddms_probes_per_class": 10, "feddms_rho": 0.5, "feddms_gamma_min": 0.01, "feddms_gamma_max": 5.0,
                 "feddms_top_m": 5, "feddms_conflict_max_passes": 5, "feddms_conflict_candidate_cap": 2000}

# Method id -> config overrides on the A01 base. None = not implemented yet (refused).
METHODS = {
    "B01": {"method_id": "B01", "generator_replay": False},
    "A01": {"method_id": "A01"},
    "B03": {"method_id": "B03", "consolidation_kd_weight": 1.0},
    # FedDMS controls and method (addendum "Variant mapping"); all use B03's C1 weight.
    **{mid: {"method_id": mid, "algorithm": "FedDMS", "consolidation_kd_weight": 1.0, **FEDDMS_COMMON,
             **dict(FEDDMS_OFF, **sw)} for mid, sw in {
        "A02": {"feddms_transfer": "probe"},
        "A03": {"feddms_projection": "margin", "feddms_projection_scope": "global", "feddms_transfer": "projected_global"},
        "A04": {"feddms_projection": "kl", "feddms_projection_scope": "global", "feddms_transfer": "projected_global"},
        "A05": {"feddms_assignment": "uniform", "feddms_projection": "margin", "feddms_transfer": "steward"},
        "A06": {"feddms_assignment": "conflict", "feddms_replay": "partitioned"},
        "A07": {"feddms_assignment": "random", "feddms_projection": "margin", "feddms_replay": "partitioned",
                "feddms_transfer": "steward"},
        "A08": {"feddms_assignment": "conflict", "feddms_projection": "margin", "feddms_transfer": "steward"},
        "Ours": {"feddms_assignment": "conflict", "feddms_projection": "margin", "feddms_replay": "partitioned",
                 "feddms_transfer": "steward"},
    }.items()},
    # External baselines (docs/FedDMS_baseline_registry.md): a string = the method's own config,
    # used as the base instead of A01.
    "B02": "b02_fedlwf_dir05.yaml", "B04": "b04_affcl_dir05.yaml", "B05": "b05_feddgr_dir05.yaml",
    "B06": "b06_target_dir05.yaml", "B07": "b07_lander_dir05.yaml", "B08": "b08_mfcl_dir05.yaml", "B09": "b09_can_dir05.yaml",
    # reference table (real-exemplar / other-memory)
    "B10": "b10_fedmra_dir05.yaml", "B11": "b11_rescene_dir05.yaml", "B12a": "b12a_pro_dir05.yaml",
    "B12b": "b12b_promax_dir05.yaml", "B13": "b13_fedcbdr_dir05.yaml",
}
MAIN_TABLE = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B09"]
REFERENCE_TABLE = ["B10", "B11", "B12a", "B12b", "B13"]
SNAPSHOT_KEYS = ("snapshot_dir", "snapshot_boundaries", "snapshot_rounds")

CONFIGS = os.path.join(REPO, "configs")


def _yaml(kind, name):
    with open(os.path.join(CONFIGS, kind, f"{name}.yaml")) as handle:
        return yaml.safe_load(handle)


# configs/datasets/*.yaml: overrides applied on top of each method config (all written for CIFAR-100);
# configs/protocols/*.yaml: client data distribution. Setting "<dataset>/<protocol>" -> protocol files.
DATASETS = {name: _yaml("datasets", name) for name in ("cifar10", "cifar100", "imagenet100_64")}
PROTOCOLS = {name: _yaml("protocols", name) for name in ("iid", "dir05", "dir01")}
SETTINGS = {f"{d}/{p}": f"{ds['protocol_prefix']}_{ps['tag']}_n{ds['n_train']}_seed{{seed}}"
            for d, ds in DATASETS.items() for p, ps in PROTOCOLS.items()}
SETTING_DATASET = {key: key.split("/")[0] for key in SETTINGS}
SETTING_PROTOCOL = {key: key.split("/")[1] for key in SETTINGS}
# historical CIFAR-100 setting names (exploratory matrices, run names)
for old, proto in (("shared_dir0.5", "dir05"), ("shared_dir0.1", "dir01"), ("shared_iid", "iid")):
    SETTINGS[old], SETTING_DATASET[old], SETTING_PROTOCOL[old] = SETTINGS[f"cifar100/{proto}"], "cifar100", proto


def dataset_overrides(setting, cfg):
    spec = DATASETS[SETTING_DATASET[setting]]
    optional = set(spec.get("optional_overrides") or [])
    out = {}
    for key, value in (spec.get("overrides") or {}).items():
        if key not in optional or key in cfg:
            out[key] = os.path.expanduser(value) if key == "data_dir" else value
    return out


MATRICES = {
    "screening_seed0": dict(methods=["B01", "B03", "A02", "A03", "A05", "A07", "A08", "A06", "Ours"],
                            settings=["shared_dir0.5"], seeds=[0], confirmatory=False),
    "exploratory_3seed": dict(methods=None, settings=["shared_dir0.5"], seeds=[0, 1, 2], confirmatory=False),
    "factorial_3seed": dict(methods=["B03", "A08", "A06", "Ours"], settings=["shared_dir0.5"], seeds=[0, 1, 2],
                            confirmatory=False),
    "baselines_seed0": dict(methods=MAIN_TABLE, settings=["shared_dir0.5"], seeds=[0], confirmatory=False),
    "reference_seed0": dict(methods=REFERENCE_TABLE, settings=["shared_dir0.5"], seeds=[0], confirmatory=False),
    "baselines_3seed": dict(methods=MAIN_TABLE + REFERENCE_TABLE, settings=["shared_dir0.5"], seeds=[0, 1, 2],
                            confirmatory=False),
    "cifar10_3seed": dict(methods=None, settings=["cifar10/dir05"], seeds=[0, 1, 2], confirmatory=False),
    "imagenet100_3seed": dict(methods=None, settings=["imagenet100_64/dir05"], seeds=[0, 1, 2], confirmatory=False),
    "confirmatory": dict(methods=None, settings=["shared_dir0.5", "shared_dir0.1", "shared_iid"], seeds=list(range(10)),
                         confirmatory=True),
}


def protocol_hashes(cfg):
    """Pins of the partition rebuilt in memory from configs/protocols/<cfg['protocol']>.yaml (no files)."""
    sys.path.insert(0, os.path.join(REPO, "system"))
    from flcore.common import protocol
    order, assign, _ = protocol.arrays(types.SimpleNamespace(**cfg))
    return protocol.array_sha256(order), protocol.array_sha256(assign)


def run_config(method, setting, seed):
    if METHODS.get(method) is None:
        raise SystemExit(f"method {method} is not implemented yet (see the baseline registry)")
    spec = METHODS[method]
    own = isinstance(spec, str)
    with open(os.path.join(os.path.dirname(BASE), spec) if own else BASE) as handle:
        cfg = yaml.safe_load(handle)
    for key in SNAPSHOT_KEYS:  # snapshots only in the Stage 2 diagnostic run
        cfg.pop(key, None)
    if not own:
        cfg.update(copy.deepcopy(spec))
    cfg.update(dataset_overrides(setting, cfg))
    cfg["data_dir"] = os.path.expanduser(DATASETS[SETTING_DATASET[setting]]["record"]["root"])
    cfg["protocol"], cfg["seed"] = SETTING_PROTOCOL[setting], seed
    cfg["protocol_sha256_class_order"], cfg["protocol_sha256_train_assign"] = protocol_hashes(cfg)
    name = f"{method}-{setting}_K20_T5-s{seed}"
    cfg["note"] = name
    cfg["wandb"] = dict(cfg.get("wandb", {}), group=f"{method}/{cfg['dataset']}/{setting}_K20_T5", name=name)
    return name, cfg


def save_folder(root, cfg):
    """Mirror of Server.__init__'s save_folder naming."""
    return os.path.join(root, "runs", f"{cfg['dataset']}_{cfg['algorithm']}_{cfg['model']}_{cfg['optimizer']}"
                                      f"_lr{cfg['local_learning_rate']}_{cfg['note']}")


def runs_of(matrix, methods):
    spec = MATRICES[matrix]
    methods = methods or spec["methods"]
    if not methods:
        raise SystemExit(f"matrix {matrix} needs --methods (chosen by the pre-registered screening rule)")
    return [(m, st, s) for s in spec["seeds"] for st in spec["settings"] for m in methods]  # seed-major: a full table per seed first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["plan", "run"])
    ap.add_argument("--matrix", required=True, choices=sorted(MATRICES))
    ap.add_argument("--methods", nargs="*")
    ap.add_argument("--hours-per-run", type=float, default=4.0, help="estimate when no measured runtime exists")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="runs on the GPU at once")
    ap.add_argument("--allow-env", action="store_true")
    ap.add_argument("--confirmed-by-jackson", action="store_true")
    a = ap.parse_args()

    root = os.path.join(REPO, "outputs", "feddms_v1", "matrices", a.matrix)
    runs = runs_of(a.matrix, a.methods)
    measured = []
    for m, st, s in runs:
        if METHODS.get(m) is None:
            continue
        summary = os.path.join(save_folder(root, run_config(m, st, s)[1]), "run_summary.json")
        if os.path.exists(summary):
            with open(summary) as handle:
                measured.append(json.load(handle)["wall_seconds"] / 3600)
    per_run = sum(measured) / len(measured) if measured else a.hours_per_run
    print(f"{a.matrix}: {len(runs)} runs, est {per_run:.2f} GPU-h/run "
          f"({'measured' if measured else 'assumed'}), total {per_run * len(runs):.1f} GPU-h "
          f"= {per_run * len(runs) / 24:.1f} GPU-days on one card")
    if a.action == "plan":
        for r in runs:
            print("  ", *r, "" if METHODS.get(r[0]) else "(NOT IMPLEMENTED)")
        return

    if MATRICES[a.matrix]["confirmatory"] and not a.confirmed_by_jackson:
        raise SystemExit("confirmatory matrices need Jackson's go-ahead (--confirmed-by-jackson)")
    env = os.environ.get("CONDA_DEFAULT_ENV")
    if env != "feddms" and not a.allow_env:
        raise SystemExit(f"refusing to run in conda env {env!r}; activate feddms or pass --allow-env")
    os.makedirs(os.path.join(root, "configs"), exist_ok=True)
    with open(os.path.join(root, "matrix_manifest.json"), "w") as handle:
        json.dump({"matrix": a.matrix, "runs": runs, "conda_env": env, "allow_env_override": a.allow_env}, handle)
    threads = str(max(1, (os.cpu_count() or 1) // max(1, a.jobs)))
    child_env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONDONTWRITEBYTECODE="1",
                     OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads)
    running, failed = {}, []

    def reap(block):
        while running and (block or any(p.poll() is not None for p in running.values())):
            for name, p in list(running.items()):
                if p.poll() is None:
                    continue
                proc, done, started, log = running.pop(name)._meta
                log.close()
                if p.returncode == 0:
                    with open(done, "w") as handle:
                        json.dump({"status": 0, "seconds": time.time() - started}, handle)
                    print("done:", name, flush=True)
                else:
                    failed.append(name)
                    print(f"FAILED: {name} (status {p.returncode}); see its log", flush=True)
            if block and running:
                time.sleep(5)
            elif not block:
                return

    for m, st, s in runs:
        name, cfg = run_config(m, st, s)
        run_dir = save_folder(root, cfg)
        done = os.path.join(run_dir, "DONE")
        if os.path.exists(done):
            print("skip (done):", name)
            continue
        cfg["out_folder"] = os.path.relpath(os.path.join(root, "runs"), REPO)
        cfg_path = os.path.join(root, "configs", f"{name}.yaml")
        with open(cfg_path, "w") as handle:
            yaml.safe_dump(cfg, handle, sort_keys=False)
        cmd = [sys.executable, "-B", "system/main.py", "--cfp", cfg_path]
        print("run:", name, *cmd, flush=True)
        if a.dry_run:
            continue
        while len(running) >= max(1, a.jobs):
            reap(block=False)
            time.sleep(5)
        if failed:
            break  # stop launching after a failure; let the running ones finish
        os.makedirs(run_dir, exist_ok=True)
        log = open(os.path.join(root, f"{name}.log"), "w")
        p = subprocess.Popen(cmd, cwd=REPO, env=child_env, stdout=log, stderr=subprocess.STDOUT)
        p._meta = (p, done, time.time(), log)
        running[name] = p
    reap(block=True)
    if failed:
        raise SystemExit(f"failed: {', '.join(failed)}. Re-run to resume (finished runs are skipped).")

if __name__ == "__main__":
    main()
