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

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(REPO, "configs", "feddms_v1", "a01_dir05_diag.yaml")
PROTO_ROOT = "outputs/feddms_v1_protocols"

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

SETTINGS = {
    "shared_dir0.5": "cifar100_T5_K20_shared_dir0.5_n450_seed{seed}",
    "shared_dir0.1": "cifar100_T5_K20_shared_dir0.1_n450_seed{seed}",
    "shared_iid": "cifar100_T5_K20_shared_iid_n450_seed{seed}",
    # same T, K, alpha and 10% calibration holdout on the other datasets
    "cifar10_dir0.5": "cifar10_T5_K20_shared_dir0.5_n4500_seed{seed}",
    "imagenet100_dir0.5": "imagenet100_T5_K20_shared_dir0.5_n817_seed{seed}",
}
# Every config (A01 base and the baselines' own) is written for CIFAR-100; a setting of another
# dataset overrides these keys (``lander_lte_path`` / ``nz`` only where the config has them).
HOME = os.path.expanduser("~")
DATASET_OVERRIDES = {
    "cifar10": dict(dataset="CIFAR10", num_classes=10, cpt=2, data_dir=f"{HOME}/data/cifar10-classes",
                    test_images_per_class=1000, required_n_train=4500, nz=100,
                    lander_lte_path="assets/lander/cifar10_clip_vitb32.npy"),
    # scripts/prepare_imagenet100_64.py: 908 train rows (first 817 trainable, 91 calibration) + 50 val
    "imagenet100": dict(dataset="IMAGENET100", num_classes=100, cpt=20, data_dir=f"{HOME}/data/imagenet100_64-classes",
                        train_rows_per_class=908, test_images_per_class=50, required_n_train=817, nz=100,
                        lander_lte_path="assets/lander/imagenet100_clip_vitb32.npy"),
}
OPTIONAL_OVERRIDES = ("nz", "lander_lte_path")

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
    "cifar10_3seed": dict(methods=None, settings=["cifar10_dir0.5"], seeds=[0, 1, 2], confirmatory=False),
    "imagenet100_3seed": dict(methods=None, settings=["imagenet100_dir0.5"], seeds=[0, 1, 2], confirmatory=False),
    "confirmatory": dict(methods=None, settings=list(SETTINGS), seeds=list(range(10)), confirmatory=True),
}


def protocol_hashes(proto_dir):
    with open(os.path.join(REPO, proto_dir, "protocol.json")) as handle:
        meta = json.load(handle)
    return meta["sha256_class_order"], meta["sha256_train_assign"]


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
    family = SETTINGS[setting].split("_")[0]
    for key, value in DATASET_OVERRIDES.get(family, {}).items():
        if key not in OPTIONAL_OVERRIDES or key in cfg:
            cfg[key] = value
    proto = f"{PROTO_ROOT}/{SETTINGS[setting].format(seed=seed)}"
    cfg["protocol_dir"] = proto
    cfg["protocol_sha256_class_order"], cfg["protocol_sha256_train_assign"] = protocol_hashes(proto)
    cfg["seed"] = seed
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
