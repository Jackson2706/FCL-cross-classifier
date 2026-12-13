"""Startup checks for the FedDMS v1 protocol. Every failure raises ProtocolError.

The run must use: a protocol directory made by scripts/make_fcl_protocol.py with
shared class order, pinned array hashes, K/T/cpt equal to the config, the
calibration split (n_train == required_n_train, 450 for CIFAR-100), normalized
partitioned data, FedAvg BN buffers, synchronous full participation, one latent
size everywhere, and every method switch written explicitly in the config.
"""

import hashlib
import json
import os

import numpy as np

COMMON_SWITCHES = ("method_id", "generator_replay", "replay_mode", "consolidation_kd_weight")


class ProtocolError(ValueError):
    pass


def array_sha256(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def protocol_paths(protocol_dir):
    return {name: os.path.join(protocol_dir, f"{name}.npy") for name in ("class_order", "train_assign")}


def _require(cond, message):
    if not cond:
        raise ProtocolError(message)


def validate(args, explicit_keys, extra_switches=(), legacy=False):
    """``explicit_keys``: keys literally present in the config file. ``legacy``: an existing
    repo baseline run under the common protocol; it keeps its own aggregation, so the BN
    buffer policy is not imposed."""
    missing = [k for k in (*COMMON_SWITCHES, *extra_switches) if k not in explicit_keys]
    _require(not missing, f"method switches must be explicit in the config: missing {missing}")
    _require(getattr(args, "cifar_data_mode", None) == "partitioned_normalized",
             "cifar_data_mode must be partitioned_normalized")
    _require(legacy or getattr(args, "bn_buffer_policy", None) == "fedavg_buffers",
             "bn_buffer_policy must be fedavg_buffers")
    _require(float(args.join_ratio) == 1.0 and not args.random_join_ratio and float(args.client_drop_rate) == 0.0,
             "synchronous full participation required (join_ratio 1, no random join, no drops)")
    _require(not getattr(args, "async_mode", False), "async_mode is not supported")
    pdir = getattr(args, "protocol_dir", None)
    _require(pdir and os.path.isdir(pdir), f"protocol_dir not found: {pdir}")
    with open(os.path.join(pdir, "protocol.json")) as handle:
        meta = json.load(handle)
    paths = protocol_paths(pdir)
    class_order, assign = np.load(paths["class_order"]), np.load(paths["train_assign"])
    for name, arr in (("class_order", class_order), ("train_assign", assign)):
        digest = array_sha256(arr)
        _require(digest == meta[f"sha256_{name}"], f"{name}.npy does not match protocol.json")
        pinned = getattr(args, f"protocol_sha256_{name}", None)
        _require(pinned is not None, f"protocol_sha256_{name} must be pinned in the config")
        _require(digest == pinned, f"{name} sha256 {digest} != pinned {pinned}")
    _require(meta["order"] == "shared" and (class_order == class_order[0]).all(), "shared class order required")
    _require(meta["num_clients"] == args.num_clients, f"protocol K={meta['num_clients']} != num_clients={args.num_clients}")
    _require(meta["num_tasks"] == args.num_tasks, f"protocol T={meta['num_tasks']} != num_tasks={args.num_tasks}")
    _require(meta["num_classes"] == args.num_classes, "protocol num_classes != num_classes")
    _require(args.cpt * args.num_tasks == args.num_classes, "cpt * num_tasks must equal num_classes")
    required = int(getattr(args, "required_n_train", 450))
    _require(meta["n_train_per_class"] == required and assign.shape[1] == required,
             f"protocol n_train={meta['n_train_per_class']} must equal required_n_train={required} (calibration holdout)")
    nz = getattr(args, "nz", None)
    from utils.data_utils import dataset_geometry
    expected_nz = dataset_geometry(args.dataset)[1]
    _require(nz is None or int(nz) == expected_nz, f"nz={nz} disagrees with server/client/generator nz={expected_nz}")
    return meta


def file_sha256(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def run_hashes(args, config_path):
    """Reproducibility identity of a run, stored in manifests, snapshots and W&B."""
    import subprocess
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

    def git(*cmd):
        try:
            return subprocess.run(["git", "-C", repo, *cmd], capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return None

    lock = os.path.join(repo, "requirements.lock")
    diff = git("diff", "HEAD")
    return {
        "git_commit": (git("rev-parse", "HEAD") or "").strip() or None,
        "git_dirty_diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None,
        "config_sha256": file_sha256(config_path) if config_path and os.path.exists(config_path) else None,
        "requirements_lock_sha256": file_sha256(lock) if os.path.exists(lock) else None,
        "protocol_sha256_class_order": getattr(args, "protocol_sha256_class_order", None),
        "protocol_sha256_train_assign": getattr(args, "protocol_sha256_train_assign", None),
        "seed": int(getattr(args, "seed", 0)),
        "method_id": getattr(args, "method_id", None),
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
    }
