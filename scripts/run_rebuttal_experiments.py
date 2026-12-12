#!/usr/bin/env python
"""Sequential, resumable runner for the rebuttal experiment matrix."""

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs" / "rebuttal"
NONFINITE_WARNING = "[JSON] Warning: replaced non-finite values with null"
TRANSIENT_PATTERNS = (
    "cuda out of memory", "cuda driver initialization failed",
    "cuda driver error", "received signal sigterm", "received signal sighup",
    "no space left on device", "disk quota exceeded", "conda lock",
    "lockerror", "failed to acquire lock",
)
DETERMINISTIC_EXCEPTIONS = (
    "AssertionError", "AttributeError", "ImportError", "KeyError", "NameError",
    "RuntimeError", "SyntaxError", "TypeError", "ValueError",
)


class MatrixError(ValueError):
    pass


def deep_merge(*mappings):
    result = {}
    for mapping in mappings:
        if mapping is None:
            continue
        if not isinstance(mapping, dict):
            raise MatrixError("Overrides must be mappings")
        for key, value in mapping.items():
            if isinstance(value, dict) and isinstance(result.get(key), dict):
                result[key] = deep_merge(result[key], value)
            else:
                result[key] = value
    return result


def slug(value):
    text = re.sub(r"[^a-z0-9]+", "-", str(value).lower()).strip("-")
    if not text:
        raise MatrixError(f"Cannot make a slug from {value!r}")
    return text


def strict_json_load(path):
    def reject(value):
        raise ValueError(f"non-standard JSON constant {value}")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle, parse_constant=reject)


def require_finite(value, location="$"):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite float at {location}")
    if isinstance(value, dict):
        for key, child in value.items():
            require_finite(child, f"{location}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            require_finite(child, f"{location}[{index}]")


def parse_device(text):
    if ":" in text:
        device, device_id = text.split(":", 1)
        if not device or not device_id:
            raise MatrixError(f"Invalid device {text!r}")
        return {"device": device, "device_id": device_id}
    return {"device": text}


def canonical_hash(family, variant, seed, preliminary, config):
    identity = {
        "family": family, "variant": variant, "seed": seed,
        "preliminary": preliminary, "effective_config": config,
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()[:10]


def server_output_path(config):
    # main.py saves args.model in model_str before replacing args.model with a module.
    model_str = config["model"]
    name = (f'{config["dataset"]}_{config["algorithm"]}_{model_str}_'
            f'{config["optimizer"]}_lr{config["local_learning_rate"]}')
    if config.get("note"):
        name += f'_{config["note"]}'
    return (ROOT / config.get("out_folder", "out") / name).resolve()


CODE_ROOT = ROOT


def consumed_config_keys():
    """Names the training code reads from args (attribute, getattr, or *_DEFAULTS keys)."""
    patterns = (r"args\.(\w+)", r"getattr\(\s*(?:self\.)?args\s*,\s*[\"'](\w+)[\"']",
                r"cfdct\[[\"'](\w+)[\"']\]", r"cfdct\.setdefault\([\"'](\w+)[\"']")
    keys = set()
    for path in (CODE_ROOT / "system").rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="replace")
        for pattern in patterns:
            keys.update(re.findall(pattern, text))
        for block in re.findall(r"_DEFAULTS\s*=\s*\{(.*?)\n\}", text, flags=re.S):
            keys.update(re.findall(r"^\s*[\"'](\w+)[\"']\s*:", block, flags=re.M))
    return keys


def protocol_record(config):
    """sha256 of every existing file referenced by *_path keys (immutable protocol inputs)."""
    record = {}
    for key, value in sorted(config.items()):
        if key.endswith("_path") and isinstance(value, str) and Path(value).is_file():
            record[key] = {"path": value, "sha256": hashlib.sha256(Path(value).read_bytes()).hexdigest()}
            sibling = Path(value).parent / "protocol.json"
            if sibling.is_file():
                record[key]["protocol_json_sha256"] = hashlib.sha256(sibling.read_bytes()).hexdigest()
    return record


def load_matrix(path, device="cuda:0", only=None, seeds=None,
                allow_out_of_order=False):
    matrix_path = Path(path).resolve()
    with open(matrix_path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise MatrixError("schema_version must be 1")
    order, families = raw.get("family_order"), raw.get("families")
    if not isinstance(order, list) or not isinstance(families, dict):
        raise MatrixError("family_order and families mapping are required")
    if len(order) != len(set(order)) or any(name not in families for name in order):
        raise MatrixError("family_order must uniquely name every ordered family")
    selected = set(only or [])
    unknown = selected - set(families)
    if unknown:
        raise MatrixError(f"Unknown --only families: {sorted(unknown)}")
    runtime_device = parse_device(device)
    requested_seeds = None if seeds is None else list(dict.fromkeys(seeds))
    runs = []
    for family_name in order:
        family = families[family_name]
        if not isinstance(family, dict):
            raise MatrixError(f"{family_name} must be a mapping")
        if not family.get("enabled", False) or (selected and family_name not in selected):
            continue
        declared = family.get("seeds")
        variants = family.get("variants")
        if not isinstance(declared, list) or not declared or len(declared) != len(set(declared)):
            raise MatrixError(f"{family_name}.seeds must be a non-empty unique list")
        if not all(isinstance(seed, int) and not isinstance(seed, bool) for seed in declared):
            raise MatrixError(f"{family_name}.seeds must contain integers")
        if not isinstance(variants, dict) or not variants:
            raise MatrixError(f"{family_name}.variants must be a non-empty mapping")
        chosen = declared if requested_seeds is None else [
            seed for seed in declared if seed in requested_seeds
        ]
        missing = set(requested_seeds or []) - set(declared)
        if missing:
            raise MatrixError(f"{family_name} does not declare seeds {sorted(missing)}")
        if not chosen:
            raise MatrixError(f"No selected seeds for {family_name}")
        reduced = set(chosen) < set(declared)
        preliminary = bool(family.get("preliminary", False) or reduced)
        base_path = Path(family.get("base_config", ""))
        if not base_path.is_absolute():
            base_path = ROOT / base_path
        with open(base_path, encoding="utf-8") as handle:
            base = yaml.safe_load(handle)
        if not isinstance(base, dict):
            raise MatrixError(f"Base config for {family_name} is not a mapping")
        for variant_name, variant in variants.items():
            if not isinstance(variant, dict):
                raise MatrixError(f"{family_name}.{variant_name} must be a mapping")
            for seed in chosen:
                effective = deep_merge(
                    base, raw.get("common_overrides", {}),
                    family.get("common_overrides", {}),
                    variant.get("overrides", {}),
                    {"seed": seed}, runtime_device,
                )
                # "{seed}" in string values selects per-seed immutable protocol files.
                effective = {key: value.format(seed=seed) if isinstance(value, str) and "{seed}" in value
                             else value for key, value in effective.items()}
                unconsumed = sorted(set(effective) - consumed_config_keys())
                if unconsumed and raw.get("strict_config_keys", False):
                    raise MatrixError(f"{family_name}.{variant_name}: config keys read by no code: {unconsumed}")
                if effective.get("times") != 1:
                    raise MatrixError(
                        f"{family_name}.{variant_name} seed {seed}: times must equal 1")
                # Required to make the existing server persist its artifacts.
                effective["offlog"] = True
                effective["out_folder"] = str(
                    (ROOT / effective.get("out_folder", "out")).resolve())
                # The note is unique but deliberately independent of the hash, avoiding
                # a circular identity (the hash itself covers the effective config).
                effective["note"] = (
                    f"rebuttal_{slug(family_name)}_{slug(variant_name)}_seed_{seed}")
                digest = canonical_hash(
                    family_name, variant_name, seed, preliminary, effective)
                run_id = (f"{slug(family_name)}__{slug(variant_name)}__"
                          f"seed_{seed}__{digest}")
                runs.append({
                    "family": family_name, "family_slug": slug(family_name),
                    "variant": variant_name, "variant_slug": slug(variant_name),
                    "aliases": list(variant.get("aliases", [])), "seed": seed,
                    "declared_seeds": declared, "preliminary": preliminary,
                    "cli_seed_reduction": reduced, "config_hash": digest,
                    "run_id": run_id, "effective_config": effective,
                    "base_config": str(base_path.resolve()),
                    "allow_out_of_order": bool(allow_out_of_order),
                    "unconsumed_config_keys": unconsumed,
                })
    identities = [run["run_id"] for run in runs]
    paths = [(run["family_slug"], run["variant_slug"], run["seed"]) for run in runs]
    if len(identities) != len(set(identities)) or len(paths) != len(set(paths)):
        raise MatrixError("Run identity or runner directory collision")
    return raw, runs


def runner_dir(run):
    return (OUTPUT_ROOT / run["family_slug"] / run["variant_slug"] /
            f'seed_{run["seed"]}')


def git_capture(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return result.stdout.strip()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def disk_guard():
    free = shutil.disk_usage(ROOT).free
    gib = free / (1024 ** 3)
    if gib < 5:
        raise RuntimeError(f"Free disk space is {gib:.1f} GiB; at least 5 GiB required")
    if gib < 15:
        print(f"WARNING: low free disk space: {gib:.1f} GiB (15 GiB recommended)",
              file=sys.stderr)


def acquire_lock():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_ROOT / ".runner.lock"
    if path.exists():
        try:
            old = strict_json_load(path)
            pid = int(old["pid"])
            os.kill(pid, 0)
        except ProcessLookupError:
            print(f"WARNING: removing stale runner lock for dead PID {pid}: {path}",
                  file=sys.stderr)
            path.unlink()
        except Exception as error:
            raise RuntimeError(f"Cannot validate existing runner lock {path}: {error}")
        else:
            raise RuntimeError(f"Another runner is active (PID {pid}): {path}")
    atomic_json(path, {"pid": os.getpid(), "start_time": dt.datetime.now(
        dt.timezone.utc).isoformat()})
    return path


def write_metadata(run, directory, git_commit, git_status):
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / "config_resolved.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(run["effective_config"], handle, sort_keys=True)
    manifest = {key: value for key, value in run.items() if key != "effective_config"}
    manifest.update({
        "effective_config": run["effective_config"],
        "git_commit": git_commit, "git_dirty": bool(git_status),
        "server_output_dir": str(server_output_path(run["effective_config"])),
        "runner_dir": str(directory), "created_at": dt.datetime.now(
            dt.timezone.utc).isoformat(),
    })
    manifest["code_root"] = str(CODE_ROOT)
    manifest["code_tree_sha256"] = code_tree_hash()
    manifest["protocol_inputs"] = protocol_record(run["effective_config"])
    atomic_json(directory / "manifest.json", manifest)
    (directory / "dirty.patch").write_text(
        git_capture("diff", "HEAD", "--", "system", "configs", "scripts", "tests") + "\n", encoding="utf-8")
    (directory / "git_commit.txt").write_text(git_commit + "\n", encoding="utf-8")
    (directory / "git_status.txt").write_text(git_status + ("\n" if git_status else ""),
                                               encoding="utf-8")
    environment = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], cwd=ROOT, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout
    (directory / "environment.txt").write_text(environment, encoding="utf-8")


def code_tree_hash():
    """sha256 over every file of the executed code tree (system/), path-sorted."""
    digest = hashlib.sha256()
    for path in sorted((CODE_ROOT / "system").rglob("*.py")):
        digest.update(str(path.relative_to(CODE_ROOT)).encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def link_server_output(directory, target):
    link = directory / "server_output"
    path_file = directory / "server_output_path.txt"
    if link.is_symlink() or link.exists():
        link.unlink()
    try:
        link.symlink_to(target, target_is_directory=True)
        if path_file.exists():
            path_file.unlink()
    except OSError:
        path_file.write_text(str(target) + "\n", encoding="utf-8")


def copy_artifacts(server_dir, directory, algorithm):
    sources = {
        "metrics.json": server_dir / "metrics_summary.json",
        "metrics.csv": server_dir / "Global" / "metrics.csv",
        "accuracy_matrix.csv":
            server_dir / "Global" / f"{algorithm}_accuracy_matrix.csv",
    }
    for destination, source in sources.items():
        if source.is_file():
            shutil.copy2(source, directory / destination)


def validate_completion(run, directory):
    errors = []
    server_dir = server_output_path(run["effective_config"])
    logs = ""
    for name in ("stdout.log", "stderr.log"):
        path = directory / name
        if not path.is_file():
            errors.append(f"missing {name}")
        else:
            logs += path.read_text(encoding="utf-8", errors="replace")
    if NONFINITE_WARNING in logs:
        errors.append("captured non-finite JSON replacement warning")
    # Only OursV2 writes a server-side final checkpoint; baseline servers
    # (FedTARGET, FedDGR, ...) legitimately produce none, so require it only there.
    checkpoint = server_dir / "checkpoints" / "final_model.pt"
    if run["effective_config"]["algorithm"] == "Ours_v2":
        if not checkpoint.is_file():
            errors.append("missing final checkpoint")
        else:
            try:
                import torch
                loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
                if not isinstance(loaded, dict):
                    raise ValueError("checkpoint is not a mapping")
            except Exception as error:
                errors.append(f"checkpoint not loadable: {error}")
    metrics = server_dir / "metrics_summary.json"
    if not metrics.is_file():
        errors.append("missing metrics_summary.json")
    else:
        try:
            require_finite(strict_json_load(metrics))
        except Exception as error:
            errors.append(f"invalid metrics: {error}")
    # Asynchronous runs under partial participation report per-client-stage
    # continual metrics (async.per_client_stage_continual_metrics.*) rather than a
    # single global num_tasks x num_tasks accuracy matrix, so the matrix may be
    # absent. Accept those provided the async metrics block is present and finite.
    is_async = bool(run["effective_config"].get("async_mode", False))
    matrix = server_dir / "Global" / f'{run["effective_config"]["algorithm"]}_accuracy_matrix.csv'
    if not matrix.is_file():
        if not is_async:
            errors.append("missing accuracy matrix")
        elif metrics.is_file():
            try:
                summary = strict_json_load(metrics)
                macro = (summary.get("async", {})
                         .get("per_client_stage_continual_metrics", {})
                         .get("macro_average", {}))
                if not macro:
                    errors.append("async run missing per-client-stage metrics")
                else:
                    require_finite(macro)
            except Exception as error:
                errors.append(f"invalid async metrics: {error}")
    else:
        try:
            with open(matrix, newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            expected = int(run["effective_config"]["num_tasks"])
            if len(rows) != expected or any(len(row) != expected for row in rows):
                errors.append(
                    f"accuracy matrix shape is {[len(r) for r in rows]}, expected "
                    f"{expected}x{expected}")
            for row in rows:
                require_finite([float(cell) for cell in row])
        except Exception as error:
            errors.append(f"invalid accuracy matrix: {error}")
    resolved = server_dir / "resolved_config.json"
    if not resolved.is_file():
        errors.append("missing resolved_config.json")
    else:
        try:
            config = strict_json_load(resolved)
            require_finite(config)
            for field in ("note", "seed", "times", "dataset", "algorithm"):
                if config.get(field) != run["effective_config"].get(field):
                    errors.append(f"resolved config identity mismatch: {field}")
        except Exception as error:
            errors.append(f"invalid resolved config: {error}")
    if not (directory / "git_commit.txt").is_file():
        errors.append("missing git commit")
    copy_artifacts(server_dir, directory, run["effective_config"]["algorithm"])
    return errors


def classify_failure(returncode, interrupted, text, artifact_errors):
    if interrupted:
        return "cancelled"
    if returncode == 0:
        return "deterministic"
    if returncode in (-signal.SIGTERM, -signal.SIGHUP):
        return "transient"
    lowered = text.lower()
    if any(pattern in lowered for pattern in TRANSIENT_PATTERNS):
        return "transient"
    if any(exception in text for exception in DETERMINISTIC_EXCEPTIONS):
        return "deterministic"
    return "unknown"


def prior_family_complete(raw, family_name):
    index = raw["family_order"].index(family_name)
    if index == 0:
        return True
    previous = raw["family_order"][index - 1]
    family = raw["families"][previous]
    if not family.get("enabled", False):
        return True
    for variant in family.get("variants", {}):
        for seed in family.get("seeds", []):
            status = (OUTPUT_ROOT / slug(previous) / slug(variant) /
                      f"seed_{seed}" / "status.json")
            try:
                if strict_json_load(status).get("status") != "completed":
                    return False
            except (OSError, ValueError, json.JSONDecodeError):
                return False
    return True


def rewrite_failed_report():
    rows = []
    for path in OUTPUT_ROOT.glob("*/*/seed_*/status.json"):
        try:
            status = strict_json_load(path)
            manifest = strict_json_load(path.parent / "manifest.json")
        except Exception:
            continue
        if status.get("status") != "failed":
            continue
        rows.append([
            manifest.get("family"), manifest.get("variant"), manifest.get("seed"),
            manifest.get("run_id"), status.get("attempt"), status.get("returncode"),
            status.get("failure_class"), status.get("reason"),
            str(path.parent), manifest.get("server_output_dir"),
        ])
    target = OUTPUT_ROOT / "failed_runs.csv"
    fd, temporary = tempfile.mkstemp(prefix=".failed_runs.", dir=OUTPUT_ROOT)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["family", "variant", "seed", "run_id", "attempt",
                             "returncode", "failure_class", "reason", "runner_dir",
                             "server_output_dir"])
            writer.writerows(sorted(rows))
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def execute_run(run, max_retries, resume):
    directory = runner_dir(run)
    status_path = directory / "status.json"
    if resume and status_path.is_file():
        try:
            if strict_json_load(status_path).get("status") == "completed":
                print(f"SKIP completed {run['run_id']}")
                return True
        except Exception:
            pass
    git_commit = git_capture("rev-parse", "HEAD")
    git_status = git_capture("status", "--short")
    write_metadata(run, directory, git_commit, git_status)
    server_dir = server_output_path(run["effective_config"])
    link_server_output(directory, server_dir)
    config_path = directory / "config_resolved.yaml"
    command = [sys.executable, str(CODE_ROOT / "system" / "main.py"),
               "--cfp", str(config_path), "--note",
               run["effective_config"]["note"]]
    for attempt in range(1, max_retries + 2):
        disk_guard()
        attempt_dir = directory / "attempts" / f"attempt_{attempt:03d}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(status_path, {
            "status": "running", "attempt": attempt, "command": command,
            "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "preliminary": run["preliminary"],
        })
        interrupted = False
        try:
            # Stream to files so long runs are observable while they execute.
            with open(attempt_dir / "stdout.log", "w", encoding="utf-8") as out, \
                    open(attempt_dir / "stderr.log", "w", encoding="utf-8") as err:
                returncode = subprocess.run(command, cwd=ROOT, text=True, stdout=out,
                                            stderr=err, env={**os.environ, "PYTHONUNBUFFERED": "1"}).returncode
        except KeyboardInterrupt:
            interrupted, returncode = True, -signal.SIGINT
        stdout = (attempt_dir / "stdout.log").read_text(encoding="utf-8", errors="replace")
        stderr = (attempt_dir / "stderr.log").read_text(encoding="utf-8", errors="replace")
        shutil.copy2(attempt_dir / "stdout.log", directory / "stdout.log")
        shutil.copy2(attempt_dir / "stderr.log", directory / "stderr.log")
        errors = validate_completion(run, directory) if returncode == 0 else []
        if returncode == 0 and not errors:
            atomic_json(status_path, {
                "status": "completed", "attempt": attempt, "returncode": 0,
                "preliminary": run["preliminary"], "completed_at": dt.datetime.now(
                    dt.timezone.utc).isoformat(),
            })
            rewrite_failed_report()
            disk_guard()
            print(f"COMPLETED {run['run_id']}")
            return True
        combined = stdout + "\n" + stderr
        failure_class = classify_failure(returncode, interrupted, combined, errors)
        reason = "; ".join(errors) if errors else (
            "user interrupt" if interrupted else f"process exited {returncode}")
        atomic_json(attempt_dir / "result.json", {
            "returncode": returncode, "failure_class": failure_class,
            "artifact_errors": errors, "reason": reason,
        })
        retry = failure_class == "transient" and attempt <= max_retries
        if retry:
            print(f"RETRY {run['run_id']} after transient failure ({attempt})",
                  file=sys.stderr)
            disk_guard()
            continue
        atomic_json(status_path, {
            "status": "cancelled" if failure_class == "cancelled" else "failed",
            "attempt": attempt, "returncode": returncode,
            "failure_class": failure_class, "reason": reason,
            "preliminary": run["preliminary"], "completed_at": dt.datetime.now(
                dt.timezone.utc).isoformat(),
        })
        rewrite_failed_report()
        disk_guard()
        if interrupted:
            raise KeyboardInterrupt
        print(f"FAILED {run['run_id']}: {failure_class}: {reason}", file=sys.stderr)
        return False


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", default="configs/rebuttal_experiments.yaml")
    parser.add_argument("--output-root", default=None,
                        help="runner records root (default outputs/rebuttal)")
    parser.add_argument("--code-root", default=None,
                        help="immutable Source snapshot whose system/main.py is executed")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-retries", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--allow-out-of-order", action="store_true")
    parser.add_argument("--keep-going", action="store_true",
                        help="Skip a run that fails after retries and continue the "
                             "matrix instead of halting (records it in failed_runs.csv).")
    args = parser.parse_args(argv)
    args.only = [item for group in args.only for item in group.split(",") if item]
    if args.max_retries < 0:
        parser.error("--max-retries must be non-negative")
    return args


def main(argv=None):
    args = parse_args(argv)
    global OUTPUT_ROOT, CODE_ROOT
    if args.output_root:
        OUTPUT_ROOT = Path(args.output_root).resolve()
    if args.code_root:
        CODE_ROOT = Path(args.code_root).resolve()
    raw, runs = load_matrix(args.matrix, args.device, args.only, args.seeds,
                            args.allow_out_of_order)
    lock = acquire_lock()
    try:
        dirty_tracked = git_capture(
            "status", "--short", "--untracked-files=no", "--",
            "system", "configs", "scripts")
        if dirty_tracked:
            print("WARNING: dirty tracked experiment files: " +
                  " | ".join(dirty_tracked.splitlines()), file=sys.stderr)
        print(f"Planned runs: {len(runs)}")
        seen_families = set()
        for run in runs:
            family = run["family"]
            if family not in seen_families:
                if not args.allow_out_of_order and not prior_family_complete(raw, family):
                    raise RuntimeError(
                        f"Family {family} is blocked: its preceding enabled family "
                        "is not complete (use --allow-out-of-order to override)")
                seen_families.add(family)
            directory = runner_dir(run)
            server_dir = server_output_path(run["effective_config"])
            command = [sys.executable, str(CODE_ROOT / "system" / "main.py"),
                       "--cfp", str(directory / "config_resolved.yaml"),
                       "--note", run["effective_config"]["note"]]
            if args.dry_run:
                print(f"PLAN {run['run_id']}")
                print(f"  runner: {directory}")
                print(f"  server: {server_dir}")
                print("  command: " + " ".join(command))
                continue
            if not execute_run(run, args.max_retries, args.resume):
                if args.keep_going:
                    print(f"WARNING: {run['run_id']} failed; --keep-going set, "
                          "continuing to next run.", file=sys.stderr)
                    continue
                raise RuntimeError("Matrix stopped after a non-retryable failure")
        return 0
    finally:
        if lock.exists():
            lock.unlink()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (MatrixError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
