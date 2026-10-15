"""CPU-only plain-assert tests for the rebuttal runner."""

import csv
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import run_rebuttal_experiments as runner
import aggregate_seeds as agg


def test_deep_merge_and_device():
    merged = runner.deep_merge({"a": {"x": 1, "y": 2}}, {"a": {"x": 3}})
    assert merged == {"a": {"x": 3, "y": 2}}
    assert runner.parse_device("cuda:1") == {"device": "cuda", "device_id": "1"}
    assert runner.parse_device("cpu") == {"device": "cpu"}


def test_matrix_e1_identity_and_seed_reduction():
    path = Path(__file__).parents[1] / "configs" / "rebuttal_experiments.yaml"
    _, runs = runner.load_matrix(path, "cuda:0", ["E1"], None, False)
    assert len(runs) == 35
    assert len({item["run_id"] for item in runs}) == 35
    assert len({str(runner.server_output_path(item["effective_config"]))
                for item in runs}) == 35
    full = next(item for item in runs
                if item["variant"] == "full" and item["seed"] == 0)
    assert full["aliases"] == ["uncertainty_aware", "density_gated_fgsm"]
    assert full["effective_config"]["model"] == "ResNet18"
    assert "_ResNet18_adam_lr0.01_" in str(
        runner.server_output_path(full["effective_config"]))
    _, reduced = runner.load_matrix(path, "cpu", ["E1"], [0], False)
    assert len(reduced) == 7
    assert all(item["preliminary"] and item["cli_seed_reduction"] for item in reduced)
    assert all(item["effective_config"]["device"] == "cpu" for item in reduced)
    assert all(item["effective_config"]["device_id"] == "0" for item in reduced)


def test_without_kd_only_removes_generator_kd_weight():
    path = Path(__file__).parents[1] / "configs" / "rebuttal_experiments.yaml"
    _, runs = runner.load_matrix(path, "cpu", ["E1"], [0], False)
    configs = {
        item["variant"]: item["effective_config"]
        for item in runs
    }
    full = configs["full"]
    without_kd = configs["without_kd"]
    bn_cls = configs["bn_cls"]

    assert without_kd["kd_weight"] == 0.0
    assert full["kd_weight"] == 0.5
    assert without_kd["generator_distillation"] is True
    # load_matrix gives every variant a unique output-identity note.
    variant_specific_keys = {"kd_weight", "note"}
    assert {
        key: value for key, value in without_kd.items()
        if key not in variant_specific_keys
    } == {
        key: value for key, value in full.items()
        if key not in variant_specific_keys
    }

    assert without_kd["reliability_mode"] == "multi_signal"
    assert without_kd["singleton_reliability"] == {
        "mode": "entropy_bn_trust"
    }
    assert without_kd["boundary_mode"] == "fgsm"
    assert without_kd["reliability_mode"] != bn_cls["reliability_mode"]
    assert without_kd["singleton_reliability"] != bn_cls["singleton_reliability"]
    assert without_kd["boundary_mode"] != bn_cls["boundary_mode"]


def test_times_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        base = {
            "times": 2, "model": "M", "dataset": "D", "algorithm": "A",
            "optimizer": "o", "local_learning_rate": 1, "num_tasks": 1,
        }
        (root / "base.yaml").write_text(yaml.safe_dump(base))
        matrix = {
            "schema_version": 1, "family_order": ["E1"],
            "families": {"E1": {"enabled": True, "base_config": str(root / "base.yaml"),
                                "seeds": [0], "variants": {"v": {"overrides": {}}}}},
        }
        path = root / "matrix.yaml"
        path.write_text(yaml.safe_dump(matrix))
        try:
            runner.load_matrix(path, "cpu")
            assert False, "times != 1 must fail"
        except runner.MatrixError:
            pass


def test_strict_json_and_finite():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad.json"
        path.write_text('{"x": NaN}')
        try:
            runner.strict_json_load(path)
            assert False
        except ValueError:
            pass
        try:
            runner.require_finite({"x": [math.inf]})
            assert False
        except ValueError:
            pass


def test_failure_classification_order():
    assert runner.classify_failure(1, True, "CUDA out of memory", []) == "cancelled"
    assert runner.classify_failure(0, False, "CUDA out of memory", ["bad"]) == "deterministic"
    assert runner.classify_failure(1, False, "CUDA out of memory", []) == "transient"
    assert runner.classify_failure(1, False, "ValueError: bad", []) == "deterministic"
    assert runner.classify_failure(1, False, "mysterious", []) == "unknown"


def test_manifest_loader_completed_and_aliases():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "manifest.json").write_text(json.dumps({
            "run_id": "r", "family": "E1", "variant": "full",
            "aliases": ["alias"], "seed": 0, "preliminary": False,
            "effective_config": {"note": "r"},
        }))
        (path / "metrics.json").write_text('{"score": 0.5}')
        (path / "status.json").write_text('{"status": "failed"}')
        assert agg.load_manifest_run(str(path), completed_only=True) is None
        loaded = agg.load_manifest_run(str(path), completed_only=False)
        assert loaded["metrics"]["score"] == 0.5
        assert loaded["aliases"] == ["alias"]


def test_execute_run_uses_fake_subprocess_only():
    """Exercise launch orchestration without importing main.py or touching a GPU."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = {
            "model": "ResNet18", "dataset": "D", "algorithm": "A",
            "optimizer": "adam", "local_learning_rate": 0.01,
            "out_folder": str(root / "server"), "note": "fake", "seed": 0,
            "times": 1, "num_tasks": 1,
        }
        run = {
            "family": "E1", "family_slug": "e1", "variant": "v",
            "variant_slug": "v", "aliases": [], "seed": 0,
            "declared_seeds": [0], "preliminary": False,
            "cli_seed_reduction": False, "config_hash": "1234567890",
            "run_id": "e1__v__seed_0__1234567890",
            "effective_config": config, "base_config": "base.yaml",
            "allow_out_of_order": False,
        }
        original = {
            "OUTPUT_ROOT": runner.OUTPUT_ROOT,
            "run": runner.subprocess.run,
            "git_capture": runner.git_capture,
            "validate": runner.validate_completion,
            "disk": runner.disk_guard,
            "rewrite": runner.rewrite_failed_report,
        }
        calls = []

        def fake_subprocess(command, **kwargs):
            calls.append(command)
            return SimpleNamespace(returncode=0, stdout="fake stdout\n", stderr="")

        try:
            runner.OUTPUT_ROOT = root / "owned"
            runner.subprocess.run = fake_subprocess
            runner.git_capture = lambda *args: "fake"
            runner.validate_completion = lambda run, directory: []
            runner.disk_guard = lambda: None
            runner.rewrite_failed_report = lambda: None
            assert runner.execute_run(run, max_retries=0, resume=False)
            assert len(calls) == 2  # pip freeze metadata + the fake training launch
            assert calls[-1][1].endswith("system/main.py")
            assert (runner.runner_dir(run) / "status.json").is_file()
        finally:
            runner.OUTPUT_ROOT = original["OUTPUT_ROOT"]
            runner.subprocess.run = original["run"]
            runner.git_capture = original["git_capture"]
            runner.validate_completion = original["validate"]
            runner.disk_guard = original["disk"]
            runner.rewrite_failed_report = original["rewrite"]


if __name__ == "__main__":
    test_deep_merge_and_device()
    test_matrix_e1_identity_and_seed_reduction()
    test_without_kd_only_removes_generator_kd_weight()
    test_times_rejected()
    test_strict_json_and_finite()
    test_failure_classification_order()
    test_manifest_loader_completed_and_aliases()
    test_execute_run_uses_fake_subprocess_only()
    print("rebuttal runner tests passed")
