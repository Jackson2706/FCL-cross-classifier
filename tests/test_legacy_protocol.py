"""Existing baselines under the common protocol: the hookup adds global evaluation rows and
leaves training bit-identical (same final model and RNG digests as without it)."""

import pytest
import test_baseline_pinning as pins
from feddms_fixtures import ROWS
from flcore.common import protocol

# B02, B05, B06, B08 + the FedCIL fix; CPU-runnable (MFCL is slow: ~25 min on CPU)
LEGACY = ["FedLwF", "FedDGR", "FedTARGET", "MFCL", "FedCIL"]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return pins.make_world(str(tmp_path_factory.mktemp("world")))


@pytest.mark.parametrize("name", LEGACY)
def test_hookup_adds_eval_and_keeps_training(name, world, tmp_path, monkeypatch):
    if name in pins.SLOW and not pins.os.environ.get("FEDDMS_SLOW"):
        pytest.skip("slow; set FEDDMS_SLOW=1")
    if name not in pins.NAMES:
        pytest.skip(f"{name} has no recorded hparams")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    plain = pins.run_baseline(name, world, tmp_path / "a", monkeypatch)
    assert "error" not in plain, plain
    # protocol validation and run hashes are covered by the FedDMS tests; stub them here
    monkeypatch.setattr(protocol, "validate", lambda *a, **k: {})
    monkeypatch.setattr(protocol, "run_hashes", lambda *a, **k: {
        k: "x" for k in ("git_commit", "git_dirty_diff_sha256", "config_sha256", "requirements_lock_sha256")})
    hooked = pins.run_baseline(name, world, tmp_path / "b", monkeypatch, common_protocol=True,
                               test_images_per_class=ROWS - 500)  # the synthetic world's test rows per class
    assert hooked == plain
    ev = pins.LAST["server"].global_eval
    assert [r["task"] for r in ev.records] == list(range(pins.T))
    assert all(len(r["acc"]) == pins.T for r in ev.records)
