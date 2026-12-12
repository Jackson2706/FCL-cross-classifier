"""Pin the retained independent baselines before/after refactoring shared base classes.

Each baseline runs through the real ``main.run`` on the tiny synthetic world
(8 classes, K = 2, T = 4, 1 round per task, 1 local epoch, CPU), using its historical
hparams (tests/fixtures/baseline_hparams, from the History tag, see README) with tiny
overrides. The digest of the final global model and the RNG states is compared
with tests/fixtures/baseline_pins.json. ``FEDDMS_RECORD_PINS=1`` (re)records.
Baselines that cannot run on this world are pinned as their error type, so a
change in failure behaviour is caught too.
"""

import json
import os
import random
from argparse import Namespace

import numpy as np
import pytest
import torch
from feddms_fixtures import CPT, K, NUM_CLASSES, REPO, T, digest, make_world

HP = os.path.join(REPO, "tests", "fixtures", "baseline_hparams")
PINS = os.path.join(REPO, "tests", "fixtures", "baseline_pins.json")
ALGORITHM = {"AFFCL": "PreciseFCL", "GLFC": "GLFC"}
NAMES = sorted(f[:-5] for f in os.listdir(HP))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(str(tmp_path_factory.mktemp("world")))


LAST = {}  # the last server built, for tests that inspect it


def run_baseline(name, world, tmp_path, monkeypatch, **overrides):
    import main
    from flcore.servers import serverbase
    data_dir, proto_dir, _ = world
    with open(os.path.join(HP, f"{name}.json")) as handle:
        cfg = json.load(handle)
    cfg.update(
        algorithm=ALGORITHM.get(name, cfg["algorithm"]), dataset="CIFAR100", num_classes=NUM_CLASSES, cpt=CPT,
        num_tasks=T, num_clients=K, global_rounds=1, local_epochs=1, batch_size=8, device="cpu", seed=0,
        wandb=False, offlog=False, log=False, out_folder=str(tmp_path / "out"), note=None, times=1, prev=0,
        cifar_data_mode="partitioned_normalized", data_dir=data_dir,
        class_order_path=os.path.join(proto_dir, "class_order.npy"),
        partition_path=os.path.join(proto_dir, "train_assign.npy"),
        tgm=cfg.get("tgm", True), coreset=cfg.get("coreset", False), nt=None, seval=False, teval=False,
        pca_eval=False, debug=False, generated_samples_per_class=4, gen_type="advanced",
        simulate_bad_clients=False, use_filter=False, filter_threshold=1.5, run_name=None, replay_ratio=1.0)
    cfg.update(overrides)
    for key in ("g_steps", "gen_steps", "kd_steps", "server_epochs", "syn_steps", "warmup"):
        if isinstance(cfg.get(key), int) and cfg[key] > 2:
            cfg[key] = 2
    servers = []
    orig_init = serverbase.Server.__init__

    def init(self, *a, **k):
        servers.append(self)
        orig_init(self, *a, **k)

    monkeypatch.setattr(serverbase.Server, "__init__", init)
    monkeypatch.chdir(tmp_path)
    try:
        main.run(Namespace(**cfg))
    except Exception as err:  # pinned as behaviour, see module docstring
        return {"error": type(err).__name__}
    finally:
        monkeypatch.undo()
    server = servers[0]
    LAST["server"] = server
    model = getattr(server, "global_model", None)
    return {
        "global_model": digest(model.state_dict()) if model is not None else None,
        "rng": digest([random.getstate(), np.random.get_state(), torch.random.get_rng_state()]),
    }


SLOW = {"MFCL"}  # hard-coded 100 generator epochs: ~20 min on CPU


@pytest.mark.parametrize("name", NAMES)
def test_baseline_pinned(name, world, tmp_path, monkeypatch):
    if name in SLOW and not os.environ.get("FEDDMS_SLOW"):
        pytest.skip("slow pin; set FEDDMS_SLOW=1 (always done around base-class refactors)")
    result = run_baseline(name, world, tmp_path, monkeypatch)
    if os.environ.get("FEDDMS_RECORD_PINS"):
        pins = json.load(open(PINS)) if os.path.exists(PINS) else {}
        pins[name] = result
        with open(PINS, "w") as handle:
            json.dump(pins, handle, indent=1, sort_keys=True)
        return
    with open(PINS) as handle:
        assert result == json.load(handle)[name]
