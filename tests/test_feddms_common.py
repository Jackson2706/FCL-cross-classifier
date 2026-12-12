"""Unit tests for flcore/common: replay budgets, protocol checks, calibration holdout,
snapshots, RNG isolation."""

import os
import random

import numpy as np
import pytest
import torch
from feddms_fixtures import CPT, K, N_TRAIN, NUM_CLASSES, ROWS, T, decode, make_world
from flcore.common import protocol
from flcore.common.replay import largest_remainder, replay_plan
from flcore.common.rng import isolated_rng, preserved_module_mode
from flcore.common.snapshots import SnapshotDumper, load_snapshot
from utils import data_utils


# ---------------------------------------------------------------- replay budgets
def test_largest_remainder_sums_and_ties():
    assert largest_remainder(10, [1, 1, 1]).tolist() == [4, 3, 3]
    assert largest_remainder(7, [3, 1]).tolist() == [5, 2]
    assert largest_remainder(0, [1, 2]).tolist() == [0, 0]
    with pytest.raises(ValueError):
        largest_remainder(3, [0, 0])


def test_matched_plan_uses_whole_budget_in_sorted_order():
    plan = replay_plan("matched", 100, "1:1", [7, 3, 9, 1, 2], [1, 2])
    assert [c for c, _ in plan] == [3, 7, 9]
    assert sum(n for _, n in plan) == 100
    assert [n for _, n in plan] == [34, 33, 33]


def test_matched_plan_weights_and_compat_floor():
    plan = replay_plan("matched", 10, "1:2", [0, 1, 2, 3], [0], weights={1: 1.0, 2: 3.0, 3: 0.0})
    assert plan == [(1, 5), (2, 15)]
    compat = replay_plan("oursv2_compat", 100, "1:1", [5, 6, 7, 0], [0])
    assert sorted(compat) == [(5, 33), (6, 33), (7, 33)]  # historical floor drops 1 image
    assert replay_plan("matched", 10, "1:1", [1, 2], [1, 2]) == []


# ------------------------------------------------------------------ the world
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(str(tmp_path_factory.mktemp("world")))


@pytest.fixture(scope="module")
def dir_world(tmp_path_factory):
    return make_world(str(tmp_path_factory.mktemp("dirworld")), allocation="dirichlet")


def _configure(world):
    data_dir, proto_dir, _ = world
    data_utils.set_cifar100_data_dir(data_dir)
    data_utils.set_cifar100_class_order_path(os.path.join(proto_dir, "class_order.npy"))
    data_utils.set_cifar_data_mode("partitioned_normalized", K, os.path.join(proto_dir, "train_assign.npy"))


@pytest.mark.parametrize("which", ["world", "dir_world"])
def test_calibration_rows_never_loaded_for_training(which, request):
    world = request.getfixturevalue(which)
    _configure(world)
    seen_train, seen_test = set(), set()
    for k in range(K):
        for t in range(T):
            for train, seen in ((True, seen_train), (False, seen_test)):
                data = data_utils.read_client_data_FCL_cifar100(k, task=t, classes_per_task=CPT, train=train)
                for x, y in zip(data.X, data.Y):
                    c, row = decode(x)
                    assert c == int(y)
                    seen.add((c, row))
    assert all(row < N_TRAIN for _, row in seen_train)
    assert seen_train == {(c, r) for c in range(NUM_CLASSES) for r in range(N_TRAIN)}  # every train row once
    assert seen_test == {(c, r) for c in range(NUM_CLASSES) for r in range(500, ROWS)}


# ------------------------------------------------------------- protocol checks
def _good_args(world, **kw):
    from types import SimpleNamespace
    _, proto_dir, meta = world
    cfg = dict(cifar_data_mode="partitioned_normalized", bn_buffer_policy="fedavg_buffers", join_ratio=1.0,
               random_join_ratio=False, client_drop_rate=0.0, protocol_dir=proto_dir, num_clients=K, num_tasks=T,
               num_classes=NUM_CLASSES, cpt=CPT, required_n_train=N_TRAIN, dataset="CIFAR100",
               protocol_sha256_class_order=meta["sha256_class_order"],
               protocol_sha256_train_assign=meta["sha256_train_assign"])
    cfg.update(kw)
    return SimpleNamespace(**cfg)


def test_protocol_accepts_good_config(world):
    protocol.validate(_good_args(world), protocol.COMMON_SWITCHES)


@pytest.mark.parametrize("change, match", [
    (dict(num_clients=3), "num_clients"),
    (dict(num_tasks=2, cpt=4), "num_tasks"),
    (dict(required_n_train=450), "required_n_train"),
    (dict(protocol_sha256_train_assign="0" * 64), "pinned"),
    (dict(protocol_sha256_class_order=None), "pinned"),
    (dict(cifar_data_mode="legacy_full_raw"), "partitioned_normalized"),
    (dict(bn_buffer_policy="params_only"), "fedavg_buffers"),
    (dict(join_ratio=0.5), "participation"),
    (dict(nz=100), "nz"),
])
def test_protocol_rejects_bad_config(world, change, match):
    with pytest.raises(protocol.ProtocolError, match=match):
        protocol.validate(_good_args(world, **change), protocol.COMMON_SWITCHES)


def test_protocol_rejects_missing_switch_and_client_specific_order(world, tmp_path):
    with pytest.raises(protocol.ProtocolError, match="explicit"):
        protocol.validate(_good_args(world), protocol.COMMON_SWITCHES[1:])
    cs = make_world(str(tmp_path), seed=0)
    # Rebuild the protocol with client-specific order in place.
    import json
    import make_fcl_protocol
    order, assign, meta = make_fcl_protocol.build(K, NUM_CLASSES, T, N_TRAIN, "iid", None, 0, "client_specific")
    np.save(os.path.join(cs[1], "class_order.npy"), order)
    with open(os.path.join(cs[1], "protocol.json"), "w") as handle:
        json.dump(meta, handle)
    args = _good_args(cs, protocol_sha256_class_order=meta["sha256_class_order"],
                      protocol_sha256_train_assign=meta["sha256_train_assign"])
    with pytest.raises(protocol.ProtocolError, match="shared"):
        protocol.validate(args, protocol.COMMON_SWITCHES)


# ------------------------------------------------------------ rng / snapshots
def test_isolated_rng_restores_all_generators():
    torch.manual_seed(1); np.random.seed(1); random.seed(1)
    expected = (torch.rand(1), np.random.rand(), random.random())
    torch.manual_seed(1); np.random.seed(1); random.seed(1)
    with isolated_rng():
        torch.rand(5); np.random.rand(5); random.random()
    assert (torch.rand(1), np.random.rand(), random.random()) == expected


def test_preserved_module_mode():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    model.train(); model[1].eval()
    with preserved_module_mode(model):
        model.train()
    assert model.training and model[0].training and not model[1].training


def test_snapshot_round_trip(tmp_path):
    dumper = SnapshotDumper(str(tmp_path), boundaries=[0], rounds=[(1, 0)], base_meta={"config_sha256": "abc"})
    items = {"global_model": {"w": torch.randn(3, 3)}, "uploads": {0: {"b": torch.arange(4)}}}
    torch.manual_seed(0)
    before = torch.random.get_rng_state()
    path = dumper.dump("b0_pre", items, {"task": 0, "global_round": 1})
    assert torch.equal(before, torch.random.get_rng_state())
    meta, loaded = load_snapshot(path)
    assert meta["config_sha256"] == "abc" and set(meta["files"]) == {"global_model.pt", "uploads.pt", "rng.pt"}
    assert torch.equal(loaded["global_model"]["w"], items["global_model"]["w"])
    assert torch.equal(loaded["uploads"][0]["b"], items["uploads"][0]["b"])
    with open(os.path.join(path, "uploads.pt"), "ab") as handle:
        handle.write(b"x")
    with pytest.raises(ValueError, match="sha256"):
        load_snapshot(path)
    with pytest.raises(FileExistsError):
        dumper.dump("b0_pre", items, {})
