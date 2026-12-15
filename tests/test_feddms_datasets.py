"""Protocol datasets beyond CIFAR-100 (CIFAR-10, ImageNet-100 at 64x64): one generic reader.

Class files whose pixels encode their row index show which rows a reader returns: training only
from the trainable pool (rows < required_n_train, as indexed by train_assign), never the
calibration rows, test only from the test block.
"""

import os
import sys

import numpy as np
import pytest
import torch

import feddms_fixtures  # noqa: F401  (puts system/ and scripts/ on the path)
import make_fcl_protocol
from flcore.common import diagnostics
from utils import data_utils

C, T, K, TRAIN_ROWS, N_TRAIN, TEST_ROWS, SIDE = 10, 5, 4, 30, 27, 6, 64


@pytest.fixture
def world(tmp_path):
    data_dir = tmp_path / "classes"
    data_dir.mkdir()
    for c in range(C):
        rows = np.arange(TRAIN_ROWS + TEST_ROWS, dtype=np.float32)
        arr = np.broadcast_to((rows / 255.0)[:, None, None, None], (len(rows), 3, SIDE, SIDE)).copy()
        arr[:, 0] = c / 255.0  # channel 0 carries the class
        np.save(data_dir / f"{c}.npy", arr)
    proto = tmp_path / "proto"
    sys.argv = ["x", "--out-dir", str(proto), "--num-clients", str(K), "--num-classes", str(C), "--num-tasks", str(T),
                "--n-train", str(N_TRAIN), "--allocation", "dirichlet", "--alpha", "0.5", "--order", "shared",
                "--seed", "0"]
    make_fcl_protocol.main()
    yield str(data_dir), str(proto)
    c100 = data_utils.PROTOCOL_DATASETS["CIFAR100"]
    diagnostics.set_dataset(c100["mean"], c100["std"], (450, 500), (500, 600))
    data_utils._PROTOCOL = None
    data_utils.set_cifar_data_mode("legacy_full_raw")


def rows_of(dataset):
    """Recover (class, row) of every raw sample (the transform is bypassed)."""
    x = dataset.X
    return (x[:, 0, 0, 0] * 255).round().long(), (x[:, 1, 0, 0] * 255).round().long()


def test_generic_reader_rows_and_shapes(world):
    data_dir, proto = world
    data_utils.set_cifar_data_mode("partitioned_normalized", K, os.path.join(proto, "train_assign.npy"))
    data_utils.set_protocol_dataset("IMAGENET100", data_dir, os.path.join(proto, "class_order.npy"),
                                    train_rows=TRAIN_ROWS, test_rows=TEST_ROWS)
    assert data_utils.dataset_geometry("IMAGENET100") == (64, 100)
    # evaluation helpers follow the dataset: its normalisation, its calibration and test rows
    assert (diagnostics.CALIB_ROWS, diagnostics.TEST_ROWS) == ((N_TRAIN, TRAIN_ROWS), (TRAIN_ROWS, TRAIN_ROWS + TEST_ROWS))
    assert torch.allclose(diagnostics.MEAN.flatten(), torch.tensor([0.485, 0.456, 0.406]))
    from flcore.common.generators import build_generator
    assert torch.equal(build_generator("advanced", 100, SIDE, C, "cpu").norm.mean, diagnostics.MEAN)
    xc, yc = diagnostics.load_rows(data_dir, [3], diagnostics.CALIB_ROWS)
    assert (yc == 3).all() and len(xc) == TRAIN_ROWS - N_TRAIN
    seen_train, seen_test = set(), set()
    for k in range(K):
        for t in range(T):
            tr = data_utils.read_client_data("IMAGENET100", k, task=t, classes_per_task=C // T, train=True)
            te = data_utils.read_client_data("IMAGENET100", k, task=t, classes_per_task=C // T, train=False)
            for d, seen in ((tr, seen_train), (te, seen_test)):
                if len(d):
                    assert tuple(d.X.shape[1:]) == (3, SIDE, SIDE)
                    cls, row = rows_of(d)
                    assert torch.equal(cls, d.Y.long())
                    seen.update(zip(cls.tolist(), row.tolist()))
            x, _ = tr[0] if len(tr) else te[0]
            assert tuple(x.shape) == (3, SIDE, SIDE)  # through the 64x64 transform
    assert {r for _, r in seen_train} <= set(range(N_TRAIN))  # calibration rows N_TRAIN..TRAIN_ROWS never loaded
    assert len(seen_train) == C * N_TRAIN  # every trainable image owned by exactly one client
    assert {r for _, r in seen_test} == set(range(TRAIN_ROWS, TRAIN_ROWS + TEST_ROWS))
    assert len(seen_test) == C * TEST_ROWS


def test_protocol_dataset_must_match(world):
    data_dir, proto = world
    data_utils.set_cifar_data_mode("partitioned_normalized", K, os.path.join(proto, "train_assign.npy"))
    data_utils.set_protocol_dataset("CIFAR10", data_dir, os.path.join(proto, "class_order.npy"), train_rows=TRAIN_ROWS,
                                    test_rows=TEST_ROWS)
    with pytest.raises(ValueError, match="protocol dataset is CIFAR10"):
        data_utils.read_client_data("IMAGENET100", 0, task=0, classes_per_task=2)
    with pytest.raises(ValueError, match="train_rows_per_class"):
        data_utils.set_protocol_dataset("IMAGENET100", data_dir, os.path.join(proto, "class_order.npy"))


def test_cifar100_geometry_unchanged():
    assert (diagnostics.CALIB_ROWS, diagnostics.TEST_ROWS) == ((450, 500), (500, 600))
    assert torch.equal(diagnostics.MEAN.flatten(), torch.tensor([0.5071, 0.4867, 0.4408]))
    assert data_utils.dataset_geometry("CIFAR100") == (32, 256)
    assert data_utils.dataset_geometry("CIFAR10") == (32, 100)
    spec = data_utils.PROTOCOL_DATASETS["CIFAR100"]
    assert spec["transforms"] == (data_utils.cifar100_train_transform, data_utils.cifar100_test_transform)
    assert (spec["train_rows"], spec["test_rows"]) == (500, 100)


def test_real_protocols_only_address_trainable_rows():
    """Every configured protocol (3 datasets x 3 distributions x seeds 0-2): train_assign[c, r] is the owner of
    row r < n_train of class c, so calibration rows [n_train, train_rows) and test rows can never be assigned."""
    import glob
    import json

    import yaml
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    n = 0
    for dpath in glob.glob(os.path.join(repo, "configs", "datasets", "*.yaml")):
        ds = yaml.safe_load(open(dpath))
        for ppath in glob.glob(os.path.join(repo, "configs", "protocols", "*.yaml")):
            ps = yaml.safe_load(open(ppath))
            for s in ps["seeds"]:
                from types import SimpleNamespace
                from flcore.common import protocol
                cfg = yaml.safe_load(open(os.path.join(repo, "configs", "experiments", ds["id"], ps["id"],
                                                       f"A01__s{s}.yaml")))
                _, a, meta = protocol.arrays(SimpleNamespace(**cfg))  # what main.py builds at startup
                assert [protocol.array_sha256(x) for x in protocol.arrays(SimpleNamespace(**cfg))[:2]] == \
                    [cfg["protocol_sha256_class_order"], cfg["protocol_sha256_train_assign"]]
                assert a.shape == (ds["record"]["num_classes"], ds["n_train"])
                assert a.min() >= 0 and a.max() < ps["num_clients"] == meta["num_clients"]
                assert meta["allocation"] == ps["allocation"] and meta["alpha"] == ps["alpha"]
                n += 1
    assert n == 27
