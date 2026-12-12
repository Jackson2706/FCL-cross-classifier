"""CPU checks for the versioned CIFAR sampling and preprocessing contract."""

import os
import sys
import tempfile

import numpy as np


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "system"))

from utils.data_utils import _load_disjoint_class_shards


def test_disjoint_class_shards_do_not_duplicate_examples():
    with tempfile.TemporaryDirectory() as root:
        values = np.arange(24, dtype=np.float32).reshape(8, 3, 1, 1)
        np.save(os.path.join(root, "7.npy"), values)
        shard0, labels0 = _load_disjoint_class_shards(
            root, [7], 0, 2, train_images_per_class=6,
            test_images_per_class=2, train=True,
        )
        shard1, labels1 = _load_disjoint_class_shards(
            root, [7], 1, 2, train_images_per_class=6,
            test_images_per_class=2, train=True,
        )
        encoded0 = set(shard0[:, 0, 0, 0].tolist())
        encoded1 = set(shard1[:, 0, 0, 0].tolist())
        assert encoded0.isdisjoint(encoded1)
        assert encoded0 | encoded1 == set(values[:6, 0, 0, 0].tolist())
        assert set(labels0.tolist()) == {7}
        assert set(labels1.tolist()) == {7}


if __name__ == "__main__":
    test_disjoint_class_shards_do_not_duplicate_examples()
    print("CIFAR data contract tests passed")
