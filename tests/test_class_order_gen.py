import os
import sys
import tempfile

import numpy as np


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
SYSTEM_ROOT = os.path.join(REPO_ROOT, "system")
if SYSTEM_ROOT not in sys.path:
    sys.path.insert(0, SYSTEM_ROOT)

from dataset.class_order_gen import generate_class_orders
from utils import data_utils


def _assert_valid_class_orders(array, client_num, classes, duplicate):
    assert array.shape == (client_num, classes * duplicate)
    expected_classes = list(range(classes))
    for row in array:
        permutation = row[:classes]
        assert sorted(permutation.tolist()) == expected_classes
        assert np.array_equal(row, np.tile(permutation, duplicate))


def test_different_seeds_produce_valid_different_orders():
    with tempfile.TemporaryDirectory() as temp_dir:
        first = generate_class_orders(
            12, 6, 4, 11, os.path.join(temp_dir, "first.npy")
        )
        second = generate_class_orders(
            12, 6, 4, 29, os.path.join(temp_dir, "nested", "second.npy")
        )

        _assert_valid_class_orders(first, 12, 6, 4)
        _assert_valid_class_orders(second, 12, 6, 4)
        assert not np.array_equal(first, second)
        assert np.array_equal(np.load(os.path.join(temp_dir, "first.npy")), first)
        assert np.array_equal(
            np.load(os.path.join(temp_dir, "nested", "second.npy")), second
        )


def test_same_seed_is_deterministic():
    with tempfile.TemporaryDirectory() as temp_dir:
        first = generate_class_orders(
            10, 5, 3, 123, os.path.join(temp_dir, "first.npy")
        )
        second = generate_class_orders(
            10, 5, 3, 123, os.path.join(temp_dir, "second.npy")
        )
        assert np.array_equal(first, second)


def _capture_class_order_load_path(class_order_path=None):
    attempted_paths = []
    original_load = data_utils.np.load

    def capture_load(path, *args, **kwargs):
        attempted_paths.append(path)
        raise RuntimeError("class-order path captured")

    data_utils.np.load = capture_load
    try:
        try:
            data_utils.read_client_data_FCL_cifar100(
                0, class_order_path=class_order_path
            )
        except RuntimeError as error:
            assert str(error) == "class-order path captured"
        else:
            raise AssertionError("Expected the class-order load capture to stop loading")
    finally:
        data_utils.np.load = original_load

    assert len(attempted_paths) == 1
    return attempted_paths[0]


def test_cifar100_class_order_path_override_and_precedence():
    try:
        data_utils.set_cifar100_class_order_path(None)
        assert (
            _capture_class_order_load_path()
            == data_utils.DEFAULT_CIFAR100_CLASS_ORDER_PATH
        )

        data_utils.set_cifar100_class_order_path("/tmp/custom-class-order.npy")
        assert (
            _capture_class_order_load_path()
            == "/tmp/custom-class-order.npy"
        )
        assert (
            _capture_class_order_load_path("/tmp/explicit-class-order.npy")
            == "/tmp/explicit-class-order.npy"
        )
    finally:
        data_utils.set_cifar100_class_order_path(None)


if __name__ == "__main__":
    test_different_seeds_produce_valid_different_orders()
    test_same_seed_is_deterministic()
    test_cifar100_class_order_path_override_and_precedence()
    print("All class-order generation tests passed.")
