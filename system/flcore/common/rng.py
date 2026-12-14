"""RNG isolation for side computations (evaluation, snapshots, logging).

Anything run inside ``isolated_rng()`` leaves the Python, NumPy, Torch CPU and
CUDA generators exactly as it found them, so it cannot change training.
"""

import contextlib
import random

import numpy as np
import torch


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.random.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


@contextlib.contextmanager
def isolated_rng():
    state = rng_state()
    try:
        yield
    finally:
        set_rng_state(state)


@contextlib.contextmanager
def preserved_module_mode(*modules):
    """Restore every submodule's train/eval flag on exit."""
    flags = [[(m, m.training) for m in module.modules()] for module in modules]
    try:
        yield
    finally:
        for group in flags:
            for module, training in group:
                module.training = training
