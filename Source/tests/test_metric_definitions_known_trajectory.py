"""Known-trajectory check of the executed accuracy/forgetting definitions (fractions)."""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "system"))

from flcore.servers.serverbase import Server  # noqa: E402


def test_known_trajectory():
    # Row t = evaluation after stage t; column i = client-local task index i.
    # Task 2 is "unacquired" before stage 2 but already nonzero (other clients train its classes).
    matrix = [
        [0.50, 0.00, 0.10],
        [0.40, 0.60, 0.20],
        [0.30, 0.50, 0.70],
    ]
    out = Server._summarize_accuracy_matrix(matrix)
    assert abs(out["average_accuracy"] - (0.30 + 0.50 + 0.70) / 3) < 1e-12
    # forgetting = mean_{i<2} (max_{t<2} a[t][i] - a[2][i]) = ((0.5-0.3) + (0.6-0.5)) / 2
    assert abs(out["forgetting"] - 0.15) < 1e-12
