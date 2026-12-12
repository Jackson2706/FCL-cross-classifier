"""The online FedDMS path must never import the offline diagnostic solvers."""

import subprocess
import sys

from feddms_fixtures import REPO

ONLINE = ["flcore.servers.server_genreplay", "flcore.servers.server_feddms", "flcore.clients.client_genreplay",
          "flcore.common.consolidation", "flcore.common.generator_training", "flcore.common.replay",
          "flcore.common.global_eval", "flcore.common.snapshots", "flcore.common.protocol", "main"]


def test_online_modules_do_not_import_solvers():
    code = ("import sys; sys.path.insert(0, 'system'); import importlib\n"
            f"for m in {ONLINE!r}: importlib.import_module(m)\n"
            "bad = sorted(m for m in sys.modules if m.split('.')[0] in {'cvxpy', 'clarabel', 'osqp'})\n"
            "assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], cwd=REPO, check=True)
