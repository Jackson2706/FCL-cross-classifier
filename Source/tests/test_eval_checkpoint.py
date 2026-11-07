"""Fast CPU-only checks for boundary evaluation checkpoint timing."""

import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "system"))

from flcore.servers.server_ourv2 import OursV2
from flcore.experts.cache import ExpertCache, EXPERT_CACHE_CONFIG_DEFAULTS


class BoundaryFake:
    def __init__(self, checkpoint):
        self.eval_checkpoint = checkpoint
        self.model_state = "consolidated"
        self.trace = []
        self.eval_states = []
        self.distillation_enabled = False

    def eval_task(self, task, glob_iter, flag):
        self.trace.append(("eval", task, glob_iter, flag))
        self.eval_states.append(self.model_state)

    def send_models(self):
        self.trace.append(("send",))
        self.model_state = "broadcast"


def test_default_resolution_and_validation():
    server = OursV2.__new__(OursV2)
    with patch(
        "flcore.servers.server_ourv2.Server.__init__", return_value=None
    ):
        try:
            OursV2.__init__(server, SimpleNamespace(), 0)
        except AttributeError:
            pass
    assert server.eval_checkpoint == "pre_consolidation"

    invalid = OursV2.__new__(OursV2)
    with patch(
        "flcore.servers.server_ourv2.Server.__init__", return_value=None
    ):
        try:
            OursV2.__init__(
                invalid, SimpleNamespace(eval_checkpoint="during_consolidation"), 0
            )
        except ValueError as exc:
            assert "eval_checkpoint" in str(exc)
        else:
            raise AssertionError("invalid eval_checkpoint should be rejected")


def test_boundary_helper_observes_configured_model_state():
    pre = BoundaryFake("pre_consolidation")
    OursV2._evaluate_and_broadcast_boundary(pre, task=2, glob_iter=7)
    assert pre.trace == [("eval", 2, 7, "global"), ("send",)]
    assert pre.eval_states == ["consolidated"]

    post = BoundaryFake("post_consolidation")
    OursV2._evaluate_and_broadcast_boundary(post, task=2, glob_iter=7)
    assert post.trace == [("send",), ("eval", 2, 7, "global")]
    assert post.eval_states == ["broadcast"]


def test_omitted_default_preserves_legacy_trace():
    server = BoundaryFake(getattr(SimpleNamespace(), "eval_checkpoint", "pre_consolidation"))
    OursV2._evaluate_and_broadcast_boundary(server, task=1, glob_iter=1)
    assert server.trace == [("eval", 1, 1, "global"), ("send",)]


class AsyncFake(BoundaryFake):
    def __init__(self, event):
        super().__init__("post_consolidation")
        self.event = event
        self.client_info_dict = {"live": "state"}
        self.restored_before_helper = False
        self.args = SimpleNamespace(use_filter=False)
        # Consolidation now populates the (write-only here) expert cache; a
        # real OursV2 always sets these in __init__, so the fake mirrors them.
        self.expert_cache = ExpertCache()
        self.expert_cache_config = dict(EXPERT_CACHE_CONFIG_DEFAULTS)
        self._expert_cache_update_counter = 0
        self.server_compute_timer = SimpleNamespace(
            measure=lambda task: nullcontext()
        )
        self.distillation_enabled = False

    @property
    def consolidation_manager(self):
        return SimpleNamespace(pop_ready=lambda global_round: [self.event])

    def train_global_generator(self, seen_classes, global_round=None):
        pass

    def train_global_classifier(self, seen_classes, global_round=None):
        pass

    def _write_expert_cache_log(self, *args, **kwargs):
        pass

    def _record_privacy_proxies(self, *args, **kwargs):
        pass

    def _record_boundary_diagnostics(self, *args, **kwargs):
        pass

    def _record_calibration(self, *args, **kwargs):
        pass

    def _record_boundary_robustness(self, *args, **kwargs):
        pass

    def _evaluate_and_broadcast_boundary(self, task, glob_iter):
        self.restored_before_helper = self.client_info_dict == {"live": "state"}
        OursV2._evaluate_and_broadcast_boundary(self, task, glob_iter)

    def _write_metrics_summary(self):
        self.trace.append(("summary",))


def test_async_path_uses_helper_after_client_info_restoration():
    import torch.nn as nn
    snapshot = SimpleNamespace(
        client_id=3,
        # A real nn.Module so the expert cache's freeze/BN-capture works; the
        # real async path always supplies frozen client modules here.
        model=nn.Linear(2, 2),
        class_labels=(1, 2),
        sample_count=4,
        bn_statistics={},
    )
    event = SimpleNamespace(
        boundary_k=1,
        trigger="watermark",
        participating_client_ids=(3,),
        missing_client_ids=(),
        teacher_snapshots=(snapshot,),
        globally_consolidated_classes=(1, 2),
    )
    server = AsyncFake(event)
    OursV2._consolidate_ready_boundaries(server, global_round=8)
    assert server.restored_before_helper
    assert server.trace == [
        ("send",),
        ("eval", 1, 8, "global"),
        ("summary",),
    ]


def test_distillation_boundary_broadcasts_once():
    server = BoundaryFake("post_consolidation")
    server.distillation_enabled = True
    OursV2._evaluate_and_broadcast_boundary(server, task=0, glob_iter=0)
    assert sum(item[0] == "send" for item in server.trace) == 1
    assert sum(item[0] == "eval" for item in server.trace) == 1


if __name__ == "__main__":
    test_default_resolution_and_validation()
    test_boundary_helper_observes_configured_model_state()
    test_omitted_default_preserves_legacy_trace()
    test_async_path_uses_helper_after_client_info_restoration()
    test_distillation_boundary_broadcasts_once()
    print("eval checkpoint tests passed")
