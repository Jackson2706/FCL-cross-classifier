"""Tiny synthetic CIFAR-100-shaped world for CPU tests of the FedDMS framework.

8 classes, K = 2 clients, T = 4 tasks (cpt 2), shared order. Class files have 510
rows: rows [0, N_TRAIN) are allocatable training images, [N_TRAIN, 500) play the
calibration pool and [500, 510) the test pool. Every image carries its class and
row in pixel (0, 0) of channels 0-2, so a test can tell which rows were loaded.
"""

import copy
import hashlib
import json
import os
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "system"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import make_fcl_protocol  # noqa: E402
from flcore.trainmodel.models import BaseHeadSplit  # noqa: E402
from utils import data_utils  # noqa: E402
from utils.seeding import seed_everything  # noqa: E402

NUM_CLASSES, K, T, N_TRAIN, ROWS = 8, 2, 4, 9, 510
CPT = NUM_CLASSES // T


def encode(class_id, row):
    return (class_id + 1) / 255.0, (row % 256) / 255.0, (row // 256) / 255.0


def decode(x):
    """x: raw (3, 32, 32) tensor in [0, 1] -> (class_id, row)."""
    c0, c1, c2 = (int(round(float(v) * 255)) for v in x[:, 0, 0])
    return c0 - 1, c1 + 256 * c2


def make_world(root, allocation="iid", seed=0, n_train=N_TRAIN):
    data_dir = os.path.join(root, "classes")
    os.makedirs(data_dir, exist_ok=True)
    rng = np.random.default_rng(1234)
    for c in range(NUM_CLASSES):
        base = rng.uniform(0.2, 0.8, size=(1, 3, 32, 32)).astype(np.float32)
        arr = np.clip(base + rng.normal(0, 0.15, size=(ROWS, 3, 32, 32)), 0, 1).astype(np.float32)
        for row in range(ROWS):
            arr[row, :, 0, 0] = encode(c, row)
        np.save(os.path.join(data_dir, f"{c}.npy"), arr)
    proto_dir = os.path.join(root, "protocol")
    os.makedirs(proto_dir, exist_ok=True)
    order, assign, meta = make_fcl_protocol.build(K, NUM_CLASSES, T, n_train, allocation,
                                                  0.5 if allocation == "dirichlet" else None, seed, "shared")
    np.save(os.path.join(proto_dir, "class_order.npy"), order)
    np.save(os.path.join(proto_dir, "train_assign.npy"), assign)
    with open(os.path.join(proto_dir, "protocol.json"), "w") as handle:
        json.dump(meta, handle)
    return data_dir, proto_dir, meta


class TinyBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(3, 6, 3, padding=1), nn.BatchNorm2d(6)
        self.conv2, self.bn2 = nn.Conv2d(6, 8, 3, stride=2, padding=1), nn.BatchNorm2d(8)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        return torch.relu(self.bn2(self.conv2(x))).mean(dim=(2, 3))


def c0_args(data_dir, proto_dir, out_dir, **overrides):
    """The historical C0 control (fedrua_corrected_v1 + uniform_all / always_closed) at tiny budgets."""
    cfg = dict(
        algorithm="Ours_v2", dataset="CIFAR100", num_classes=NUM_CLASSES, model_str="Tiny", device="cpu",
        seed=0, log=False, offlog=False, wandb={"enabled": False}, out_folder=out_dir, note=None, times=1, prev=0,
        cifar_data_mode="partitioned_normalized", partition_path=os.path.join(proto_dir, "train_assign.npy"),
        class_order_path=os.path.join(proto_dir, "class_order.npy"), num_tasks=T, cpt=CPT, num_clients=K,
        join_ratio=1.0, random_join_ratio=False, client_drop_rate=0.0, time_threthold=10000, eval_gap=1,
        optimizer="adam", local_learning_rate=1e-3, batch_size=8, learning_rate_decay=False,
        learning_rate_decay_gamma=1.0, global_rounds=2, local_epochs=1, replay_real_synth_ratio="1:1",
        local_loss_reduction="separate", local_replay_weight=1.0, local_replay=True, local_num_workers=0,
        bn_buffer_policy="fedavg_buffers", server_objective="paper_v1", server_classifier_replay=True,
        gen_type="advanced", generator_optimizer_lr=2e-4, generator_grad_clip=10.0, g_steps=2,
        generated_samples_per_class=20, classifier_optimizer_policy="rebuild_per_consolidation",
        classifier_optimizer="sgd", classifier_optimizer_lr=1e-3, classifier_optimizer_momentum=0.9,
        paper_lambda_cls=1.0, paper_lambda_kd=1.0, paper_lambda_stat=0.1, paper_generator_batch_size=128,
        paper_subbatch_size=16, paper_classes_per_batch=8, paper_classifier_epochs=2,
        paper_reliability_control="uniform_all", paper_gate_control="always_closed", paper_adv_branch="fgsm",
        paper_control_seed=0, eval_checkpoint="post_consolidation", generator_broadcast_policy="boundary_versioned",
        expert_cache_mode="current_only", expert_cache_staleness_gamma=0.0, use_filter=False,
        reliability_mode="none", singleton_reliability={"mode": "disabled"}, boundary_mode="none",
        boundary_diagnostics=False, boundary_robust_eval=False, generator_diagnostics=False, privacy_proxies=False,
        record_singleton_accuracy_split=False, robustness_mode="none", model_heterogeneity=False, async_mode=False,
        tgm=True, coreset=False, simulate_bad_clients=False, data_dir=data_dir,
    )
    cfg.update(overrides)
    return SimpleNamespace(**cfg)


def genreplay_args(data_dir, proto_dir, out_dir, **overrides):
    """A01 with the compat switches that should reproduce C0 exactly."""
    base = dict(algorithm="GenReplay", method_id="A01", generator_replay=True, replay_mode="oursv2_compat",
                consolidation_kd_weight=0.0, compat_visualization_draw=True, classifier_epochs=2,
                generator_batch_size=128, generator_lambda_cls=1.0, generator_lambda_kd=1.0,
                generator_lambda_bn=0.1, test_images_per_class=ROWS - 500, global_eval=True)
    base.update(overrides)
    return c0_args(data_dir, proto_dir, out_dir, **base)


def build_server(server_cls, args):
    """What main.run does: seed, configure the loader, build the model, then the server."""
    args = copy.copy(args)
    args.seed = seed_everything(args.seed)
    data_utils.set_cifar100_data_dir(args.data_dir)
    data_utils.set_cifar100_class_order_path(args.class_order_path)
    data_utils.set_cifar_data_mode(args.cifar_data_mode, args.num_clients, args.partition_path)
    base = TinyBase()
    args.head = nn.Linear(8, NUM_CLASSES)
    args.model = BaseHeadSplit(base, copy.deepcopy(args.head))
    return server_cls(args, 0)


def _tensor_bytes(obj, out):
    if torch.is_tensor(obj):
        out.update(obj.detach().cpu().contiguous().numpy().tobytes())
    elif isinstance(obj, dict):
        for key in sorted(obj, key=str):
            out.update(str(key).encode())
            _tensor_bytes(obj[key], out)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _tensor_bytes(item, out)
    else:
        out.update(repr(obj).encode())


def digest(obj):
    h = hashlib.sha256()
    _tensor_bytes(obj, h)
    return h.hexdigest()


def state_digest(server):
    """Per-component digests of everything the parity contract covers."""
    out = {"global": digest(server.global_model.state_dict())}
    for c in server.clients:
        out[f"client{c.id}.model"] = digest(c.model.state_dict())
        out[f"client{c.id}.adam"] = digest(c.optimizer.state_dict()["state"])
    gen = getattr(server, "global_generator", None)
    if gen is not None:
        out["generator"] = digest(gen.state_dict())
        out["generator_adam"] = digest(server.optimizer_g.state_dict()["state"])
    out["rng.python"] = digest(random.getstate())
    out["rng.numpy"] = digest(np.random.get_state())
    out["rng.torch"] = digest(torch.random.get_rng_state())
    out["acc_matrix"] = digest(server.global_accuracy_matrix)
    return out
