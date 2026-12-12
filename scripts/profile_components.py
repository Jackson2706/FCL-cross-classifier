#!/usr/bin/env python3
"""Time the real OursV2 components on one config (profiling only; writes no run records).

Usage: python -B scripts/profile_components.py --cfp <resolved yaml> [--seed 0]
Reports CUDA-synchronized seconds for: one client's local train() call, one
server.eval() (per-round evaluation), one eval_task() (boundary evaluation),
and peak VRAM.
"""

import argparse
import os
import sys
import time
from argparse import Namespace

import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "system"))


def timed(label, fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    print(f"PROFILE {label}: {time.perf_counter() - start:.2f}s", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfp", required=True)
    parser.add_argument("--seed", type=int, default=0)
    cli = parser.parse_args()
    cfg = yaml.safe_load(open(cli.cfp))
    cfg = {k: v.format(seed=cli.seed) if isinstance(v, str) and "{seed}" in v else v for k, v in cfg.items()}
    cfg.update(offlog=False, seed=cli.seed, tgm=True, coreset=False, nt=None, note="profile",
               model_str=cfg["model"], seval=False, teval=False, pca_eval=False, debug=False)
    args = Namespace(**cfg)
    import main as entry  # noqa: F401  (imports model classes)
    from utils import data_utils
    from utils.seeding import seed_everything
    from flcore.servers.server_ourv2 import OursV2
    from flcore.trainmodel.models import BaseHeadSplit
    import copy, torchvision
    from torch import nn
    seed_everything(cli.seed)
    data_utils.set_cifar100_class_order_path(args.class_order_path)
    data_utils.set_cifar_data_mode(args.cifar_data_mode, args.num_clients, getattr(args, "partition_path", None))
    model = torchvision.models.resnet18(weights=None, num_classes=args.num_classes).to("cuda")
    head = copy.deepcopy(model.fc)
    model.fc = nn.Identity()
    args.model = BaseHeadSplit(model, head)
    server = timed("server_init(set_clients)", lambda: OursV2(args, 0))
    server.selected_clients = server.select_clients()
    client = server.clients[0]
    timed("client_train_task0(local_epochs)", lambda: client.train(task=0))
    timed("client_train_task0(second call)", lambda: client.train(task=0))
    timed("client1_train_task0", lambda: server.clients[1].train(task=0))
    timed("server_eval(per_round)", lambda: server.eval(task=0, glob_iter=0, flag="global"))
    timed("server_eval_task(boundary, all tasks)", lambda: server.eval_task(task=0, glob_iter=0, flag="global"))
    timed("client.test_metrics(task0)", lambda: client.test_metrics(task=0))
    timed("client.train_metrics(task0)", lambda: client.train_metrics(task=0))
    from flcore.servers import fedrua_paper_v1 as pv1
    server.receive_models()
    seen = server.get_seen_classes()
    cfg = dict(server.paper_cfg)
    for label, full in (("boundary0_eligibility", False), ("final_boundary_eligibility", True)):
        if full:
            for info in server.client_info_dict.values():
                info["label"] = list(range(args.num_classes))
        rec, boundary = timed(f"generator_20_steps[{label}]", lambda: pv1.train_generator(server, cfg, seen, 0, 20))
        print("PROFILE eligibility", rec["eligibility"])
        cfg1 = dict(cfg, paper_classifier_epochs=1)
        mean, std = server._norm_stats(next(server.global_model.parameters()))
        timed(f"classifier_prepass_plus_1_epoch[{label}]", lambda: pv1.train_classifier(
            server, cfg1, boundary, 0, int(args.generated_samples_per_class), mean, std))
        cfg2 = dict(cfg, paper_classifier_epochs=3)
        timed(f"classifier_prepass_plus_3_epochs[{label}]", lambda: pv1.train_classifier(
            server, cfg2, boundary, 0, int(args.generated_samples_per_class), mean, std))
    print(f"PROFILE peak_allocated_mib: {torch.cuda.max_memory_allocated() / 2**20:.0f}")


if __name__ == "__main__":
    main()
