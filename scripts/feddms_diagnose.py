"""Offline Checkpoint 2 diagnostics on recorded boundary snapshots (evaluation only).

    python -B scripts/feddms_diagnose.py --snapshots ~/data/feddms_snapshots/a01_dir05_diag_s0 \
        --protocol-dir outputs/feddms_v1_protocols/cifar100_T5_K20_shared_dir0.5_n450_seed0 \
        --data-dir ~/data/cifar100-classes --boundaries 1 2 3 4 --out diag.json

For each boundary b it uses b{b}_pre (FedAvg model, final uploads = teachers, generator
version b, which clients replayed during task b) and b{b}_post (consolidated model,
generator version b+1, which built the consolidation set). Snapshots are read only.
"""

import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
import torchvision

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "system"))
from flcore.common import diagnostics as D  # noqa: E402
from flcore.common.generators import build_generator  # noqa: E402
from flcore.common.snapshots import load_snapshot  # noqa: E402
from flcore.trainmodel.models import BaseHeadSplit  # noqa: E402


def resnet18(num_classes, device):
    model = torchvision.models.resnet18(weights=None, num_classes=num_classes)
    head = copy.deepcopy(model.fc)
    model.fc = torch.nn.Identity()
    return BaseHeadSplit(model, head).to(device)


def load_model(state, num_classes, device):
    model = resnet18(num_classes, device)
    model.load_state_dict(state)
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--snapshots", required=True)
    p.add_argument("--protocol-dir", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--boundaries", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--cpt", type=int, default=20)
    p.add_argument("--num-classes", type=int, default=100)
    p.add_argument("--nz", type=int, default=256)
    p.add_argument("--gen-type", default="advanced")
    p.add_argument("--n-syn", type=int, default=50)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    order = np.load(os.path.join(args.protocol_dir, "class_order.npy"), allow_pickle=False)
    order = order[0] if order.ndim == 2 else order  # shared order: identical rows
    results = []
    for b in args.boundaries:
        _, pre = load_snapshot(os.path.join(args.snapshots, f"b{b}_pre"))
        _, post = load_snapshot(os.path.join(args.snapshots, f"b{b}_post"))
        nc = args.num_classes
        teachers = {int(k): (load_model(s, nc, device), pre["clients"][int(k)]["classes_so_far"])
                    for k, s in pre["uploads"].items()}
        gen_new = build_generator(args.gen_type, args.nz, 32, nc, device)
        gen_new.load_state_dict(post["generator"])
        rep = D.boundary_diagnostics(b, load_model(pre["global_model"], nc, device),
                                     load_model(post["global_model"], nc, device), teachers, gen_new, args.nz,
                                     args.data_dir, order, args.cpt, device, n_syn_per_class=args.n_syn)
        if b > 0:  # generator version b: what clients replayed during task b (old classes only)
            gen_old = build_generator(args.gen_type, args.nz, 32, nc, device)
            gen_old.load_state_dict(pre["generator"])
            old = [int(c) for c in order[:args.cpt * b]]
            task_of = {int(c): i // args.cpt for i, c in enumerate(order[:args.cpt * (b + 1)])}
            post_model = load_model(post["global_model"], nc, device)
            xc, yc = D.load_rows(args.data_dir, old, D.CALIB_ROWS)
            x_syn, y_syn = D.sample_generator(gen_old, old, args.n_syn, args.nz, device, seed=1)
            eligible = {k: {int(c) for c in v[1]} for k, v in teachers.items()}
            rep["generator_replayed_during_task"] = D.generator_report(
                x_syn, y_syn, {k: D.forward(m, x_syn, device) for k, (m, _) in teachers.items()}, eligible,
                D.forward(post_model, x_syn, device), D.forward(post_model, x_syn, device, features=True),
                D.forward(post_model, xc, device, features=True), yc, xc, task_of, b)
        results.append(rep)
        print(json.dumps({"boundary": b, "post_test_per_task": rep["post_test"]["per_task"],
                          "teacher_ensemble_calib": rep["teachers_calibration"]["ensemble_per_task"],
                          "probe_post": rep["post_linear_probe"]["per_task"],
                          "gen_teacher_agree": rep["generator"]["teacher_agreement_per_task"],
                          "gen_real_ncm": rep["generator"]["real_ncm_accuracy_per_task"]}), flush=True)
        del teachers
        torch.cuda.empty_cache()
    with open(args.out, "w") as handle:
        json.dump(results, handle, indent=1)


if __name__ == "__main__":
    main()
