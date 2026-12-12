"""Common-protocol hookup for the repo's existing baselines (B02, B04-B08), without
touching their algorithms.

``attach(server)`` adds the same explicit global evaluation the clean methods use
(GlobalEvaluator: every task slot, isolated RNG, BN buffers asserted unchanged). Every
legacy server calls ``client.train(task, ...)`` each round (some never call
``next_task``, e.g. MFCL). The first local training of task t therefore evaluates the
global model as it stands at the end of task t - 1 ("post" row), and the end of
``train()`` evaluates the last task. Evaluation does not consume training RNG, so training
is unchanged (checked in tests/test_legacy_protocol.py).
"""

import json
import os
import time

import torch
from flcore.common.global_eval import GlobalEvaluator
from utils.data_utils import read_client_data_FCL_cifar10, read_client_data_FCL_cifar100


class LogitsOnly(torch.nn.Module):
    """Some legacy models return (logits, ...) tuples or dicts; the evaluator needs logits."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        m = self.model
        if type(m).forward is torch.nn.Module.forward:  # AFFCLModel: predicts via .classifier (its test_metrics)
            m = m.classifier
        out = m(x)  # AF-FCL: (softmax, features, logits); argmax of element 0 = argmax of the logits
        if isinstance(out, dict):
            out = out["logits"]
        elif isinstance(out, (tuple, list)):
            out = out[0]
        return out


def _read_fn(args):
    read = read_client_data_FCL_cifar100 if "cifar100" in args.dataset.lower() else read_client_data_FCL_cifar10
    return lambda k, task, train=True, count_labels=False: read(
        k, task=task, classes_per_task=args.cpt, count_labels=count_labels, train=train)


def attach(server):
    args = server.args
    out_dir = server.save_folder if getattr(server, "offlog", False) else None
    ev = GlobalEvaluator(_read_fn(args), server.num_clients, args.num_tasks, args.cpt,
                         int(getattr(args, "test_images_per_class", 100)), server.device, out_dir)
    server.global_eval = ev
    state = {"done": 0}
    started = time.perf_counter()
    if out_dir:  # same manifest fields as GenReplayServer, read by scripts/feddms_stats.py
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "run_manifest.json"), "w") as handle:
            json.dump({**getattr(args, "run_hashes", {}), "method_id": getattr(args, "method_id", None),
                       "seed": int(args.seed),
                       "setting": os.path.basename(os.path.normpath(getattr(args, "protocol_dir", "") or ""))},
                      handle, indent=1)

    def evaluate(task):
        ev.evaluate(LogitsOnly(server.global_model), "post", task, (task + 1) * server.global_rounds - 1)
        state["done"] = task + 1

    for client in server.clients:
        orig = client.train

        def train_hook(*a, _orig=orig, **k):
            task = k.get("task", a[0] if a else None)
            if task is not None:
                for t in range(state["done"], int(task)):  # first local training of a new task
                    evaluate(t)
            return _orig(*a, **k)

        client.train = train_hook

    orig_train = server.train

    def train(*a, **k):
        result = orig_train(*a, **k)
        if state["done"] < args.num_tasks:
            evaluate(args.num_tasks - 1)
        if out_dir:
            summary = {"wall_seconds": time.perf_counter() - started,
                       **{k: v for k, v in ev.summary().items() if k.startswith("final")}}
            with open(os.path.join(out_dir, "run_summary.json"), "w") as handle:
                json.dump(summary, handle, indent=1, default=float)
        return result

    server.train = train
    return ev
