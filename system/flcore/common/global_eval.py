"""Explicit evaluation of the single global model on every task slot.

The test set of task slot t is the union of all clients' test shards for t. Under
the shared class order this covers each class's test rows exactly once, which is
asserted. Runs inside ``isolated_rng`` and ``preserved_module_mode``, fp32 with
autocast off, and raises if any BN buffer changes.
"""

import csv
import json
import os

import numpy as np
import torch
from flcore.common.rng import isolated_rng, preserved_module_mode


class GlobalEvaluator:
    def __init__(self, read_fn, num_clients, num_tasks, cpt, test_per_class, device, out_dir, batch_size=500):
        self.read_fn, self.num_clients, self.num_tasks = read_fn, num_clients, num_tasks
        self.cpt, self.test_per_class, self.device = cpt, test_per_class, device
        self.out_dir, self.batch_size = out_dir, batch_size
        self._cache = {}
        self.matrices = {"pre": [], "post": [], "pre_seen_masked": [], "post_seen_masked": []}
        self.records = []

    def _task_data(self, task):
        if task not in self._cache:
            with isolated_rng():
                xs, ys = [], []
                for k in range(self.num_clients):
                    data = self.read_fn(k, task=task, train=False)
                    for i in range(len(data)):  # test transform is deterministic
                        x, y = data[i]
                        xs.append(x)
                        ys.append(int(y))
            x, y = torch.stack(xs), torch.tensor(ys)
            labels, counts = torch.unique(y, return_counts=True)
            expected = self.cpt * self.test_per_class
            if len(y) != expected or len(labels) != self.cpt or not (counts == self.test_per_class).all():
                raise AssertionError(
                    f"task {task}: global test set has {len(y)} samples over {len(labels)} classes "
                    f"(expected {expected} over {self.cpt}, {self.test_per_class} each); shared order required")
            self._cache[task] = (x, y)
        return self._cache[task]

    @torch.no_grad()
    def accuracy(self, model):
        """Per task slot, argmax over all C outputs (the historical protocol metric)."""
        return self._accuracies(model, None)[0]

    @torch.no_grad()
    def _accuracies(self, model, task):
        """(all-output accuracies for every slot, seen-masked accuracies for slots 0..task). Seen-masked: argmax
        restricted to the classes of slots 0..task, the class-incremental prediction space (unseen classes
        excluded); computed from the same forward pass."""
        buffers = [b.detach().clone() for b in model.buffers()]
        accs, accs_seen = [], []
        seen = None if task is None else torch.unique(torch.cat([self._task_data(t)[1] for t in range(task + 1)]))
        with isolated_rng(), preserved_module_mode(model), torch.autocast(self.device_type, enabled=False):
            model.eval()
            for t in range(self.num_tasks):
                x, y = self._task_data(t)
                correct = correct_seen = 0
                for start in range(0, len(y), self.batch_size):
                    out = model(x[start:start + self.batch_size].to(self.device).float()).cpu()
                    yb = y[start:start + self.batch_size]
                    correct += int((out.argmax(1) == yb).sum())
                    if seen is not None and t <= task:
                        correct_seen += int((seen[out[:, seen].argmax(1)] == yb).sum())
                accs.append(correct / len(y))
                if seen is not None and t <= task:
                    accs_seen.append(correct_seen / len(y))
        for before, after in zip(buffers, model.buffers()):
            if not torch.equal(before, after):
                raise AssertionError("global evaluation changed a model buffer")
        return accs, accs_seen

    @property
    def device_type(self):
        return torch.device(self.device).type

    def evaluate(self, model, phase, task, global_round):
        """phase: 'round' (after an ordinary sync), 'pre' or 'post' (around consolidation)."""
        accs, accs_seen = self._accuracies(model, int(task))
        record = {"phase": phase, "task": int(task), "global_round": int(global_round),
                  "acc": accs, "seen_avg": float(np.mean(accs[:task + 1])),
                  "acc_seen_masked": accs_seen, "seen_avg_masked": float(np.mean(accs_seen))}
        self.records.append(record)
        if phase in self.matrices:
            self.matrices[phase].append(accs)
            self.matrices[f"{phase}_seen_masked"].append(accs_seen)
        if self.out_dir:
            os.makedirs(self.out_dir, exist_ok=True)
            with open(os.path.join(self.out_dir, "global_eval.jsonl"), "a") as handle:
                handle.write(json.dumps(record) + "\n")
            if phase in ("pre", "post"):
                for name in (phase, f"{phase}_seen_masked"):  # rows of the masked matrix have length b + 1
                    with open(os.path.join(self.out_dir, f"global_acc_matrix_{name}.csv"), "w", newline="") as handle:
                        csv.writer(handle).writerows(self.matrices[name])
                self.write_summary()
        return record

    def summary(self):
        out = {"boundaries": []}
        for phase in ("pre", "post"):
            for b, row in enumerate(self.matrices[phase]):
                entry = next((e for e in out["boundaries"] if e["boundary"] == b), None)
                if entry is None:
                    entry = {"boundary": b, "chance": 1.0 / (self.cpt * (b + 1))}
                    out["boundaries"].append(entry)
                entry[phase] = {
                    "old": float(np.mean(row[:b])) if b > 0 else None,
                    "new": float(row[b]),
                    "avg_seen": float(np.mean(row[:b + 1])),
                    "forgetting": forgetting(self.matrices[phase][:b + 1]),
                }
        post = self.matrices["post"]
        if len(post) == self.num_tasks:
            out["final_average_accuracy"] = float(np.mean(post[-1]))
            out["final_forgetting"] = forgetting(post)
        masked = self.matrices.get("post_seen_masked", [])
        if len(masked) == self.num_tasks:  # primary class-incremental metric (unseen classes excluded)
            out["final_average_accuracy_seen_masked"] = float(np.mean(masked[-1]))
            out["final_forgetting_seen_masked"] = forgetting(masked)
        return out

    def write_summary(self):
        with open(os.path.join(self.out_dir, "global_summary.json"), "w") as handle:
            json.dump(self.summary(), handle, indent=1)


def forgetting(matrix):
    """Mean over old tasks j < b of max_{j<=l<b} a[l][j] - a[b][j]; None at b = 0."""
    b = len(matrix) - 1
    if b <= 0:
        return None
    return float(np.mean([max(matrix[l][j] for l in range(j, b)) - matrix[b][j] for j in range(b)]))
