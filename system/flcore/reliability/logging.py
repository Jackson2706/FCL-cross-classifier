"""Best-effort structured reliability logging."""

import json
import os

import torch
from flcore.utils.json_io import atomic_write_json


class ReliabilityLogger:
    """Accumulate classifier batches and append one JSON record per consolidation."""

    def __init__(self, run_dir, accept_threshold=0.0, bins=20):
        self.path = os.path.join(run_dir, "reliability_log.json")
        self.accept_threshold = float(accept_threshold)
        self.bins = int(bins)
        self.records = []
        self.calibration_records = []
        self._batches = []

    def add_batch(
        self, weights, labels, source_clients, correct, missing_signals=(),
        density_gate=None, density_distance=None, density_tau=None,
        singleton_mask=None, singleton_mode="disabled",
        singleton_expert_available=None,
        eligible_expert_count=None,
    ):
        try:
            batch = {
                "weights": weights.detach().cpu().float(),
                "labels": labels.detach().cpu().long(),
                "source_clients": source_clients.detach().cpu().long(),
                "correct": correct.detach().cpu().bool(),
                "missing_signals": list(missing_signals),
                "singleton_mode": str(singleton_mode),
            }
            if singleton_mask is not None:
                batch["singleton_mask"] = singleton_mask.detach().cpu().bool()
                batch["singleton_expert_available"] = (
                    singleton_expert_available.detach().cpu().bool()
                )
            if eligible_expert_count is not None:
                batch["eligible_expert_count"] = (
                    eligible_expert_count.detach().cpu().long()
                )
            if density_gate is not None:
                batch["density_gate"] = density_gate.detach().cpu().bool()
                batch["density_distance"] = density_distance.detach().cpu().float()
                batch["density_tau"] = float(density_tau)
            self._batches.append(batch)
        except Exception as error:
            print(f"[Reliability] Warning: could not record batch: {error}")

    @staticmethod
    def _means_by_key(weights, keys):
        result = {}
        for key in torch.unique(keys).tolist():
            mask = keys == key
            result[str(int(key))] = float(weights[mask].mean())
        return result

    def finish_consolidation(self, mode):
        try:
            if not self._batches:
                return
            weights = torch.cat([batch["weights"] for batch in self._batches])
            labels = torch.cat([batch["labels"] for batch in self._batches])
            sources = torch.cat([batch["source_clients"] for batch in self._batches])
            correct = torch.cat([batch["correct"] for batch in self._batches])
            finite_weights = weights[torch.isfinite(weights)]
            histogram_min = float(finite_weights.min()) if finite_weights.numel() else 0.0
            histogram_max = float(finite_weights.max()) if finite_weights.numel() else 1.0
            if histogram_max <= histogram_min:
                histogram_min, histogram_max = 0.0, 1.0
            edges = torch.linspace(histogram_min, histogram_max, self.bins + 1)
            counts = torch.histc(
                weights, bins=self.bins, min=histogram_min, max=histogram_max
            ).long()
            missing = sorted({
                signal for batch in self._batches for signal in batch["missing_signals"]
            })
            accepted = weights >= self.accept_threshold
            record = {
                "consolidation": len(self.records),
                "mode": str(mode),
                "weight_histogram": {
                    "bin_edges": [float(value) for value in edges],
                    "counts": [int(value) for value in counts],
                },
                "mean_weight": float(weights.mean()),
                "std_weight": float(weights.std(unbiased=False)),
                "min_weight": float(weights.min()),
                "max_weight": float(weights.max()),
                "accepted_ratio": float(accepted.float().mean()),
                "mean_weight_by_class": self._means_by_key(weights, labels),
                "mean_weight_by_source_client": self._means_by_key(weights, sources),
                "accepted": int(accepted.sum()),
                "rejected": int((~accepted).sum()),
                "reliability_vs_correctness": {
                    "correct_count": int(correct.sum()),
                    "incorrect_count": int((~correct).sum()),
                    "mean_weight_correct": (
                        float(weights[correct].mean()) if correct.any() else None
                    ),
                    "mean_weight_incorrect": (
                        float(weights[~correct].mean()) if (~correct).any() else None
                    ),
                },
                "missing_signals": missing,
            }
            expert_count_batches = [
                batch for batch in self._batches
                if "eligible_expert_count" in batch
            ]
            if expert_count_batches:
                expert_counts = torch.cat([
                    batch["eligible_expert_count"]
                    for batch in expert_count_batches
                ])
                unique, frequencies = torch.unique(
                    expert_counts, return_counts=True
                )
                record["eligible_experts"] = {
                    "histogram": {
                        str(int(count)): int(frequency)
                        for count, frequency in zip(unique, frequencies)
                    },
                    "mean": float(expert_counts.float().mean()),
                    "single_expert_frequency": float(
                        expert_counts.eq(1).float().mean()
                    ),
                    "zero_expert_frequency": float(
                        expert_counts.eq(0).float().mean()
                    ),
                }
            singleton_batches = [
                batch for batch in self._batches if "singleton_mask" in batch
            ]
            if singleton_batches:
                singleton_mask = torch.cat([
                    batch["singleton_mask"] for batch in singleton_batches
                ])
                available = torch.cat([
                    batch["singleton_expert_available"]
                    for batch in singleton_batches
                ])
                unavailable = singleton_mask & ~available
                record["singleton_reliability"] = {
                    "mode": singleton_batches[0]["singleton_mode"],
                    "samples": int(singleton_mask.sum()),
                    "expert_available": int((singleton_mask & available).sum()),
                    "expert_unavailable": int(unavailable.sum()),
                    "mean_weight": (
                        float(weights[singleton_mask].mean())
                        if singleton_mask.any() else None
                    ),
                }
            gated_batches = [batch for batch in self._batches if "density_gate" in batch]
            if gated_batches:
                gates = torch.cat([batch["density_gate"] for batch in gated_batches])
                distances = torch.cat([batch["density_distance"] for batch in gated_batches])
                record["boundary"] = {
                    "density_gate_accepted": int(gates.sum()),
                    "density_gate_total": int(gates.numel()),
                    "adversarial_replay_acceptance_ratio": float(gates.float().mean()),
                    "mean_bn_distance": float(distances.mean()),
                    "density_tau_by_batch": [batch["density_tau"] for batch in gated_batches],
                }
            self.records.append(record)
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            self._write()
        except Exception as error:
            print(f"[Reliability] Warning: could not record consolidation: {error}")
        finally:
            self._batches = []

    def add_calibration(self, ece, task, global_round, num_samples, bins, temperature):
        """Append a guarded real-test-set ECE record."""

        try:
            self.calibration_records.append({
                "task": int(task),
                "global_round": int(global_round),
                "ece": float(ece),
                "num_samples": int(num_samples),
                "bins": int(bins),
                "temperature": float(temperature),
            })
            self._write()
        except Exception as error:
            print(f"[Reliability] Warning: could not record calibration: {error}")

    def _write(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        atomic_write_json(self.path, {
            "calibration": self.calibration_records,
            "consolidations": self.records,
        }, "reliability_log.json")
