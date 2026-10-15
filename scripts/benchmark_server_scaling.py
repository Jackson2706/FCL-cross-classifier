#!/usr/bin/env python3
"""Standalone microbenchmark for FEDRUA server-side generator scaling.

This is deliberately not an end-to-end federated training run.  Every client
is assigned every class.  For an integer expert cap N, class c is assigned the
N clients starting at c modulo K (wrapping around); ``all`` assigns all K
clients.  Images for all classes routed to the same client are grouped into one
client-model forward, matching the per-client masked forward in
``OursV2.train_global_generator``.
"""

import argparse
import csv
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[1]
SYSTEM_ROOT = REPO_ROOT / "system"
if str(SYSTEM_ROOT) not in sys.path:
    sys.path.insert(0, str(SYSTEM_ROOT))

from flcore.hetero.model_factory import build_client_model
from flcore.servers.server_ourv2 import (
    AdvancedGenerator,
    LightCNNGenerator,
    MLPGenerator,
    ResNetGenerator,
)


MEASUREMENT_COLUMNS = [
    "epoch_time_s",
    "peak_gpu_memory_mb",
    "peak_cpu_memory_mb",
    "expert_forward_count",
    "model_load_time_s",
    "host_to_device_time_s",
]
CSV_COLUMNS = ["client_count", "experts_per_class", "repeats"] + MEASUREMENT_COLUMNS


class _ClientPool(list):
    """A list carrying the transfer time measured during construction."""

    model_load_time_s = 0.0


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def build_synthetic_client_pool(
    num_clients, num_classes, device, model_name="small_cnn"
):
    """Build random-weight CIFAR client experts and move them to ``device``."""
    if num_clients < 1:
        raise ValueError("num_clients must be positive")
    device = torch.device(device)
    args = SimpleNamespace(num_classes=int(num_classes), device="cpu")
    pool = _ClientPool(
        build_client_model(model_name, args) for _ in range(int(num_clients))
    )
    start = time.perf_counter()
    for model in pool:
        model.to(device).eval()
        model.requires_grad_(False)
    _synchronize(device)
    pool.model_load_time_s = time.perf_counter() - start
    return pool


def _peak_cpu_memory_mb():
    try:
        import resource

        value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # Linux reports KiB; macOS reports bytes.
        divisor = 1024.0 if sys.platform.startswith("linux") else 1024.0 ** 2
        return value / divisor
    except (ImportError, AttributeError, OSError):
        return None


def _parse_expert_cap(experts_per_class, num_clients):
    if isinstance(experts_per_class, str):
        value = experts_per_class.strip().lower()
        if value == "all":
            return num_clients
        experts_per_class = int(value)
    cap = int(experts_per_class)
    if cap < 1:
        raise ValueError("experts_per_class must be 'all' or a positive integer")
    return min(cap, num_clients)


def run_one_generator_epoch(
    generator,
    client_pool,
    experts_per_class,
    num_classes,
    nz,
    device,
    steps=10,
):
    """Time representative generator steps and return epoch measurements."""
    if not client_pool:
        raise ValueError("client_pool must not be empty")
    if steps < 1 or num_classes < 1:
        raise ValueError("steps and num_classes must be positive")
    device = torch.device(device)
    model_load_time = getattr(client_pool, "model_load_time_s", None)
    if model_load_time is None:
        load_start = time.perf_counter()
        for model in client_pool:
            model.to(device).eval().requires_grad_(False)
        _synchronize(device)
        model_load_time = time.perf_counter() - load_start

    generator.to(device).train()
    optimizer = torch.optim.Adam(generator.parameters(), lr=1e-3)
    cap = _parse_expert_cap(experts_per_class, len(client_pool))
    routing = [[] for _ in client_pool]
    for class_id in range(num_classes):
        for offset in range(cap):
            routing[(class_id + offset) % len(client_pool)].append(class_id)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    expert_forward_count = 0
    transfer_time = 0.0
    _synchronize(device)
    epoch_start = time.perf_counter()

    for _ in range(int(steps)):
        # One balanced synthetic batch: one image for every class.
        host_z = torch.randn(num_classes, nz)
        host_labels = torch.arange(num_classes, dtype=torch.long)
        transfer_start = time.perf_counter()
        z = host_z.to(device)
        labels = host_labels.to(device)
        _synchronize(device)
        transfer_time += time.perf_counter() - transfer_start

        optimizer.zero_grad(set_to_none=True)
        images = generator(z, labels)
        loss = images.square().mean() * 1e-4  # representative stabilizer
        for client_id, class_ids in enumerate(routing):
            if not class_ids:
                continue
            index = torch.as_tensor(class_ids, device=device, dtype=torch.long)
            logits = client_pool[client_id](images.index_select(0, index))
            loss = loss + F.cross_entropy(logits, labels.index_select(0, index))
            expert_forward_count += 1
        loss.backward()
        optimizer.step()

    _synchronize(device)
    epoch_time = time.perf_counter() - epoch_start
    gpu_peak = (
        torch.cuda.max_memory_allocated(device) / 1024.0 ** 2
        if device.type == "cuda"
        else None
    )
    return {
        "epoch_time_s": float(epoch_time),
        "peak_gpu_memory_mb": None if gpu_peak is None else float(gpu_peak),
        "peak_cpu_memory_mb": _peak_cpu_memory_mb(),
        "expert_forward_count": int(expert_forward_count),
        "model_load_time_s": float(model_load_time),
        "host_to_device_time_s": float(transfer_time),
    }


def _comma_values(raw):
    return [item.strip() for item in raw.split(",") if item.strip()]


def _build_generator(gen_type, nz, num_classes):
    generators = {
        "advanced": AdvancedGenerator,
        "light": LightCNNGenerator,
        "mlp": MLPGenerator,
        "resnet": ResNetGenerator,
    }
    try:
        cls = generators[gen_type.lower()]
    except KeyError as exc:
        raise ValueError(f"unknown gen_type {gen_type!r}") from exc
    return cls(nz=nz, num_classes=num_classes)


def _mean_results(results):
    averaged = {}
    for column in MEASUREMENT_COLUMNS:
        values = [result[column] for result in results if result[column] is not None]
        averaged[column] = sum(values) / len(values) if values else None
    averaged["expert_forward_count"] = int(
        round(averaged["expert_forward_count"])
    )
    return averaged


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client_counts", default="20,100,200,500,1000")
    parser.add_argument("--experts_per_class", default="all,20,10,5")
    parser.add_argument("--num_classes", type=int, default=100)
    parser.add_argument("--gen_type", default="advanced")
    parser.add_argument("--model_name", default="small_cnn")
    parser.add_argument("--nz", type=int, default=256)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--out", default="outputs/rebuttal/e7/scaling_results.csv"
    )
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error(f"CUDA device requested but unavailable: {device}")
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    rows = []
    for client_count_text in _comma_values(args.client_counts):
        client_count = int(client_count_text)
        pool = build_synthetic_client_pool(
            client_count, args.num_classes, device, args.model_name
        )
        for expert_spec in _comma_values(args.experts_per_class):
            measurements = []
            for _ in range(args.repeats):
                generator = _build_generator(
                    args.gen_type, args.nz, args.num_classes
                )
                measurements.append(
                    run_one_generator_epoch(
                        generator,
                        pool,
                        expert_spec,
                        args.num_classes,
                        args.nz,
                        device,
                        args.steps,
                    )
                )
            row = {
                "client_count": client_count,
                "experts_per_class": expert_spec,
                "repeats": args.repeats,
                **_mean_results(measurements),
            }
            rows.append(row)
        del pool

    out_path = Path(args.out)
    os.makedirs(out_path.parent, exist_ok=True)
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print("clients experts repeats epoch_s forwards gpu_peak_mb cpu_peak_mb")
    for row in rows:
        gpu = "-" if row["peak_gpu_memory_mb"] is None else f"{row['peak_gpu_memory_mb']:.1f}"
        cpu = "-" if row["peak_cpu_memory_mb"] is None else f"{row['peak_cpu_memory_mb']:.1f}"
        print(
            f"{row['client_count']:7} {row['experts_per_class']:>7} "
            f"{row['repeats']:7} {row['epoch_time_s']:7.3f} "
            f"{row['expert_forward_count']:8} {gpu:>11} {cpu:>11}"
        )
    return rows


if __name__ == "__main__":
    main()
