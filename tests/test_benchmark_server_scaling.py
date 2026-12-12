"""Tiny CPU checks for the standalone server-scaling microbenchmark."""

import csv
import os
from pathlib import Path
import sys
import tempfile

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
import benchmark_server_scaling as benchmark


def test_one_generator_epoch_cpu():
    device = torch.device("cpu")
    pool = benchmark.build_synthetic_client_pool(2, 4, device)
    generator = benchmark.MLPGenerator(nz=8, num_classes=4)
    result = benchmark.run_one_generator_epoch(
        generator, pool, "all", 4, 8, device, steps=1
    )
    assert set(result) == set(benchmark.MEASUREMENT_COLUMNS)
    for key in (
        "epoch_time_s",
        "model_load_time_s",
        "host_to_device_time_s",
    ):
        assert isinstance(result[key], float) and result[key] >= 0
    assert result["peak_cpu_memory_mb"] is None or isinstance(
        result["peak_cpu_memory_mb"], float
    )
    assert result["peak_gpu_memory_mb"] in (None, 0)
    # All clients own all classes, grouped like the real per-client loop.
    assert result["expert_forward_count"] == 2


def test_main_writes_one_csv_row():
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "scaling.csv"
        rows = benchmark.main(
            [
                "--client_counts",
                "2",
                "--experts_per_class",
                "all",
                "--num_classes",
                "4",
                "--gen_type",
                "mlp",
                "--nz",
                "8",
                "--steps",
                "1",
                "--repeats",
                "1",
                "--device",
                "cpu",
                "--out",
                str(output),
            ]
        )
        assert len(rows) == 1
        with output.open(newline="") as handle:
            csv_rows = list(csv.reader(handle))
        assert csv_rows[0] == benchmark.CSV_COLUMNS
        assert len(csv_rows) == 2


if __name__ == "__main__":
    test_one_generator_epoch_cpu()
    test_main_writes_one_csv_row()
    print("benchmark server scaling tests passed")
