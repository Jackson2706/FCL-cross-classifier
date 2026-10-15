#!/usr/bin/env python
"""Generate paired baseline/FEDRUA schedules with one shared participation mask.

The participation RNG is traversed in round-major, then client-major order:
``round=0, clients=0..N-1; round=1, clients=0..N-1; ...``.  FEDRUA task
progression uses a separate TaskScheduler RNG seeded with ``seed + 1_000_003``.
"""

import argparse
import os
import random
import sys


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYSTEM_ROOT = os.path.join(REPO_ROOT, "system")
if SYSTEM_ROOT not in sys.path:
    sys.path.insert(0, SYSTEM_ROOT)

from flcore.scheduler.task_scheduler import TaskScheduler
from flcore.utils.json_io import atomic_write_json


PROGRESSION_SEED_OFFSET = 1_000_003
STANDARD_RATES = (1.0, 0.5, 0.25, 0.1)


def build_participation_mask(num_clients, total_rounds, rate, seed):
    """Return a deterministic mask, drawing in round-major/client-major order."""
    if num_clients < 0 or total_rounds < 0:
        raise ValueError("num_clients and total_rounds must be non-negative")
    rate = float(rate)
    if not 0.0 <= rate <= 1.0:
        raise ValueError("participation rate must be in [0, 1]")

    mask = {client_id: [] for client_id in range(num_clients)}
    if rate == 1.0:
        for client_id in mask:
            mask[client_id] = [True] * total_rounds
        return mask

    rng = random.Random(int(seed))
    for _round_id in range(total_rounds):
        for client_id in range(num_clients):
            mask[client_id].append(rng.random() < rate)
    return mask


def lockstep_task_ids(num_clients, total_rounds, rounds_per_task):
    """Return shared task clocks, inferring task count from the total duration."""
    if num_clients < 0 or total_rounds < 0 or rounds_per_task <= 0:
        raise ValueError("num_clients/total_rounds must be non-negative and rounds_per_task positive")
    num_tasks = max(1, (total_rounds + rounds_per_task - 1) // rounds_per_task)
    return {
        client_id: [
            min(num_tasks - 1, round_id // rounds_per_task)
            for round_id in range(total_rounds)
        ]
        for client_id in range(num_clients)
    }


def independent_task_ids(
    num_clients,
    total_rounds,
    rounds_per_task,
    num_tasks,
    seed,
    progression,
    speed_interval,
):
    """Materialize independent clocks from TaskScheduler, ignoring its activity."""
    if progression not in {"uniform_speed", "fixed_groups"}:
        raise ValueError("progression must be 'uniform_speed' or 'fixed_groups'")
    scheduler = TaskScheduler(
        num_clients=num_clients,
        num_tasks=num_tasks,
        rounds_per_task=rounds_per_task,
        mode=progression,
        max_task_lag=max(0, num_tasks - 1),
        client_dropout_rate=0.0,
        permanent_dropout_rate=0.0,
        partial_participation_rate=1.0,
        seed=int(seed) + PROGRESSION_SEED_OFFSET,
        speed_interval=speed_interval,
    )
    task_ids = {client_id: [] for client_id in range(num_clients)}
    # TaskScheduler is stateful and explicitly requires strictly sequential access.
    for round_id in range(total_rounds):
        states = scheduler.state_for_round(round_id)
        for client_id, state in states.items():
            task_ids[client_id].append(min(num_tasks - 1, state.task_id))
    return task_ids


def write_schedule(path, task_ids, mask):
    """Write a dense custom-schedule JSON artifact atomically."""
    if set(task_ids) != set(mask):
        raise ValueError("task_ids and mask must contain the same clients")
    clients = {}
    for client_id in sorted(task_ids):
        if len(task_ids[client_id]) != len(mask[client_id]):
            raise ValueError(f"task and mask lengths differ for client {client_id}")
        clients[str(client_id)] = [
            {"round": round_id, "task_id": int(task_id), "active": bool(active)}
            for round_id, (task_id, active) in enumerate(
                zip(task_ids[client_id], mask[client_id])
            )
        ]
    atomic_write_json(path, {"clients": clients}, os.path.basename(os.fspath(path)))


def generate_schedule_files(
    num_clients,
    num_tasks,
    rounds_per_task,
    participation_rate,
    seed,
    out_dir,
    progression="uniform_speed",
    speed_interval=(0.5, 1.0),
):
    """Generate and return the baseline and FEDRUA schedule paths."""
    if num_tasks <= 0 or rounds_per_task <= 0:
        raise ValueError("num_tasks and rounds_per_task must be positive")
    total_rounds = num_tasks * rounds_per_task
    mask = build_participation_mask(
        num_clients, total_rounds, participation_rate, seed
    )
    baseline_tasks = lockstep_task_ids(
        num_clients, total_rounds, rounds_per_task
    )
    fedrua_tasks = independent_task_ids(
        num_clients,
        total_rounds,
        rounds_per_task,
        num_tasks,
        seed,
        progression,
        speed_interval,
    )

    os.makedirs(out_dir, exist_ok=True)
    rate_label = str(float(participation_rate))
    stem = f"participation_rate{rate_label}_seed{int(seed)}"
    baseline_path = os.path.join(out_dir, f"{stem}_baseline.json")
    fedrua_path = os.path.join(out_dir, f"{stem}_fedrua.json")
    write_schedule(baseline_path, baseline_tasks, mask)
    write_schedule(fedrua_path, fedrua_tasks, mask)
    return baseline_path, fedrua_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_clients", type=int, default=100)
    parser.add_argument("--num_tasks", type=int, required=True)
    parser.add_argument("--rounds_per_task", type=int, required=True)
    rates = parser.add_mutually_exclusive_group(required=True)
    rates.add_argument("--participation_rate", type=float, choices=STANDARD_RATES)
    rates.add_argument("--all_rates", action="store_true")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument(
        "--progression",
        choices=("uniform_speed", "fixed_groups"),
        default="uniform_speed",
    )
    parser.add_argument("--speed_interval", type=float, nargs=2, default=(0.5, 1.0))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    rates = STANDARD_RATES if args.all_rates else (args.participation_rate,)
    for rate in rates:
        generate_schedule_files(
            num_clients=args.num_clients,
            num_tasks=args.num_tasks,
            rounds_per_task=args.rounds_per_task,
            participation_rate=rate,
            seed=args.seed,
            out_dir=args.out_dir,
            progression=args.progression,
            speed_interval=args.speed_interval,
        )


if __name__ == "__main__":
    main()
