"""Count client-task shards without a full batch in the pinned paper protocols."""
from pathlib import Path

import numpy as np
import yaml

from make_fcl_protocol import build


def main():
    root = Path(__file__).resolve().parents[1] / "configs"
    print("dataset protocol client_tasks empty nonempty_below_batch rows_dropped_by_legacy_loader")
    for dataset in sorted((root / "experiments").iterdir()):
        for protocol in ("iid", "dir05", "dir01"):
            spec = yaml.safe_load((root / "protocols" / f"{protocol}.yaml").read_text())
            totals = np.zeros(4, dtype=int)
            for seed in spec["seeds"]:
                folder = dataset / protocol
                can, lander = [
                    yaml.safe_load((folder / f"{method}__s{seed}.yaml").read_text())
                    for method in ("B09", "B07")
                ]
                batch = can["batch_size"]
                _, _, meta = build(spec["num_clients"], can["num_classes"], spec["num_tasks"],
                                   can["required_n_train"], spec["allocation"], spec.get("alpha"),
                                   seed, spec["order"])
                for config in (can, lander):
                    if config["batch_size"] != batch or any(
                        config["protocol_" + key] != meta[key]
                        for key in ("sha256_class_order", "sha256_train_assign")
                    ):
                        raise ValueError(f"Protocol or batch mismatch in {folder} seed {seed}")
                sizes = np.array(meta["measured"]["per_client_task_train_samples"])
                totals += [sizes.size, (sizes == 0).sum(), ((sizes > 0) & (sizes < batch)).sum(),
                           (sizes % batch).sum()]
            print(dataset.name, protocol, *totals)


if __name__ == "__main__":
    main()
