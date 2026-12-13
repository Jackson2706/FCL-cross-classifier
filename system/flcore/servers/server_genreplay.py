"""FedAvg with optional data-free generative replay: methods B01, A01 and B03.

  B01  generator_replay: false                 FedAvg, no generator, no consolidation
  A01  generator_replay: true,  kd weight 0    uniform generative replay (clean common baseline)
  B03  generator_replay: true,  kd weight > 0  A01 + C1 transfer at consolidation

Per task: R synchronous FedAvg rounds (clients train with matched replay), then at
the boundary the generator is trained with the standard objective against the
final uploads, the global classifier is consolidated on a fixed synthetic set,
and the model (and a new generator version) is broadcast.

``replay_mode: legacy_floor`` together with ``compat_visualization_draw: true``
reproduces the historical C0 control of the pre-FedDMS code (README, History) bit-for-bit
(recorded parity test). New runs use
``replay_mode: matched`` and leave the compat draw off.
"""

import copy
import json
import os
import time

import numpy as np
import torch
from flcore.clients.client_genreplay import clientGenReplay
from flcore.common import consolidation, diagnostics, generator_training
from flcore.common.generators import build_generator
from flcore.common.global_eval import GlobalEvaluator
from flcore.common.rng import isolated_rng
from flcore.common.snapshots import SnapshotDumper, cpu_state
from flcore.common.ssl import ssl_warmup
from flcore.servers.serverbase import Server
from torch import optim
from utils.data_utils import read_client_data_FCL_cifar10, read_client_data_FCL_cifar100


class GenReplayServer(Server):
    client_class = clientGenReplay

    def __init__(self, args, times):
        super().__init__(args, times)
        self.method_id = str(getattr(args, "method_id", "A01"))
        self.img_size = 32 if "cifar" in self.dataset.lower() else 224
        self.nz = 256 if "cifar100" in self.dataset.lower() else 100
        self.generator_replay = bool(getattr(args, "generator_replay", True))
        self.kd_weight = float(getattr(args, "consolidation_kd_weight", 0.0))
        self.compat_draw = bool(getattr(args, "compat_visualization_draw", False))
        self.g_steps = int(getattr(args, "g_steps", 500))
        self.samples_per_class = int(getattr(args, "generated_samples_per_class", 200))
        self.classifier_epochs = int(getattr(args, "classifier_epochs", 10))
        self.global_generator = None
        if self.generator_replay:
            # Built right after Server.__init__, as historically, so its init weights are unchanged.
            self.global_generator = build_generator(getattr(args, "gen_type", "advanced"), self.nz,
                                                    self.img_size, args.num_classes, self.device)
            self.optimizer_g = optim.Adam(self.global_generator.parameters(),
                                          lr=float(getattr(args, "generator_optimizer_lr", 2e-4)), betas=(0.5, 0.999))
        self.set_clients(self.client_class)
        self._generator_version = 0
        self._client_generator_version = {int(c.id): -1 for c in self.clients}
        self.client_info_dict = {}
        self.boundary_log = []
        self.recovery_diagnostics = bool(getattr(args, "recovery_diagnostics", False))
        out_dir = self.save_folder if self.offlog else None
        self.global_eval = None
        if bool(getattr(args, "global_eval", True)):
            self.global_eval = GlobalEvaluator(
                self._read_fn(), self.num_clients, self.num_tasks, args.cpt,
                int(getattr(args, "test_images_per_class", 100)), self.device, out_dir)
        self.snapshots = SnapshotDumper(
            getattr(args, "snapshot_dir", None), getattr(args, "snapshot_boundaries", ()),
            getattr(args, "snapshot_rounds", ()), base_meta=getattr(args, "run_hashes", {}))
        if self.offlog:
            manifest = {**getattr(args, "run_hashes", {}), "method_id": self.method_id, "seed": int(args.seed),
                        "setting": os.path.basename(os.path.normpath(getattr(args, "protocol_dir", "") or "")),
                        "wandb_mode_requested": (getattr(args, "wandb", None) or {}).get("mode")
                        if isinstance(getattr(args, "wandb", None), dict) else None}
            with open(os.path.join(self.save_folder, "run_manifest.json"), "w") as handle:
                json.dump(manifest, handle, indent=1)

    # ------------------------------------------------------------------ data
    def _read_fn(self):
        name = self.args.dataset.lower()
        if "cifar100" in name:
            read = read_client_data_FCL_cifar100
        elif "cifar10" in name:
            read = read_client_data_FCL_cifar10
        else:
            raise NotImplementedError(self.args.dataset)
        cpt = self.args.cpt
        return lambda k, task, train=True, count_labels=False: read(
            k, task=task, classes_per_task=cpt, count_labels=count_labels, train=train)

    def _load_task(self, task):
        read = self._read_fn()
        for i, client in enumerate(self.clients):
            train_data, label_info = read(i, task=task, count_labels=True)
            client.next_task(train_data, label_info)

    # ------------------------------------------------------------- training
    def train(self):
        last_round = self.global_rounds - 1
        warm = int(getattr(self.args, "ssl_warmup_rounds", 0))
        if warm > 0:  # protocol switch, off in the main table (see flcore/common/ssl.py)
            ssl_warmup(self, warm, int(getattr(self.args, "ssl_warmup_local_epochs", 1)),
                       float(getattr(self.args, "ssl_warmup_tau", 0.5)),
                       list(getattr(self.args, "ssl_warmup_head", [512, 128])), self.args.seed)
        for task in range(self.num_tasks):
            self._task_start_time = time.perf_counter()
            print(f"\n--- Task {task} ---")
            if task > 0:
                self._load_task(task)
            for r in range(self.global_rounds):
                global_round = r + task * self.global_rounds
                self._start_round_metrics()
                self.selected_clients = self.select_clients()
                for client in self.selected_clients:
                    self._prepare_client(client, task, r, global_round)
                    client.train(task=task)
                keep = r == last_round or self.snapshots.wants_round(task, r)
                self.receive_models(keep_uploads=keep)
                self.aggregate_parameters()
                if self.snapshots.wants_round(task, r):
                    self._dump(f"t{task}_r{r}", task, global_round, uploads=True)
                self.send_models()
                self._global_eval("round", task, global_round)
                self.eval(task=task, glob_iter=global_round, flag="global")
            self.boundary(task, global_round)
            self._write_metrics_summary()
        self._write_run_summary()
        self._log_final_summary()

    def _write_run_summary(self):
        import resource
        summary = {
            "wall_seconds": time.perf_counter() - self._run_start_time,
            "server_seconds_per_boundary": [r.get("server_seconds") for r in self.boundary_log],
            "peak_cpu_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
            "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None,
            "communication": self.communication_accountant.as_dict(),
            "generator_versions": self._generator_version,
            "wandb_mode_effective": getattr(self.tracker, "mode", "disabled") if self.tracker else "disabled",
            "persistent_historical_memory_bytes": sum(p.numel() * p.element_size() for p in
                                                      self.global_generator.parameters()) if self.global_generator else 0,
        }
        if self.global_eval is not None:
            summary.update({k: v for k, v in self.global_eval.summary().items() if k.startswith("final")})
        summary.update(self._summary_extra())
        if self.offlog:
            with open(os.path.join(self.save_folder, "run_summary.json"), "w") as handle:
                json.dump(summary, handle, indent=1, default=float)
        if self.tracker is not None:
            self.tracker.log_summary({f"run/{k}": v for k, v in summary.items() if isinstance(v, (int, float))})
        return summary

    def _summary_extra(self):
        """Method-specific run-summary fields (subclasses)."""
        return {}

    def _prepare_client(self, client, task, round_in_task, global_round):
        """Per-client state set before local training (subclasses add theirs)."""
        client.replay_seed = self._replay_seed(client.id, global_round)

    def _replay_seed(self, client_id, global_round):
        return int(np.random.SeedSequence([int(getattr(self.args, "seed", 0)), 7, int(client_id),
                                           int(global_round)]).generate_state(1)[0])

    def boundary(self, task, global_round):
        record = {"boundary": int(task), "global_round": int(global_round)}
        self._global_eval("pre", task, global_round)
        if self.snapshots.wants_boundary(task):
            self._dump(f"b{task}_pre", task, global_round, uploads=True, generator=True)
        global_pre = copy.deepcopy(self.global_model) if self.recovery_diagnostics else None
        with self.server_compute_timer.measure(task):
            started = time.perf_counter()
            record.update(self.server_boundary_step(task))
            record["server_seconds"] = time.perf_counter() - started
        if self.compat_draw and self.generator_replay:
            # The historical code drew one latent per seen class here for a debug image grid,
            # from the global RNG. Kept only so the parity test can match it.
            seen = sorted({int(c) for client in self.clients for c in client.classes_so_far})
            torch.randn(len(seen), self.nz).to(self.device)
        self.send_models()
        self._global_eval("post", task, global_round)
        if self.recovery_diagnostics:
            self._recovery_diagnostics(task, global_pre)
        if self.snapshots.wants_boundary(task):
            self._dump(f"b{task}_post", task, global_round, generator=True)
        self.eval_task(task=task, glob_iter=task, flag="global")
        self.boundary_log.append(record)
        if self.offlog:
            with open(os.path.join(self.save_folder, "boundary_log.json"), "w") as handle:
                json.dump(self.boundary_log, handle, indent=1, default=float)

    def _recovery_diagnostics(self, task, global_pre):
        """Evaluation-only diagnostics (flcore/common/diagnostics.py); training is untouched."""
        order = np.load(self.args.class_order_path, allow_pickle=False)
        order = order[0] if order.ndim == 2 else order  # shared order required
        started = time.perf_counter()
        rep = diagnostics.boundary_diagnostics(
            task, global_pre, self.global_model, self.teachers() if self.generator_replay else None,
            self.global_generator, self.nz, self.args.data_dir, order, self.args.cpt, self.device,
            n_syn_per_class=int(getattr(self.args, "recovery_diagnostics_syn_per_class", 50)),
            seed=int(getattr(self.args, "seed", 0)))
        rep["seconds"] = time.perf_counter() - started
        os.makedirs(self.save_folder, exist_ok=True)
        with open(os.path.join(self.save_folder, "diagnostics.jsonl"), "a") as handle:
            handle.write(json.dumps(rep, default=float) + "\n")

    def server_boundary_step(self, task):
        """Server-side work at a task boundary (A01/B03: generator training + consolidation)."""
        return self.consolidate(task) if self.generator_replay else {}

    def teachers(self):
        """{client id: (frozen final upload, classes_so_far)} for this boundary."""
        return {k: (info["model"], info["label"]) for k, info in self.client_info_dict.items()}

    def consolidate(self, task):
        seen = self.get_seen_classes()
        teachers = self.teachers()
        support = generator_training.eligible_support(teachers, seen)
        gen_log = generator_training.train_generator(
            self.global_generator, self.global_model, teachers, support, self.optimizer_g, self.g_steps,
            int(getattr(self.args, "generator_batch_size", 128)), self.nz, self.device,
            lambda_cls=float(getattr(self.args, "generator_lambda_cls", 1.0)),
            lambda_kd=float(getattr(self.args, "generator_lambda_kd", 1.0)),
            lambda_bn=float(getattr(self.args, "generator_lambda_bn", 0.1)),
            grad_clip=float(getattr(self.args, "generator_grad_clip", 10.0)))
        if "skipped" not in gen_log:
            self._generator_version += 1
        use_labels = [y for y in sorted(support) if support[y]]
        cls_log = {"skipped": "no usable labels"}
        if use_labels and self.samples_per_class > 0:
            x_all, y_all, batches = consolidation.build_synthetic_set(
                self.global_generator, use_labels, self.samples_per_class, self.nz, self.device)
            targets = self.transfer_targets(teachers, support, x_all, y_all) if self.kd_weight > 0 else None
            optimizer = optim.SGD(self.global_model.parameters(),
                                  lr=float(getattr(self.args, "classifier_optimizer_lr", 1e-3)),
                                  momentum=float(getattr(self.args, "classifier_optimizer_momentum", 0.9)))
            cls_log = consolidation.train_classifier(self.global_model, batches, optimizer, self.classifier_epochs,
                                                     targets=targets, lambda_kd=self.kd_weight)
        self.last_generator_losses = gen_log.get("last")
        return {"generator": gen_log, "classifier": cls_log, "generator_version": self._generator_version}

    def transfer_targets(self, teachers, support, x_all, y_all):
        """C1 teacher distributions; FedDMS overrides this with steward heads."""
        return consolidation.uniform_teacher_targets(teachers, support, x_all, y_all, self.device)

    # ---------------------------------------------------------- communication
    def receive_models(self, keep_uploads=True):
        if keep_uploads:
            self.client_info_dict = {
                c.id: {"model": copy.deepcopy(c.model), "label": list(c.classes_so_far)}
                for c in self.selected_clients
            }
        super().receive_models()
        model = self.uploaded_models[0] if self.uploaded_models else self.global_model
        self.communication_accountant.record_uplink(model, len(self.uploaded_models))

    def send_models(self):
        recipients = []
        for client in self.clients:
            client.set_parameters(self.global_model)
            if self.global_generator is not None and self._client_generator_version[int(client.id)] != self._generator_version:
                client.set_generator_parameters(self.global_generator)
                self._client_generator_version[int(client.id)] = self._generator_version
                recipients.append(client)
        self.communication_accountant.record_downlink(self.global_model, len(self.clients))
        if recipients:
            self.communication_accountant.record_downlink(self.global_generator, len(recipients))

    def get_seen_classes(self):
        return sorted({int(c) for client in self.clients for c in client.classes_so_far})

    # ------------------------------------------------------------ recording
    def _global_eval(self, phase, task, global_round):
        if self.global_eval is None:
            return
        record = self.global_eval.evaluate(self.global_model, phase, task, global_round)
        if self.tracker is not None:
            prefix = f"global_{phase}"
            metrics = {f"{prefix}/task_{t}": a for t, a in enumerate(record["acc"][:task + 1])}
            metrics[f"{prefix}/seen_avg"] = record["seen_avg"]
            self.tracker.log(metrics, step=global_round)

    def _dump(self, name, task, global_round, uploads=False, generator=False):
        items = {"global_model": cpu_state(self.global_model)}
        meta = {"task": int(task), "global_round": int(global_round), "generator_version": self._generator_version}
        if uploads:
            items["uploads"] = {int(k): cpu_state(v["model"]) for k, v in self.client_info_dict.items()}
            items["clients"] = {int(c.id): {"classes_so_far": [int(x) for x in c.classes_so_far],
                                            "current_labels": [int(x) for x in c.current_labels],
                                            "task_dict": {int(t): [int(x) for x in v] for t, v in c.task_dict.items()}}
                                for c in self.clients}
        if generator and self.global_generator is not None:
            items["generator"] = cpu_state(self.global_generator)
        with isolated_rng():
            self.snapshots.dump(name, items, meta)
