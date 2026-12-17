"""FedDMS: Federated Distributed Memory Stewardship (built on GenReplayServer).

Every mechanism is one config switch. With all of them off this server is the A01/B03
baseline exactly (tests/test_feddms_methods.py::test_feddms_all_off_equals_a01).

  feddms_assignment        none | uniform (A2-U) | random (A2-R) | conflict (A2-C)
  feddms_projection        none | margin (M) | kl (K)
  feddms_projection_scope  personalized (client k gets W_g + Delta_k) | global (the global head is corrected)
  feddms_replay            uniform | partitioned (assignment-proportional matched replay)
  feddms_transfer          uploads | probe | projected_global | steward   (C1 KD target source)

Variants (addendum "Variant mapping"): A02 transfer=probe; A03 margin/global/projected_global;
A04 kl/global/projected_global; A05 uniform+margin/personalized+steward; A06 conflict+partitioned
(no correction); A07 random+margin/personalized+partitioned+steward; A08 conflict+margin/
personalized+steward; FedDMS conflict+margin/personalized+partitioned+steward.

Lifecycle (addendum "Lifecycle"):
- boundary t: train the generator (standard objective); freeze ``feddms_probes_per_class`` probes per
  class of task t from it and score them with the final uploads of the clients that saw the
  class; C1 on X = P u S' with the variant's target source; then recompute the assignment against
  the consolidated global model.
- after every ordinary sync except the last round of a task (a boundary follows and would
  overwrite it) and after every boundary broadcast except the final one (no training follows; the
  global-head correction of A03/A04 is kept there, since it changes the delivered model): apply the
  correction against the current global eval-mode features. A solve that is not FEASIBLE leaves
  that head uncorrected and is logged; it never counts as protection.
Evaluation is always of the single global model.
"""

import json
import os

import numpy as np
import torch
from flcore.common import consolidation as common_consolidation
from flcore.common import generator_training
from flcore.common.rng import isolated_rng
from flcore.feddms import consolidation as fc
from flcore.feddms import probes as fp
from flcore.feddms import projection as pj
from flcore.feddms import stewardship as st
from flcore.servers.server_genreplay import GenReplayServer
from torch import optim
from flcore.common.protocol import arrays as protocol_arrays

SWITCHES = {
    "feddms_assignment": ("none", "uniform", "random", "conflict"),
    "feddms_projection": ("none", "margin", "kl"),
    "feddms_projection_scope": ("personalized", "global"),
    "feddms_replay": ("uniform", "partitioned"),
    "feddms_transfer": ("uploads", "probe", "projected_global", "steward"),
}
OFF = {name: values[0] for name, values in SWITCHES.items()}


def check_switches(f):
    for name, value in f.items():
        if value not in SWITCHES[name]:
            raise ValueError(f"{name} must be one of {SWITCHES[name]}, got {value!r}")
    personal = f["feddms_projection"] != "none" and f["feddms_projection_scope"] == "personalized"
    central = f["feddms_projection"] != "none" and f["feddms_projection_scope"] == "global"
    if personal and f["feddms_assignment"] == "none":
        raise ValueError("personalized projection needs an assignment")
    if personal and f["feddms_projection"] == "kl":
        raise ValueError("personalized projection is defined for (M) only")
    if central and f["feddms_assignment"] != "none":
        raise ValueError("global projection uses no assignment")
    if f["feddms_replay"] == "partitioned" and f["feddms_assignment"] == "none":
        raise ValueError("partitioned replay needs an assignment")
    if f["feddms_transfer"] == "steward" and not personal:
        raise ValueError("steward transfer needs personalized projection")
    if f["feddms_transfer"] == "projected_global" and not central:
        raise ValueError("projected_global transfer needs global projection")
    return personal, central


class FedDMSServer(GenReplayServer):
    def __init__(self, args, times):
        self.feddms = {name: getattr(args, name, OFF[name]) for name in SWITCHES}
        self.personal, self.central = check_switches(self.feddms)
        self.active = any(v != OFF[k] for k, v in self.feddms.items())
        if self.active and not bool(getattr(args, "generator_replay", True)):
            raise ValueError("FedDMS mechanisms need the generator (generator_replay: true)")
        self.per_class = int(getattr(args, "feddms_probes_per_class", 10))
        self.rho = float(getattr(args, "feddms_rho", 0.5))
        self.gamma_min = float(getattr(args, "feddms_gamma_min", 0.01))
        self.gamma_max = float(getattr(args, "feddms_gamma_max", 5.0))
        self.top_m = int(getattr(args, "feddms_top_m", 5))
        self.conflict_passes = int(getattr(args, "feddms_conflict_max_passes", 5))
        cap = getattr(args, "feddms_conflict_candidate_cap", None)
        self.conflict_cap = None if cap in (None, "none") else int(cap)
        super().__init__(args, times)
        self.bank = fp.ProbeBank(self.num_clients, args.num_classes) if self.active else None
        self.obligations = None  # [K, N] bool
        self.feddms_log = []
        self._round = (0, 0)
        self._personal_pending = None  # {k: Delta} applied by the next send_models

    # ------------------------------------------------------------ helpers
    def _log(self, entry):
        self.feddms_log.append(entry)
        if self.offlog:
            with open(os.path.join(self.save_folder, "feddms_log.jsonl"), "a") as handle:
                handle.write(json.dumps(entry, default=float) + "\n")

    def _probe_features(self, model):
        with isolated_rng():
            return fc.features(model, self.bank.x.to(self.device))

    def _gammas(self):
        G, floor = self.bank.gammas(self.rho, self.gamma_min, self.gamma_max)
        return G, floor

    def _personal_deltas(self, model, kind):
        """{k: Delta_k} for every client with obligations, against ``model``'s eval features."""
        feat = self._probe_features(model)
        H = pj.augment(feat).cpu()
        W = pj.head_matrix(model.head).cpu()
        G, floor = self._gammas()
        y = self.bank.y
        deltas, rows = {}, []
        for k in range(self.num_clients):
            idx = np.nonzero(self.obligations[k] & self.bank.valid[k].numpy())[0]
            if len(idx) == 0:
                continue
            idx_t = torch.as_tensor(idx)
            r = pj.solve_margin(W, H[idx_t], y[idx_t], G[k, idx_t], top_m=self.top_m)
            rows.append({"client": k, "n": int(len(idx)), "label": r["label"], "cost": r["cost"],
                         "max_violation": r["verify"].get("max_violation")})
            if r["label"] == pj.FEASIBLE:
                deltas[k] = r["delta"]
        self._log({"kind": kind, "task": self._round[0], "round": self._round[1], "scope": "personalized",
                   "gamma_floor": floor, "spectrum": pj.spectrum(H), "clients": rows})
        return deltas, feat

    def _central_delta(self, model, kind):
        """Delta for the global head (A03 (M) with gamma_i = max over valid clients; A04 (K) on T-bar)."""
        feat = self._probe_features(model)
        H = pj.augment(feat).cpu()
        W = pj.head_matrix(model.head).cpu()
        y = self.bank.y
        if self.feddms["feddms_projection"] == "margin":
            G, floor = self._gammas()
            g = torch.nan_to_num(G, nan=-float("inf")).max(0).values
            keep = torch.isfinite(g)
            r = pj.solve_margin(W, H[keep], y[keep], g[keep], top_m=self.top_m)
        else:
            Tbar, ok = self.bank.barycenter()
            a, b, _ = fp.top_and_competitor(Tbar[ok], y[ok])
            floor, keep = None, ok
            r = pj.solve_kl(W, H[ok], Tbar[ok], self.rho * fp.kappa(a, b))
        cov = None
        if r["label"] == pj.FEASIBLE:
            head = torch.nn.Linear(W.shape[1] - 1, W.shape[0]).double()
            head.weight.data, head.bias.data = (W + r["delta"])[:, :-1].clone(), (W + r["delta"])[:, -1].clone()
            cov = pj.coverage_fp32(head.float(), feat[keep.to(feat.device)].cpu().float(), y[keep])
        self._log({"kind": kind, "task": self._round[0], "round": self._round[1], "scope": "global",
                   "projection": self.feddms["feddms_projection"], "n": int(keep.sum()), "label": r["label"],
                   "cost": r["cost"], "gamma_floor": floor, "coverage_fp32": cov, "verify": r["verify"],
                   "spectrum": pj.spectrum(H)})
        return r["delta"] if r["label"] == pj.FEASIBLE else None

    def _correct(self, kind):
        """Correction after a sync: global head (central) now, personalized heads at the next send."""
        if not self.active or self.bank is None or len(self.bank) == 0:
            return
        if self.central:
            d = self._central_delta(self.global_model, kind)
            if d is not None:
                pj.apply_delta(self.global_model.head, d)
        elif self.personal and self.obligations is not None:
            self._personal_pending, _ = self._personal_deltas(self.global_model, kind)

    # ------------------------------------------------------- round hooks
    def _prepare_client(self, client, task, round_in_task, global_round):
        super()._prepare_client(client, task, round_in_task, global_round)
        self._round = (int(task), int(round_in_task))
        if self.feddms["feddms_replay"] == "partitioned" and self.obligations is not None:
            client.replay_weights = st.replay_weights(self.obligations, self.bank.y.numpy(), int(client.id))
        else:
            client.replay_weights = None

    def aggregate_parameters(self):
        super().aggregate_parameters()
        if self._round[1] < self.global_rounds - 1:  # the last round of a task is followed by the boundary
            self._correct("ordinary")

    def send_models(self):
        super().send_models()
        pending, self._personal_pending = self._personal_pending, None
        if pending:
            for client in self.clients:
                d = pending.get(int(client.id))
                if d is not None:
                    pj.apply_delta(client.model.head, d)
            head_bytes = sum(p.numel() * 4 for p in self.global_model.head.parameters())
            self.communication_accountant.record_downlink_bytes(head_bytes * len(pending), events=1)

    # ------------------------------------------------------------ boundary
    def server_boundary_step(self, task):
        if not self.active:
            return super().server_boundary_step(task)
        record = self.consolidate_feddms(task)
        last = task == self.num_tasks - 1
        if not last:
            record["assignment"] = self._assign(task)
        self._round = (int(task), -1)
        if self.central:
            self._correct("boundary")  # kept at the final boundary: it changes the delivered model
        elif self.personal and not last:
            self._correct("boundary")
        return record

    def _eligible_of(self, classes):
        return {int(c): {int(k) for k, info in self.client_info_dict.items() if int(c) in {int(x) for x in info["label"]}}
                for c in classes}

    def consolidate_feddms(self, task):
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
        # freeze the probes of the classes completed now, from the generator after this boundary's training
        order = protocol_arrays(self.args)[0]
        order = order[0] if order.ndim == 2 else order
        new_classes = [int(c) for c in order[task * self.args.cpt:(task + 1) * self.args.cpt]]
        with isolated_rng():
            px, py = fp.freeze_probes(self.global_generator, new_classes, task, int(self.args.seed), self.nz,
                                      self.device, self.per_class)
            uploads = {int(k): m for k, (m, _) in teachers.items()}
            probe_log = self.bank.add(px, py, task, uploads, self._eligible_of(new_classes), self.device,
                                      generator_version=self._generator_version)
        if self.obligations is not None:  # newly frozen probes get no steward until the next assignment
            self.obligations = np.concatenate([self.obligations, np.zeros((self.num_clients, len(py)), bool)], 1)
        use_labels = [y for y in sorted(support) if support[y]]
        cls_log = {"skipped": "no usable labels"}
        transfer_log = {}
        if use_labels and self.samples_per_class > 0:
            rows = {}
            for i, c in enumerate(self.bank.y.tolist()):
                rows.setdefault(int(c), []).append(i)
            x_all, y_all, batches, bank_rows = fc.build_example_set(
                self.global_generator, use_labels, self.samples_per_class, self.nz, self.device, rows, self.bank.x)
            targets = None
            if self.kd_weight > 0:
                targets, transfer_log = self._transfer_targets(teachers, support, x_all, y_all, bank_rows)
            optimizer = optim.SGD(self.global_model.parameters(),
                                  lr=float(getattr(self.args, "classifier_optimizer_lr", 1e-3)),
                                  momentum=float(getattr(self.args, "classifier_optimizer_momentum", 0.9)))
            cls_log = common_consolidation.train_classifier(self.global_model, batches, optimizer, self.classifier_epochs,
                                                            targets=targets, lambda_kd=self.kd_weight)
            cls_log["probe_rows"] = int((bank_rows >= 0).sum())
        self.last_generator_losses = gen_log.get("last")
        return {"generator": gen_log, "classifier": cls_log, "generator_version": self._generator_version,
                "probes": probe_log, "transfer": transfer_log}

    def _transfer_targets(self, teachers, support, x_all, y_all, bank_rows):
        mode = self.feddms["feddms_transfer"]
        uploads_q = lambda: common_consolidation.uniform_teacher_targets(teachers, support, x_all, y_all, self.device)
        if mode == "uploads":
            return uploads_q(), {"source": "uploads"}
        if mode == "probe":
            Tbar, ok = self.bank.barycenter()
            q = fc.probe_targets(teachers, support, x_all, y_all, bank_rows, Tbar, ok, self.device)
            return q, {"source": "probe", "probe_rows_with_target": int(ok[bank_rows[bank_rows >= 0].cpu()].sum())}
        self._round = (self._round[0], -2)
        feat = fc.features(self.global_model, x_all)
        if mode == "projected_global":
            d = self._central_delta(self.global_model, "teacher")
            if d is None:
                return uploads_q(), {"source": "projected_global", "fallback": "uploads (projection not FEASIBLE)"}
            W = pj.head_matrix(self.global_model.head) + d.to(self.device)
            q = fc.head_targets(feat, {0: W}, {0: torch.ones(len(x_all), dtype=torch.bool, device=self.device)},
                                self.device)
            return q, {"source": "projected_global"}
        # steward: shared pre-consolidation backbone, steward heads from the current assignment
        if self.obligations is None:
            return uploads_q(), {"source": "steward", "fallback": "uploads (no assignment yet)"}
        deltas, _ = self._personal_deltas(self.global_model, "teacher")
        W = pj.head_matrix(self.global_model.head)
        heads, rows_of = {}, {}
        y_np = self.bank.y.numpy()
        for k, d in deltas.items():
            classes = set(y_np[self.obligations[k] & self.bank.valid[k].numpy()].tolist())
            heads[k] = W + d.to(self.device)
            rows_of[k] = torch.tensor([int(c) in classes for c in y_all.tolist()], device=self.device)
        q = fc.merge_fallback(fc.head_targets(feat, heads, rows_of, self.device), uploads_q())
        covered = torch.zeros(len(y_all), dtype=torch.bool, device=self.device)
        for r in rows_of.values():
            covered |= r
        return q, {"source": "steward", "stewards": len(heads), "rows_with_steward": int(covered.sum()),
                   "rows_total": int(len(y_all))}

    def _assign(self, task):
        """Assignment over all probes so far, against the consolidated global model."""
        valid = self.bank.valid.numpy()
        mode = self.feddms["feddms_assignment"]
        seed = int(np.random.SeedSequence([int(self.args.seed), 17, int(task)]).generate_state(1)[0])
        if mode == "uniform":
            self.obligations = st.uniform(valid)
            log = st.coverage_log(valid)
        else:
            owner, log = st.random_flow(valid, seed)
            if mode == "conflict":
                feat = self._probe_features(self.global_model)
                H = pj.augment(feat).cpu()
                W = pj.head_matrix(self.global_model.head).cpu()
                G, _ = self._gammas()
                y = self.bank.y

                def cost_fn(k, probes):
                    if not probes:
                        return 0.0, pj.FEASIBLE
                    idx = torch.as_tensor(probes)
                    r = pj.solve_margin(W, H[idx], y[idx], G[k, idx], top_m=self.top_m)
                    return r["cost"], r["label"]

                owner, search = st.conflict_search(valid, owner, cost_fn, max_passes=self.conflict_passes,
                                                   candidate_cap=self.conflict_cap)
                log["conflict"] = search
            self.obligations = st.owner_to_obligations(owner, self.num_clients)
        log["mode"] = mode
        self._log({"kind": "assignment", "task": int(task), **log})
        return log

    def _summary_extra(self):
        if not self.active:
            return {}
        return {"feddms_probe_memory_bytes": self.bank.memory_bytes(), "feddms_probes": len(self.bank),
                "feddms_switches": self.feddms}
