"""FedDMS v2 server: Federated Distributed Memory Stewardship (docs/FedDMS_V2_DESIGN.md).

Built on the common GenReplay framework (round loop, global evaluator, communication accounting, run summary),
which is the clean infrastructure behind A01/B01/B03 -- not FedRUA, not FedDMS v1. Every v2 cell (E00-E11,
V2-A*, V2-B*) runs this one class; the cells differ only in the switches below, so the controls share the
same loop, evaluation and aggregation code with the proposed method.

  v2_replay_source      real | synthetic | none   (synthetic: E00/E10 diagnostic controls only)
  v2_assignment         U | R | O                 (real replay; U = every eligible class)
  v2_aggregation        T0 | T1                   (FedAvg | steward-gated classifier rows)
  v2_kd_weight          0 | >0                    (replay-only KD against the frozen task-completion teacher)
  v2_mask_absent, v2_freeze_absent_rows, v2_projection, v2_weight_align, v2_cosine_classifier

Boundary t (after the last round of task t): synthetic cells train the generator (server classifier
consolidation off unless v2_consolidation); real cells offer task t's training rows to each client's
private memory, solve the stewardship assignment and apply it (irreversible eviction); WA, if on, rescales
the current rows. Nothing at the server ever sees an image or a feature.
"""

import copy
import json
import os
import time

import numpy as np
import torch
from flcore.clients.client_feddms_v2 import clientFedDMSv2
from flcore.common.generators import build_generator
from flcore.common.rng import isolated_rng
from flcore.feddms_v2 import assignment as A
from flcore.feddms_v2 import diagnostics as D
from flcore.feddms_v2.aggregation import steward_gated_head
from flcore.feddms_v2.losses import CosineLinear, weight_align
from flcore.servers.server_genreplay import GenReplayServer
from torch import optim

SWITCHES = {
    "v2_replay_source": ("real", "synthetic", "none"),
    "v2_assignment": ("U", "R", "O"),
    "v2_aggregation": ("T0", "T1"),
    "v2_mask_absent": (False, True),
    "v2_freeze_absent_rows": (False, True),
    "v2_projection": (False, True),
    "v2_weight_align": (False, True),
    "v2_cosine_classifier": (False, True),
    "v2_consolidation": (False, True),
}
NUMERIC = ("v2_memory_budget", "v2_kd_weight", "v2_concentration", "v2_redundancy", "v2_m_min")


def check_v2(args):
    for name, values in SWITCHES.items():
        if getattr(args, name) not in values:
            raise ValueError(f"{name}={getattr(args, name)!r} not in {values}")
    real = args.v2_replay_source == "real"
    if bool(args.generator_replay) != (args.v2_replay_source == "synthetic"):
        raise ValueError("generator_replay must be true exactly for v2_replay_source=synthetic")
    if not real and (args.v2_assignment != "U" or args.v2_aggregation != "T0" or args.v2_mask_absent
                     or args.v2_freeze_absent_rows or args.v2_projection):
        raise ValueError("assignment R/O, T1, masking, freezing and projection need real replay")
    if args.v2_consolidation and args.v2_replay_source != "synthetic":
        raise ValueError("v2_consolidation is a synthetic-control option")
    if args.v2_projection and args.v2_cosine_classifier:
        raise ValueError("the restricted projection needs a linear head")
    if real and int(args.v2_memory_budget) < int(args.v2_m_min):
        raise ValueError("memory budget below m_min")
    if float(getattr(args, "consolidation_kd_weight", 0.0)) != 0.0:
        raise ValueError("consolidation_kd_weight must be 0 for FedDMSv2 (no server-side KD)")
    if not bool(getattr(args, "global_eval", True)):
        raise ValueError("FedDMSv2 needs global_eval: true")


class FedDMSv2Server(GenReplayServer):
    client_class = clientFedDMSv2

    def __init__(self, args, times):
        check_v2(args)
        self.v2 = {k: getattr(args, k) for k in (*SWITCHES, *NUMERIC)}
        if args.v2_cosine_classifier:
            head = args.model.head
            args.model.head = CosineLinear(head.in_features, head.out_features)
        synthetic = bool(args.generator_replay)
        args.generator_replay = False  # the parent must not build the generator: we build it RNG-isolated
        try:
            super().__init__(args, times)
        finally:
            args.generator_replay = synthetic
        self.generator_replay = synthetic
        if synthetic:
            # Isolated: E00/E10 consume the same global RNG stream as E01/E11 (same task-0 trajectory).
            with isolated_rng():
                self.global_generator = build_generator(getattr(args, "gen_type", "advanced"), self.nz,
                                                        self.img_size, args.num_classes, self.device)
            self.optimizer_g = optim.Adam(self.global_generator.parameters(),
                                          lr=float(getattr(args, "generator_optimizer_lr", 2e-4)), betas=(0.5, 0.999))
            if not args.v2_consolidation:
                self.samples_per_class = 0  # GenReplayServer.consolidate then skips classifier consolidation
        self.local_eval_clients = getattr(args, "v2_local_eval_clients", "all")
        self.local_eval_per_class = int(getattr(args, "v2_local_eval_per_class", 200))
        for c in self.clients:
            if self.local_eval_clients == "all" or int(c.id) in set(self.local_eval_clients):
                c.eval_fn = self._local_eval
        self.assignment_log, self.round_log = [], []
        self.summary_floats = 0
        self.steward_log = None

    # ------------------------------------------------------------- logging
    def _jsonl(self, name, record):
        if self.offlog:
            os.makedirs(self.save_folder, exist_ok=True)
            with open(os.path.join(self.save_folder, name), "a") as handle:
                handle.write(json.dumps(record, default=_jsonable) + "\n")

    def _wandb(self, metrics, step):
        if self.tracker is not None:
            self.tracker.log({k: v for k, v in metrics.items() if isinstance(v, (int, float)) and v is not None},
                             step=step)

    def _class_sets(self, task):
        cpt = self.args.cpt
        order = self._order()
        seen = [int(c) for c in order[:(task + 1) * cpt]]
        return seen, seen[:task * cpt], seen[task * cpt:]

    def _order(self):
        if not hasattr(self, "_class_order"):
            o = np.load(self.args.class_order_path, allow_pickle=False)
            self._class_order = o[0] if o.ndim == 2 else o
        return self._class_order

    def _test_data(self, task, per_class=None):
        out = []
        for t in range(task + 1):
            x, y = self.global_eval._task_data(t)
            if per_class:
                idx = torch.cat([(y == c).nonzero().view(-1)[:per_class] for c in torch.unique(y)])
                x, y = x[idx], y[idx]
            out.append((x, y))
        return out

    # --------------------------------------------------------------- rounds
    def _prepare_client(self, client, task, round_in_task, global_round):
        super()._prepare_client(client, task, round_in_task, global_round)
        client.round_in_task, client.global_round = int(round_in_task), int(global_round)

    def _local_eval(self, client, model, tag):
        task = client.current_task
        seen, old, new = self._class_sets(task)
        rec = D.eval_metrics(model, self._test_data(task, self.local_eval_per_class), seen, old, new, self.device)
        rec.update(client=int(client.id), tag=tag, task=int(task), round_in_task=client.round_in_task,
                   global_round=client.global_round, scope="local")
        self._jsonl("v2_local_eval.jsonl", rec)
        return rec

    def aggregate_parameters(self):
        prev_W = self.global_model.head.weight.detach().clone()
        prev_b = self.global_model.head.bias.detach().clone() if self.global_model.head.bias is not None else None
        super().aggregate_parameters()  # T0: FedAvg of every parameter and float buffer
        self.steward_log = None
        if self.v2["v2_aggregation"] == "T1":
            task = self.clients[0].current_task
            _, hist, cur = self._class_sets(task)
            uploads = []
            for cid, model in zip(self.uploaded_ids, self.uploaded_models):
                client = self.clients[cid]
                uploads.append({"id": cid, "W": model.head.weight.detach(),
                                "b": model.head.bias.detach() if model.head.bias is not None else None,
                                "retained": {c: m for c, m in client.memory.counts().items() if c in set(hist)},
                                "current": client.current_counts()})
            self.steward_log = steward_gated_head(self.global_model.head, prev_W, prev_b, uploads, hist, cur)

    def _global_eval(self, phase, task, global_round):
        super()._global_eval(phase, task, global_round)
        seen, old, new = self._class_sets(task)
        rec = D.eval_metrics(self.global_model, self._test_data(task), seen, old, new, self.device)
        rec.update(phase=phase, task=int(task), global_round=int(global_round), scope="global")
        metrics = {f"v2_global_{phase}/{k}": rec[k] for k in ("acc_seen", "acc_all_outputs", "old_acc", "new_acc",
                                                             "old_only_acc", "old_to_new", "new_to_old")}
        metrics.update({f"v2_global_{phase}/class_{c}": a for c, a in rec["per_class"].items()})
        if phase == "round":
            rec["clients"] = self._round_client_record(task)
            metrics.update(self._round_metrics(rec["clients"]))
        else:  # boundary: calibration split, the selection signal for Stage 2 (never the test split)
            from flcore.common import diagnostics as common_diag
            xc, yc = common_diag.load_rows(self.args.data_dir, seen, common_diag.CALIB_ROWS)
            cal = D.eval_metrics(self.global_model, [(xc, yc)], seen, old, new, self.device)
            rec["calibration"] = cal
            metrics.update({f"v2_calib_{phase}/{k}": cal[k] for k in ("acc_seen", "acc_all_outputs", "old_acc",
                                                                    "new_acc", "old_to_new")})
        self._jsonl("v2_global_eval.jsonl", rec)
        self._wandb(metrics, global_round)

    def _round_client_record(self, task):
        """Accepted uploads' local logs and the post-aggregation retention on each client's exemplars."""
        out = {"accepted": [int(i) for i in self.uploaded_ids], "steward_rows": self.steward_log, "per_client": {}}
        for cid in self.uploaded_ids:
            c = self.clients[cid]
            log = dict(c.log)
            log["global_retention"] = c.retention(self.global_model) if c.memory.occupied() else None
            out["per_client"][int(cid)] = log
        return out

    @staticmethod
    def _round_metrics(rec):
        m = {}
        loc = {"n": 0, "correct": 0}
        glo = {"n": 0, "correct": 0, "certified": 0, "margin_sum": 0.0, "kl_sum": 0.0, "kl_n": 0}
        loc_margin = 0.0
        for log in rec["per_client"].values():
            for scope, acc in (("local_retention", loc), ("global_retention", glo)):
                for c, v in (log.get(scope) or {}).items():
                    acc["n"] += v["n"]
                    acc["correct"] += v["correct"]
                    if scope == "global_retention":
                        glo["certified"] += v["certified"]
                        glo["margin_sum"] += v["margin_sum"]
                        if v["kl_sum"] is not None:
                            glo["kl_sum"] += v["kl_sum"]
                            glo["kl_n"] += v["n"]
                    else:
                        loc_margin += v["margin_sum"]
        if loc["n"]:
            m["v2_retention/local_pre_upload"] = loc["correct"] / loc["n"]
            m["v2_retention/local_margin_mean"] = loc_margin / loc["n"]
        if glo["n"]:
            m["v2_retention/global_post_aggregation"] = glo["correct"] / glo["n"]
            m["v2_retention/global_certificate_rate"] = glo["certified"] / glo["n"]
            m["v2_retention/global_margin_mean"] = glo["margin_sum"] / glo["n"]
            m["v2_retention/violation_rate"] = 1 - glo["certified"] / glo["n"]
            if glo["kl_n"]:
                m["v2_retention/global_kl_to_teacher_mean"] = glo["kl_sum"] / glo["kl_n"]
        if loc["n"] and glo["n"]:
            m["v2_retention/aggregation_damage"] = loc["correct"] / loc["n"] - glo["correct"] / glo["n"]
        proj = [log["projection"] for log in rec["per_client"].values() if log.get("projection")]
        if proj:
            m["v2_projection/feasible_rate"] = float(np.mean([p["status"] == "FEASIBLE" for p in proj]))
            costs = [p["cost"] for p in proj if p.get("cost") is not None]
            if costs:
                m["v2_projection/cost_mean"] = float(np.mean(costs))
        rows = rec.get("steward_rows") or {}
        if rows:
            m["v2_aggregation/fallback_rows"] = sum(1 for r in rows.values() if r.get("fallback"))
            hist = [r["eligible"] for r in rows.values() if r["kind"] == "historical"]
            if hist:
                m["v2_aggregation/min_stewards_participating"] = min(hist)
        for name in ("new_ce", "replay_ce", "kd"):
            vals = [log["loss_terms_mean"][name] for log in rec["per_client"].values() if log.get("loss_terms_mean")]
            if vals:
                m[f"v2_loss/{name}"] = float(np.mean(vals))
        for block in ("backbone", "historical_rows", "current_rows", "absent_rows"):
            vals = [log["update_norms"][block] for log in rec["per_client"].values()
                    if log.get("update_norms") and log["update_norms"].get(block) is not None]
            if vals:
                m[f"v2_update_norm/{block}"] = float(np.mean(vals))
        return m

    # ------------------------------------------------------------- boundary
    def server_boundary_step(self, task):
        rec = {}
        if self.generator_replay:
            with isolated_rng():  # generator training must not shift the clients' RNG stream
                rec.update(self.consolidate(task))
        if self.v2["v2_replay_source"] == "real":
            rec["memory"] = self.update_memory(task)
        if self.v2["v2_weight_align"] and task > 0:
            _, old, new = self._class_sets(task)
            rec["weight_align_gamma"] = weight_align(self.global_model.head, old, new)
        return rec

    def update_memory(self, task):
        if task == self.num_tasks - 1:
            for c in self.clients:
                c.memory.discard_pool()
            return {"skipped": "final task: no later task replays this memory"}
        started = time.perf_counter()
        for c in self.clients:
            c.memory.offer(task, c.train_data.X, c.train_data.Y)
        avail = {int(c.id): c.memory.availability() for c in self.clients}
        seen, _, _ = self._class_sets(task)
        unary = pair = None
        summary = None
        if self.v2["v2_assignment"] == "O":
            unary, pair, summary = {}, {}, {"n_problems": 0, "infeasible": 0, "client_seconds": []}
            per = int(getattr(self.args, "v2_summary_exemplars_per_class", 10))
            for c in self.clients:
                u, p, st = c.conflict_summary(self.global_model, seen, per,
                                              float(getattr(self.args, "v2_infeasible_cost", 1e3)))
                unary[int(c.id)], pair[int(c.id)] = u, p
                summary["n_problems"] += st["n_problems"]
                summary["infeasible"] += st.get("infeasible", 0)
                summary["client_seconds"].append(st.get("seconds", 0.0))
                self.summary_floats += len(u) + len(p)
            summary["uplink_floats"] = sum(len(unary[k]) + len(pair[k]) for k in unary)
        res = A.solve(self.v2["v2_assignment"], avail, float(self.v2["v2_concentration"]), int(self.v2["v2_redundancy"]),
                      int(self.v2["v2_m_min"]), {int(c.id): int(self.v2["v2_memory_budget"]) for c in self.clients},
                      unary, pair, seed=int(self.args.seed), boundary=task,
                      solver=str(getattr(self.args, "v2_solver", "exact")),
                      compare_exact=bool(getattr(self.args, "v2_compare_exact", False)))
        prev = self.assignment_log[-1]["assign"] if self.assignment_log else {}
        evicted = {}
        for c in self.clients:
            r = c.memory.apply(res["alloc"][int(c.id)])
            evicted[int(c.id)] = r["evicted"]
        acct = [c.memory.accounting() for c in self.clients]
        fed_per_class = {}
        for a in acct:
            for cl, m in a["per_class"].items():
                fed_per_class[cl] = fed_per_class.get(cl, 0) + m
        n_elig = {k: sum(1 for n in v.values() if n >= int(self.v2["v2_m_min"])) for k, v in avail.items()}
        rec = {"boundary": int(task), "assign": res["assign"], "alloc": res["alloc"], "report": res["report"],
               "conflict_summary": summary, "evicted": evicted,
               "changes": {k: sorted(set(v) ^ set(prev.get(k, []))) for k, v in res["assign"].items()} if prev else None,
               "occupied": [a["occupied"] for a in acct], "unused": [a["unused"] for a in acct],
               "unique_exemplars": sum(a["unique_exemplars"] for a in acct),
               "federation_per_class": fed_per_class, "bytes_as_stored": sum(a["bytes_as_stored"] for a in acct),
               "concentration_factor": float(np.mean([n_elig[k] / max(1, len(v)) for k, v in res["assign"].items()])),
               "seconds": time.perf_counter() - started}
        self.assignment_log.append(rec)
        self._jsonl("v2_memory.jsonl", rec)
        rp = res["report"]
        self._wandb({"v2_memory/coverage": rp["phase1_values"]["coverage"],
                     "v2_memory/redundancy_value": rp["phase1_values"]["redundancy"],
                     "v2_memory/uncovered_classes": len(rp["uncovered_classes"]),
                     "v2_memory/below_redundancy": len(rp["below_redundancy"]),
                     "v2_memory/redundancy_feasible": int(rp["redundancy_feasible"]),
                     "v2_memory/min_stewards": min(rp["stewards_per_class"].values()),
                     "v2_memory/occupied_mean": float(np.mean(rec["occupied"])),
                     "v2_memory/unique_exemplars": rec["unique_exemplars"],
                     "v2_memory/concentration_factor": rec["concentration_factor"],
                     "v2_memory/evicted": sum(sum(v.values()) for v in evicted.values()),
                     "v2_memory/solver_seconds": rp["runtime_s"],
                     "v2_memory/phase2_cost": rp.get("phase2_cost") or 0.0},
                    (task + 1) * self.global_rounds - 1)
        return {k: rec[k] for k in ("occupied", "unique_exemplars", "concentration_factor", "seconds")} | {
            "status": rp["status"], "redundancy_feasible": rp["redundancy_feasible"]}

    # ------------------------------------------------------------- summary
    def _summary_extra(self):
        model_bytes = sum(p.numel() * p.element_size() for p in self.global_model.parameters()) + \
            sum(b.numel() * b.element_size() for b in self.global_model.buffers())
        exemplar = sum(c.memory.accounting()["bytes_as_stored"] for c in self.clients)
        teachers = model_bytes * self.num_clients if float(self.v2["v2_kd_weight"]) > 0 else 0
        out = {"v2_switches": self.v2, "historical_exemplar_bytes_as_stored": exemplar,
               "historical_exemplar_bytes_uint8_equivalent": sum(c.memory.occupied() for c in self.clients) *
               int(np.prod(self.global_eval._task_data(0)[0].shape[1:])),
               "historical_teacher_bytes": teachers,
               "assignment_summary_uplink_floats": self.summary_floats,
               "assignment_solver_seconds": [r["report"]["runtime_s"] for r in self.assignment_log]}
        gen = sum(p.numel() * p.element_size() for p in self.global_generator.parameters()) \
            if self.global_generator is not None else 0
        out["total_auxiliary_bytes"] = exemplar + teachers + gen
        return out

    def _dump_extra(self):
        """Snapshots record memory counts only: raw exemplars never leave the client objects."""
        return {"v2_memory_counts": {int(c.id): c.memory.counts() for c in self.clients}}


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, set):
        return sorted(o)
    if torch.is_tensor(o):
        return o.tolist()
    return str(o)
