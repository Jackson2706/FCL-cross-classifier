"""FedDMS v2 server (docs/FedDMS_V2_DESIGN.md, docs/FedDMS_V2_MATHEMATICAL_FORMULATION.md).

Built on the common GenReplay framework (round loop, global evaluator, communication accounting, run summary). Every
v2 cell runs this class; cells differ only in the validated switches below.

Round r of task t: clients train [L.*] -> accepted uploads (drop / time / finite params AND finite float buffers) ->
FedAvg [A.1] -> classifier rows per ``v2_aggregation`` [A.2]-[A.5] -> if due, reconstruction on the frozen aggregated
encoder [R.*] (the head is committed only after a successful solve) -> broadcast -> evaluation of the actual global
model. Boundary t: stage candidates [M1.2] -> geometry summaries [G.*] -> assignment [M1.4]-[M1.8] (verified; a failure
raises before any eviction) -> irreversible eviction [M1.3] -> manifest. The server never sees an image or a feature.
"""

import json
import math
import os
import time

import numpy as np
import torch
from flcore.clients.client_feddms_v2 import clientFedDMSv2
from flcore.common.generators import build_generator
from flcore.common.rng import isolated_rng
from flcore.feddms_v2 import assignment as A
from flcore.feddms_v2 import diagnostics as D
from flcore.feddms_v2 import geometry as G
from flcore.feddms_v2 import projection as P
from flcore.feddms_v2 import reconstruction as RC
from flcore.feddms_v2.aggregation import MODES as AGG_MODES, aggregate_rows
from flcore.servers.server_genreplay import GenReplayServer
from torch import optim
from flcore.common.protocol import arrays as protocol_arrays

SWITCHES = {
    "v2_replay_source": ("real", "synthetic", "none"),
    "v2_assignment": A.POLICIES,
    "v2_aggregation": AGG_MODES,
    "v2_loss_mask": ("active", "seen", "all"),
    "v2_freeze_inactive_rows": (False, True),
    "v2_reconstruction": RC.SCHEDULES,
    "v2_rec_weighting": ("class", "sample"),
    "v2_rec_freeze_missing": (False, True),
    "v2_interference": ("pairwise", "dualqp"),
    "v2_solver": ("heuristic", "exact"),
    "v2_consolidation": (False, True),
}
NUMERIC = ("v2_memory_budget", "v2_kd_weight", "v2_kd_temperature", "v2_concentration", "v2_redundancy", "v2_m_min",
           "v2_lambda_I", "v2_alpha", "v2_beta", "v2_rho_r", "v2_rec_iters", "v2_rec_mu", "v2_rec_lr_scale",
           "v2_rec_every")


def check_v2(args):
    """Reject unsupported or inconsistent combinations (Codex R2 #9)."""
    for name, values in SWITCHES.items():
        if getattr(args, name) not in values:
            raise ValueError(f"{name}={getattr(args, name)!r} not in {values}")
    for name in NUMERIC:
        v = float(getattr(args, name))
        if not math.isfinite(v):
            raise ValueError(f"{name} must be finite")
    src = args.v2_replay_source
    real = src == "real"
    if bool(args.generator_replay) != (src == "synthetic"):
        raise ValueError("generator_replay must be true exactly for v2_replay_source=synthetic")
    if not real and (args.v2_assignment != "uniform" or args.v2_aggregation == "steward"
                     or args.v2_reconstruction != "off" or args.v2_freeze_inactive_rows):
        raise ValueError("non-uniform assignment, steward aggregation, reconstruction and row freezing need real memory")
    if not real and args.v2_loss_mask == "active":
        raise ValueError("the active-set mask is defined by real memory; use seen or all with synthetic/no replay")
    if args.v2_consolidation and src != "synthetic":
        raise ValueError("v2_consolidation is a synthetic-control option")
    if real and int(args.v2_memory_budget) < int(args.v2_m_min):
        raise ValueError("memory budget below m_min")
    if int(args.v2_m_min) < 1 or int(args.v2_redundancy) < 1:
        raise ValueError("m_min and redundancy must be >= 1")
    if not 0 < float(args.v2_concentration) <= 1:
        raise ValueError("v2_concentration must lie in (0, 1]")
    if float(args.v2_kd_weight) < 0 or not float(args.v2_kd_temperature) > 0:
        raise ValueError("KD weight must be >= 0 and temperature > 0")
    if float(args.v2_kd_weight) > 0 and src == "none":
        raise ValueError("replay-only KD needs replay")
    if str(getattr(args, "replay_real_synth_ratio", "1:1")) != "1:1" or float(getattr(args, "local_replay_weight",
                                                                                         1.0)) != 1.0:
        raise ValueError("FedDMS v2 uses the 1:1 replay ratio and lambda_r = 1 [L.3]-[L.4]")
    if args.v2_reconstruction != "off":
        if not float(args.v2_rec_mu) > 0 or not 0 < float(args.v2_rec_lr_scale) < 2 or int(args.v2_rec_iters) < 1:
            raise ValueError("reconstruction needs mu > 0, lr_scale in (0, 2), iters >= 1")
        if args.v2_reconstruction == "every_J" and int(args.v2_rec_every) < 1:
            raise ValueError("every_J needs v2_rec_every >= 1")
    if args.v2_assignment == "aggregation" and (float(args.v2_alpha) < 0 or float(args.v2_beta) < 0):
        raise ValueError("aggregation-aware utility needs alpha, beta >= 0")
    if args.v2_interference == "dualqp" and (args.v2_solver != "heuristic"
                                             or args.v2_assignment not in ("conflict", "aggregation")):
        raise ValueError("dualqp interference needs the heuristic solver with conflict or aggregation assignment")
    if float(getattr(args, "consolidation_kd_weight", 0.0)) != 0.0:
        raise ValueError("consolidation_kd_weight must be 0 for FedDMSv2")
    if not bool(getattr(args, "global_eval", True)):
        raise ValueError("FedDMSv2 needs global_eval: true")


class FedDMSv2Server(GenReplayServer):
    client_class = clientFedDMSv2

    def __init__(self, args, times):
        check_v2(args)
        self.v2 = {k: getattr(args, k) for k in (*SWITCHES, *NUMERIC)}
        synthetic = bool(args.generator_replay)
        args.generator_replay = False  # the parent must not build the generator: built RNG-isolated below
        try:
            super().__init__(args, times)
        finally:
            args.generator_replay = synthetic
        self.generator_replay = synthetic
        if synthetic:
            with isolated_rng():  # G00/G10 consume the same global RNG stream as G01/G11
                self.global_generator = build_generator(getattr(args, "gen_type", "advanced"), self.nz,
                                                        self.img_size, args.num_classes, self.device)
            self.optimizer_g = optim.Adam(self.global_generator.parameters(),
                                          lr=float(getattr(args, "generator_optimizer_lr", 2e-4)), betas=(0.5, 0.999))
            if not args.v2_consolidation:
                self.samples_per_class = 0  # GenReplayServer.consolidate then skips classifier consolidation
        self.matrices = {"all": {"pre": [], "post": []}, "seen": {"pre": [], "post": []}}
        self.assignment_log, self.rec_log, self.upload_bytes = [], [], {"assignment": 0, "reconstruction": 0}
        self._where = (0, 0, 0)
        self.rows_log = None

    # ------------------------------------------------------------- helpers
    def _jsonl(self, name, record):
        if self.offlog:
            os.makedirs(self.save_folder, exist_ok=True)
            with open(os.path.join(self.save_folder, name), "a") as handle:
                handle.write(json.dumps(record, default=_jsonable) + "\n")

    def _wandb(self, metrics, step):
        if self.tracker is not None:
            self.tracker.log({k: v for k, v in metrics.items() if isinstance(v, (int, float)) and v is not None
                              and math.isfinite(v)}, step=step)

    def _order(self):
        if not hasattr(self, "_class_order"):
            o = protocol_arrays(self.args)[0]
            self._class_order = o[0] if o.ndim == 2 else o
        return self._class_order

    def _class_sets(self, task):
        """(C_seen^t, C_old^t, C_new^t) from the shared class order (protocol-global)."""
        cpt = self.args.cpt
        seen = [int(c) for c in self._order()[:(task + 1) * cpt]]
        return seen, seen[:task * cpt], seen[task * cpt:]

    def _test_data(self, task):
        return [self.global_eval._task_data(t) for t in range(task + 1)]

    # --------------------------------------------------------------- rounds
    def _prepare_client(self, client, task, round_in_task, global_round):
        super()._prepare_client(client, task, round_in_task, global_round)
        client.round_in_task, client.global_round = int(round_in_task), int(global_round)
        seen, old, _ = self._class_sets(task)
        client.seen_classes, client.old_classes = seen, old
        self._where = (int(task), int(round_in_task), int(global_round))

    def receive_models(self, keep_uploads=True):
        """Accepted set (Codex R2 #5): the framework filters + finite float buffers; weights renormalised over
        the accepted clients with n_k^new = len(train_data) [A.1]; teacher cache restricted to accepted ids."""
        super().receive_models(keep_uploads)
        self.submitted_ids = list(self.uploaded_ids)
        # Stage II cohort [R.2]: every selected client with a finite upload, including memory-only clients that took
        # no local step this round (their retained memory is valid reconstruction data; Codex R4 #4).
        self.rec_ids = [cid for cid, m in zip(self.uploaded_ids, self.uploaded_models)
                        if all(torch.isfinite(t).all() for t in (*m.parameters(), *m.buffers()) if t.is_floating_point())]
        # A client that took no local step (empty shard, Dir 0.1) uploads the unchanged global model: excluded,
        # otherwise its stale historical rows would enter the steward average with weight m (Codex R3 #1).
        keep = [i for i, m in enumerate(self.uploaded_models)
                if all(torch.isfinite(b).all() for b in m.buffers() if b.is_floating_point())
                and self.clients[self.uploaded_ids[i]].log.get("steps", 1) > 0]
        if len(keep) < len(self.uploaded_models):
            print(f"[Aggregation] dropping {len(self.uploaded_models) - len(keep)} upload(s): non-finite buffers "
                  f"or no local update")
            self.uploaded_ids = [self.uploaded_ids[i] for i in keep]
            self.uploaded_models = [self.uploaded_models[i] for i in keep]
            n = [len(self.clients[cid].train_data) for cid in self.uploaded_ids]
            if not sum(n):
                raise RuntimeError("receive_models: no accepted upload with a local update and finite buffers")
            self.uploaded_weights = [v / sum(n) for v in n]
        if keep_uploads:
            accepted = set(self.uploaded_ids)
            self.client_info_dict = {k: v for k, v in self.client_info_dict.items() if k in accepted}

    def aggregate_parameters(self):
        task, r, gr = self._where
        prev_W, prev_b = self.global_model.head.weight.detach().clone(), self.global_model.head.bias.detach().clone()
        super().aggregate_parameters()  # FedAvg [A.1]; replaces self.global_model, so read the head only after it
        head = self.global_model.head
        seen, old, new = self._class_sets(task)
        uploads = [{"id": cid, "W": m.head.weight.detach(), "b": m.head.bias.detach(),
                    "m": self.clients[cid].memory.counts(), "assigned": set(self.clients[cid].retained()),
                    "n_new": self.clients[cid].current_counts()}
                   for cid, m in zip(self.uploaded_ids, self.uploaded_models)]
        self.rows_log = aggregate_rows(head, prev_W, prev_b, uploads, old, new, self.v2["v2_aggregation"])
        self.rec_record = None
        if RC.due(self.v2["v2_reconstruction"], r, self.global_rounds, int(self.v2["v2_rec_every"])):
            self._v2_eval("pre_rec", task, gr)
            self.rec_record = self.reconstruct(task, gr)

    def reconstruct(self, task, global_round):
        """[R.1]-[R.7] on the aggregated encoder (eval mode, its BN buffers), fixed accepted cohort."""
        seen, _, _ = self._class_sets(task)
        head = self.global_model.head
        started = time.perf_counter()
        buffers = [b.detach().clone() for b in self.global_model.base.buffers()]
        params = [p.detach().clone() for p in self.global_model.base.parameters()]
        W0 = torch.cat([head.weight.detach().double().cpu(), head.bias.detach().double().cpu()[:, None]], 1)
        try:  # [R.3] on failure the Stage I head is kept and the round continues (Codex R3 #3)
            terms = [self.clients[cid].reconstruction_term(self.global_model) for cid in self.rec_ids]
            W, log = RC.reconstruct(W0, terms, seen, mu=float(self.v2["v2_rec_mu"]),
                                    iters=int(self.v2["v2_rec_iters"]), lr_scale=float(self.v2["v2_rec_lr_scale"]),
                                    weighting=self.v2["v2_rec_weighting"],
                                    freeze_missing=bool(self.v2["v2_rec_freeze_missing"]))
            if "evaluations" in log:  # simulator payload, fp64 as exchanged; up = client -> server (Codex R5 #5)
                n_stats = sum(len(s) for s in log["client_stats"])
                log["bytes_up"] = len(terms) * log["evaluations"] * (W0.numel() * 8 + 8) + n_stats * 2 * 8
                log["bytes_down"] = len(terms) * log["evaluations"] * W0.numel() * 8
        except Exception as err:  # any client-side failure is recoverable; the encoder check below stays fatal
            terms, W, log = [], None, {"failed": f"{type(err).__name__}: {err}"}
        if W is not None and not torch.isfinite(W.to(head.weight.dtype)).all():
            W, log = None, dict(log, failed="non-finite head after the cast back")
        if W is not None and log.get("descent_violations"):  # [R.6] certified descent or no commit (Codex R4 #5)
            W, log = None, dict(log, failed=f"{log['descent_violations']} descent violation(s)")
        if "failed" in log:
            print(f"[Reconstruction] FAILED at task {task} round {global_round}: {log['failed']}; Stage I head kept")
        if not all(torch.equal(a, b) for a, b in zip(buffers, self.global_model.base.buffers())) or \
                not all(torch.equal(a, b) for a, b in zip(params, self.global_model.base.parameters())):
            raise AssertionError("reconstruction changed the encoder")
        if W is not None:
            with torch.no_grad():  # commit only after a successful solve
                head.weight.copy_(W[:, :-1].to(head.weight))
                head.bias.copy_(W[:, -1].to(head.bias))
        log.pop("client_stats", None)
        if "bytes_up" in log:
            self.upload_bytes["reconstruction"] += log["bytes_up"]
            self.upload_bytes["reconstruction_down"] = self.upload_bytes.get("reconstruction_down", 0) + log["bytes_down"]
        log.update(task=int(task), global_round=int(global_round), seconds=time.perf_counter() - started)
        self.rec_log.append(log)
        self._jsonl("v2_reconstruction.jsonl", log)
        if W is not None:
            self._wandb({"v2_rec/F_first": log["F"][0], "v2_rec/F_last": log["F"][-1],
                         "v2_rec/grad_norm_last": log["grad_norm"][-1], "v2_rec/eta": log["eta"],
                         "v2_rec/seconds": log["seconds"], "v2_rec/descent_violations": log["descent_violations"],
                         "v2_rec/missing_classes": len(log["missing"])}, global_round)
        return log

    def train(self):
        super().train()
        bad = [r for r in self.rec_log if "failed" in r or "skipped" in r]
        if bad:  # the intervention did not run as scheduled: the run must not count as COMPLETED (Codex R5 #1)
            raise RuntimeError(f"{len(bad)} scheduled reconstruction(s) failed or were skipped, first at task "
                               f"{bad[0].get('task')} round {bad[0].get('global_round')}: "
                               f"{bad[0].get('failed') or bad[0].get('skipped')}")

    # ----------------------------------------------------------- evaluation
    def _v2_eval(self, phase, task, global_round):
        seen, old, _ = self._class_sets(task)
        rec = D.eval_metrics(self.global_model, self._test_data(task), seen, old, self.device)
        rec.update(phase=phase, task=int(task), global_round=int(global_round))
        if phase in ("pre", "post"):
            for kind in ("all", "seen"):
                M = self.matrices[kind][phase]
                M.append(rec[f"task_acc_{kind}"])
                rec[f"AA_{kind}"] = D.average_accuracy(M[-1])
                rec[f"forgetting_{kind}"] = D.forgetting(M)
        self._jsonl("v2_global_eval.jsonl", rec)
        keys = ("acc_all_pooled", "acc_seen_pooled", "old_acc", "new_acc", "H", "old_to_new", "AA_all", "AA_seen",
                "forgetting_all", "forgetting_seen")
        self._wandb({f"v2_{phase}/{k}": rec.get(k) for k in keys}, global_round)
        return rec

    def _global_eval(self, phase, task, global_round):
        super()._global_eval(phase, task, global_round)  # common evaluator: all-output and seen-masked accuracy
        rec = self._v2_eval(phase, task, global_round)
        if phase == "round":
            self._jsonl("v2_rounds.jsonl", {"task": task, "global_round": global_round,
                                            "submitted": [int(i) for i in getattr(self, "submitted_ids", [])],
                                            "accepted": [int(i) for i in self.uploaded_ids],
                                            "rows": self.rows_log, "clients": {int(c.id): c.log
                                                                               for c in self.selected_clients}})
        return rec

    def eval(self, task, glob_iter, flag):
        with isolated_rng():  # legacy client-replica scoring must not consume training RNG (Codex R2 #7)
            return super().eval(task, glob_iter, flag)

    def eval_task(self, task, glob_iter, flag):
        with isolated_rng():
            return super().eval_task(task, glob_iter, flag)

    # ------------------------------------------------------------- boundary
    def server_boundary_step(self, task):
        rec = {}
        if self.generator_replay:
            with isolated_rng():
                rec.update(self.consolidate(task))
        if self.v2["v2_replay_source"] == "real":
            with isolated_rng():
                rec["memory"] = self.update_memory(task)
        return rec

    def update_memory(self, task):
        if task == self.num_tasks - 1:
            return {"skipped": "final task: no later task replays this memory"}
        started = time.perf_counter()
        for c in self.clients:
            c.stage_candidates(task)
        seen, _, _ = self._class_sets(task)  # C_old of task t+1
        avail = {int(c.id): c.memory.availability() for c in self.clients}
        policy = self.v2["v2_assignment"]
        U, penalty, geo_log = None, None, {}
        if policy in ("conflict", "aggregation"):
            U, penalty, geo_log = self._geometry(seen, policy)
        try:
            res = A.solve(policy, avail, seen, {int(c.id): int(self.v2["v2_memory_budget"]) for c in self.clients},
                          q=int(self.v2["v2_redundancy"]), m_min=int(self.v2["v2_m_min"]),
                          fraction=float(self.v2["v2_concentration"]), U=U, penalty=penalty,
                          seed=int(self.args.seed), boundary=int(task), solver=self.v2["v2_solver"])
        except A.AssignmentError:
            for c in self.clients:
                c.memory.discard_pool()  # nothing committed; the run stops here
            raise
        try:  # every client's plan is validated before the first irreversible commit (Codex R3 #4)
            for c in self.clients:
                c.memory.check(res["alloc"][int(c.id)], task)
        except Exception:
            for c in self.clients:
                c.memory.discard_pool()
            raise
        for c in self.clients:  # commit irreversible eviction [M1.3]
            c.memory.apply(res["alloc"][int(c.id)], task)
        acct = [c.memory.accounting() for c in self.clients]
        fed = {}
        for a in acct:
            for cl, m in a["per_class"].items():
                fed[cl] = fed.get(cl, 0) + m
        rp = res["report"]
        rec = {"boundary": int(task), "assign": res["assign"], "alloc": res["alloc"], "report": rp,
               "geometry": geo_log, "occupied": [a["occupied"] for a in acct],
               "federation_per_class": fed, "evicted_total": sum(a["evicted_total"] for a in acct),
               "permanently_unavailable": [c for c in seen if fed.get(c, 0) == 0],
               "concentration_chi": (len(seen) / max(rp["caps"].values())) if policy != "uniform" else 1.0,
               "seconds": time.perf_counter() - started}
        self.assignment_log.append(rec)
        self._jsonl("v2_memory.jsonl", rec)
        self._jsonl("v2_memory_manifest.jsonl", {"boundary": int(task), "clients": {
            int(c.id): c.memory.manifest_records() for c in self.clients}})
        self._wandb({"v2_memory/zeta": rp["zeta"], "v2_memory/D": rp["D"],
                     "v2_memory/uncovered": len(rp["uncovered_classes"]),
                     "v2_memory/below_redundancy": len(rp["below_redundancy"]),
                     "v2_memory/min_stewards": min(rp["stewards_per_class"].values()) if seen else 0,
                     "v2_memory/occupied_mean": float(np.mean(rec["occupied"])),
                     "v2_memory/evicted_total": rec["evicted_total"],
                     "v2_memory/solver_seconds": rp["runtime_s"],
                     "v2_memory/objective_J": rp.get("objective_J"),
                     "v2_memory/accepted_moves": rp.get("accepted_moves")}, (task + 1) * self.global_rounds - 1)
        return {"status": rp["status"], "zeta": rp["zeta"], "D": rp["D"], "seconds": rec["seconds"]}

    def _geometry(self, seen, policy):
        """Client summaries on the frozen global model [G.*]; utility U and interference penalty for Phase II."""
        with_grads = policy == "aggregation"
        dual = self.v2["v2_interference"] == "dualqp"
        summ = {int(c.id): c.geometry_summary(self.global_model, seen, with_grads, float(self.v2["v2_rho_r"]), dual)
                for c in self.clients}
        lam = float(self.v2["v2_lambda_I"])
        log = {"undefined_cosines": sum(len(s["undefined"]) for s in summ.values())}
        if policy == "conflict":
            U = {k: dict(s["Q"]) for k, s in summ.items()}
        else:
            align, missing = G.loo_alignment({k: s["grads"] for k, s in summ.items()})
            a, b = float(self.v2["v2_alpha"]), float(self.v2["v2_beta"])
            U = {k: {c: a * s["Q"][c] + b * (align[k].get(c) or 0.0) for c in s["Q"]} for k, s in summ.items()}
            log["undefined_alignment"] = sum(v is None for d in align.values() for v in d.values())
            log["missing_reference"] = {k: v for k, v in missing.items() if v}
        if self.v2["v2_interference"] == "pairwise":
            penalty = A.pairwise_penalty({k: s["I"] for k, s in summ.items()}, lam)
        else:
            def penalty(k, S, _s=summ):
                cs = _s[k]["gram_classes"]
                idx = [cs.index(c) for c in sorted(S)]
                out = P.loss_qp(_s[k]["gram"].numpy()[np.ix_(idx, idx)], np.array([_s[k]["r"][c] for c in sorted(S)]))
                if out["status"] == P.NUMERICAL_FAILURE:  # not a certified infeasibility: fail loudly (R3 #6)
                    raise A.AssignmentError(f"client {k}: dual-QP cost of {sorted(S)} failed numerically")
                return lam * (out["cost"] if out["status"] == P.FEASIBLE else math.inf)
        # bytes of the fields each summary actually carries (fp64 as computed): n, Q, cosines and I; grads; Gram + r
        nbytes = 0
        for s in summ.values():
            nc = len(s["n"])
            nbytes += 8 * (2 * nc + 2 * (nc * (nc - 1) // 2))
            nbytes += sum(8 * g.numel() for g, _ in s["grads"].values())
            if s["gram"] is not None:
                nbytes += 8 * (s["gram"].numel() + len(s["r"]))
        self.upload_bytes["assignment"] += nbytes
        log["upload_bytes"] = nbytes
        return U, penalty, log

    # ------------------------------------------------------------- summary
    def _summary_extra(self):
        exemplar = sum(c.memory.accounting()["bytes_as_stored"] for c in self.clients)
        model_bytes = sum(p.numel() * p.element_size() for p in self.global_model.parameters()) + \
            sum(b.numel() * b.element_size() for b in self.global_model.buffers())
        teachers = model_bytes * self.num_clients if float(self.v2["v2_kd_weight"]) > 0 else 0
        gen = sum(p.numel() * p.element_size() for p in self.global_generator.parameters()) \
            if self.global_generator is not None else 0
        out = {"v2_switches": self.v2, "historical_exemplar_bytes_as_stored": exemplar,
               "historical_teacher_bytes": teachers, "generator_bytes": gen,
               "v2_extra_upload_bytes": self.upload_bytes,
               "assignment_solver_seconds": [r["report"]["runtime_s"] for r in self.assignment_log],
               "reconstruction_seconds": [r.get("seconds") for r in self.rec_log],
               "total_auxiliary_bytes": exemplar + teachers + gen}
        for kind in ("all", "seen"):
            M = self.matrices[kind]["post"]
            if M:
                out[f"final_AA_{kind}"] = D.average_accuracy(M[-1])
                out[f"final_forgetting_{kind}"] = D.forgetting(M)
        return out

    def _dump_extra(self):
        """Snapshots record memory counts only: raw exemplars never leave the client objects."""
        return {"v2_memory_counts": {int(c.id): c.memory.counts() for c in self.clients}}


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (set, tuple)):
        return sorted(o) if isinstance(o, set) else list(o)
    if torch.is_tensor(o):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return str(o)
    return str(o)
