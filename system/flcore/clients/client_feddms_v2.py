"""FedDMS v2 client (docs/FedDMS_V2_DESIGN.md): private real-exemplar memory [M1.1]-[M1.3], per-batch balanced replay
[L.4], support-set CE [L.1]-[L.3], optional replay-only KD [L.5] and strict row freezing [L.6]; client-side geometry
summaries [G.*] and reconstruction terms [R.*] (only aggregates leave the client).

Never reads a past task's training data: ``load_train_data`` refuses any task but the current one; historical
replay comes only from ``self.memory``. The server sets ``seen_classes`` / ``old_classes`` (protocol-global, from the
shared class order) and ``assigned`` before each round.
"""

import statistics
import time

import numpy as np
import torch
from flcore.clients.client_genreplay import clientGenReplay
from flcore.common.replay import synthesize
from flcore.common.rng import isolated_rng, preserved_module_mode
from flcore.feddms_v2 import diagnostics as D
from flcore.feddms_v2 import geometry as G
from flcore.feddms_v2.losses import RowFreezer, combine, loss_terms
from flcore.feddms_v2.memory import ExemplarMemory, ResurrectionError
from flcore.feddms_v2.reconstruction import ClientTerm
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from utils.data_utils import PROTOCOL_DATASETS


class clientFedDMSv2(clientGenReplay):
    def __init__(self, args, id, train_data, **kwargs):
        super().__init__(args, id, train_data, **kwargs)
        self.replay_source = str(args.v2_replay_source)
        self.loss_mask = str(args.v2_loss_mask)
        self.kd_weight = float(args.v2_kd_weight)
        self.kd_T = float(args.v2_kd_temperature)
        self.freeze_inactive = bool(args.v2_freeze_inactive_rows)
        capacity = int(args.v2_memory_budget) if self.replay_source == "real" else 0
        self.memory = ExemplarMemory(capacity, id, int(getattr(args, "seed", 0)))
        self.train_tf, self.test_tf = PROTOCOL_DATASETS[args.dataset]["transforms"][:2]
        self.partition_path = getattr(args, "partition_path", None)
        self.seen_classes, self.old_classes, self.assigned = [], [], set()
        self.round_in_task, self.global_round = 0, 0
        self.teacher = None
        self.syn_cursor = 0  # synthetic label rotation, persists across the rounds of a task (Codex R4 #3)
        self.log = {}

    # --------------------------------------------------------------- data guard
    def load_train_data(self, task, batch_size=None):
        if int(task) != int(self.current_task):
            raise ResurrectionError(f"client {self.id}: training data of task {task} requested during task "
                                    f"{self.current_task}; historical data is only available from the private memory")
        if len(self.train_data) == 0:  # empty shard (e.g. Dir 0.1): no shuffled sampler over nothing (Codex R3 #1)
            return DataLoader(self.train_data, batch_size=batch_size or self.batch_size, shuffle=False)
        return super().load_train_data(task, batch_size)

    def next_task(self, train, label_info=None, if_label=True):
        super().next_task(train, label_info, if_label)
        # KD teacher [L.5]: the inherited completion snapshot (= the received global model), frozen.
        self.teacher = None
        self.syn_cursor = 0
        if self.kd_weight > 0 and self.last_copy is not None:
            self.teacher = self.last_copy.eval()
            for p in self.teacher.parameters():
                p.requires_grad_(False)

    # ------------------------------------------------------------- class sets
    def current_counts(self):
        y = torch.as_tensor(self.train_data.Y).long().view(-1)
        return {int(c): int((y == c).sum()) for c in torch.unique(y).tolist()}

    def retained(self):
        """Historical classes with retained exemplars (= S_k after the committed assignment)."""
        old = set(self.old_classes)
        return [c for c in self.memory.classes() if c in old]

    def active(self):
        """[L.1] A_k = retained historical classes U current classes with data."""
        return sorted(set(self.retained()) | {c for c, n in self.current_counts().items() if n > 0})

    def support(self):
        """[L.1] CE support: A_k (active), C_seen (seen) or None (all rows, legacy parity)."""
        if self.loss_mask == "all":
            return None
        if self.loss_mask == "seen":
            return sorted(self.seen_classes)
        return self.active()

    def row_ids(self):
        """Global row ids (index into <class>.npy) of the current training rows, from train_assign [M1.1]."""
        if not self.partition_path:
            raise AssertionError("partition_path (train_assign.npy) is required for the memory manifest")
        assign = np.load(self.partition_path, allow_pickle=False)
        y = torch.as_tensor(self.train_data.Y).long().view(-1).numpy()
        ids = np.empty(len(y), dtype=np.int64)
        shard = int(self.id) % int(self.args.num_clients)
        for c in dict.fromkeys(y.tolist()):  # classes in their (contiguous) order of appearance
            pos = np.flatnonzero(y == c)
            rows = np.flatnonzero(assign[int(c)] == shard)
            if len(rows) != len(pos) or not np.array_equal(pos, np.arange(pos[0], pos[0] + len(pos))):
                raise AssertionError(f"client {self.id} class {c}: training rows do not match train_assign")
            ids[pos] = rows
        return ids

    def stage_candidates(self, task):
        """[M1.2] Offer the closing task's training rows (with global row ids) to the private memory."""
        if int(task) != int(self.current_task):
            raise ResurrectionError(f"client {self.id}: staging task {task} during task {self.current_task}")
        self.memory.offer(task, self.train_data.X, self.train_data.Y, self.row_ids())

    # -------------------------------------------------------------- features
    @torch.no_grad()
    def _features(self, model, rows, batch=256):
        """Augmented features hb = [h; 1] of raw rows under the deterministic test transform, frozen encoder in
        eval mode, isolated RNG (no training state touched) [R.1]."""
        x = torch.stack([self.test_tf(r) for r in rows])
        with isolated_rng(), preserved_module_mode(model):
            model.eval()
            h = torch.cat([model.base(x[s:s + batch].to(self.device).float()).double().cpu()
                           for s in range(0, len(x), batch)])
        return torch.cat([h, torch.ones(len(h), 1, dtype=torch.float64)], 1)

    def _candidate_rows(self):
        """{c: rows} of P_k,c [M1.2]: staged candidates for exposed classes, retained memory otherwise."""
        out = {c: self.memory.x[c] for c in self.memory.classes()}
        if self.memory.pool is not None:
            out.update({c: rows for c, (rows, _) in self.memory.pool[1].items()})
        return out

    def geometry_summary(self, model, seen, with_grads=False, rho_r=0.1, dual=False):
        """[G.1]-[G.5] on the frozen global model over the candidate rows. Uploads (counted by the server): n, Q, the
        cosine matrix; with_grads -> class gradients g_kc (aggregation-aware) ; the Gram and residuals r = rho_r R_c
        (dual-QP assignment, [Q.1])."""
        rows = self._candidate_rows()
        if not rows:
            return {"n": {}, "Q": {}, "I": {}, "cos": {}, "undefined": [], "grads": {}, "gram": None, "r": {}}
        cs = sorted(rows)
        Hb = torch.cat([self._features(model, rows[c]) for c in cs])
        y = torch.cat([torch.full((len(rows[c]),), c, dtype=torch.long) for c in cs])
        Wb = torch.cat([model.head.weight.detach().double().cpu(), model.head.bias.detach().double().cpu()[:, None]], 1)
        grads = G.class_gradients(Hb, y, Wb, seen)
        I, cos, undefined = G.interference(grads)
        loss = {c: float(G.ce_loss(Hb[y == c], y[y == c], Wb, seen)) for c in cs}
        return {"n": {c: grads[c][1] for c in cs}, "Q": G.competence(Hb, y, Wb, seen), "I": I, "cos": cos,
                "undefined": undefined, "grads": grads if with_grads else {},
                "gram": G.gram(grads, cs) if dual else None, "gram_classes": cs,
                "r": {c: rho_r * loss[c] for c in cs} if dual else {}}

    def reconstruction_term(self, model):
        """[R.1]-[R.2] Q_k,c: retained memory of historical classes and the current-task rows, frozen encoder."""
        feats = {c: self._features(model, self.memory.x[c]) for c in self.retained()}
        X, Y = self.train_data.X, torch.as_tensor(self.train_data.Y).long().view(-1)
        for c in torch.unique(Y).tolist():
            feats[int(c)] = self._features(model, X[Y == c])
        return ClientTerm(feats).handle()  # the server sees stats() and term() only (Codex R3 #2)

    # ---------------------------------------------------------------- replay
    def _replay_batch(self, b, step):
        """b replay items for one current batch of size b [L.4]: real memory draws or seeded synthetic images."""
        if self.current_task == 0 or b <= 0 or self.replay_source == "none":
            return None, None
        if self.replay_source == "real":
            x, y = self.memory.draw(b)
            if x is None:
                return None, None
            return torch.stack([self.train_tf(r) for r in x]), y
        if self.generator is None:
            return None, None
        old = sorted(set(self.old_classes) - set(self.current_labels))
        if not old:
            return None, None
        # 1:1 balanced over old classes; the remainder rotates with a cursor that persists across the task's rounds,
        # so no class is starved even on a one-row shard (Codex R3 #5, R4 #3).
        counts = [b // len(old)] * len(old)
        for i in range(b % len(old)):
            counts[(self.syn_cursor + i) % len(old)] += 1
        self.syn_cursor += b % len(old)
        plan = [(c, n) for c, n in zip(old, counts) if n > 0]
        imgs, labels = synthesize(self.generator, plan, self.nz, self.device,
                                  seed=(int(self.replay_seed) * 1000003 + step) % (2 ** 63))
        return imgs.cpu(), labels.cpu()

    # ---------------------------------------------------------------- train
    def train(self, task=None):
        data = self.load_train_data(task=task).dataset
        loader = self._loader(data) if len(data) else []  # empty shard: no local update, logged (Codex R3 #1)
        support = self.support()
        cur = self.current_counts()
        kd_on = self.kd_weight > 0 and self.teacher is not None and self.current_task > 0 and len(self.old_classes) > 1
        # [L.6] frozen rows = complement of A_k, whatever the CE support is (Codex R3 #9)
        inactive = sorted(set(range(self.model.head.weight.shape[0])) - set(self.active())) \
            if self.freeze_inactive else []
        self.memory.start_round(self.replay_seed)
        draws0, rep0 = self.memory.draws, self.memory.repeats
        self.model.to(self.device)
        teacher = self.teacher.to(self.device) if kd_on else None
        before = D.flat_params(self.model)
        self.model.train()
        start = time.time()
        scaler = GradScaler()
        sums, n_batches, n_new, n_rep, losses = {"new_ce": 0.0, "replay_ce": 0.0, "kd": 0.0}, 0, 0, 0, []
        step, opt_steps = 0, 0
        for _ in range(self.local_epochs):
            for x, y in loader:
                if x.size(0) < 2:
                    # Participation depends on current data only, never on the replay source, so the paired gate cells
                    # (real vs synthetic) take the same steps (Codex R4 #1). Batch size 1 also breaks train-mode BN.
                    continue
                xr, yr = self._replay_batch(x.size(0), step)
                step += 1
                is_rep = torch.zeros(len(y), dtype=torch.bool)
                if xr is not None:
                    x, y = torch.cat([x, xr]), torch.cat([y, yr])
                    is_rep = torch.cat([is_rep, torch.ones(len(yr), dtype=torch.bool)])
                x, y, is_rep = x.to(self.device, non_blocking=True), y.to(self.device), is_rep.to(self.device)
                n_new += int((~is_rep).sum())
                n_rep += int(is_rep.sum())
                self.optimizer.zero_grad()
                with autocast():
                    out = self.model(x)
                    tlog = None
                    if teacher is not None and is_rep.any():
                        with torch.no_grad():
                            tlog = teacher(x[is_rep])
                terms = loss_terms(out, y, is_rep, support, tlog, self.old_classes if kd_on else (), self.kd_T)
                loss = combine(terms, 1.0, self.kd_weight if kd_on else 0.0)
                losses.append(float(loss.detach()))
                for k, v in terms.items():
                    sums[k] += float(v.detach())
                n_batches += 1
                scaler.scale(loss).backward()
                scale0 = scaler.get_scale()
                with RowFreezer(self.model.head, self.optimizer, inactive):
                    scaler.step(self.optimizer)
                scaler.update()
                opt_steps += int(not scaler.is_enabled() or scaler.get_scale() >= scale0)  # AMP skip lowers the scale
            if getattr(self, "learning_rate_scheduler", None):
                self.learning_rate_scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        if teacher is not None:
            self.teacher.to("cpu")
        inact = sorted(set(range(self.model.head.weight.shape[0])) - set(self.active()))
        self.log = {"round_in_task": self.round_in_task, "global_round": self.global_round, "support": support,
                    "current_counts": cur, "retained": self.memory.counts(), "kd": kd_on, "frozen_rows": inactive,
                    "processed_new": n_new, "processed_replay": n_rep, "steps": opt_steps,
                    "batches": n_batches,
                    "replay_draws": self.memory.draws - draws0, "replay_repeats": self.memory.repeats - rep0,
                    "loss_terms_mean": {k: v / max(1, n_batches) for k, v in sums.items()},
                    "update_norms": D.update_norms(before, self.model, {"inactive_rows": inact})}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.train_time_cost["num_rounds"] += 1
        self.train_time_cost["total_cost"] += time.time() - start
        self.last_train_loss = statistics.mean(losses) if losses else None
