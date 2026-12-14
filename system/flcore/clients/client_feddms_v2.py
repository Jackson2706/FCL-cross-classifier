"""FedDMS v2 client: private real-exemplar memory, balanced replay, replay-only KD, absent-class masking,
strict row freezing and the restricted real-exemplar projection (docs/FedDMS_V2_DESIGN.md).

Subclasses the common GenReplay client only for its loader / generator plumbing (used by the E00/E10
synthetic controls); the local step is its own. Never reads a past task's training data: ``load_train_data``
refuses any task but the current one, and historical replay comes only from ``self.memory``.
"""

import copy
import statistics
import time

import torch
from flcore.clients.client_genreplay import clientGenReplay
from flcore.common.replay import replay_plan, synthesize
from flcore.common.rng import isolated_rng, preserved_module_mode
from flcore.feddms_v2 import diagnostics as D
from flcore.feddms_v2 import projection as P
from flcore.feddms_v2.losses import RowFreezer, combine, loss_terms
from flcore.feddms_v2.memory import ExemplarMemory, ResurrectionError
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import Dataset
from utils.data_utils import PROTOCOL_DATASETS, Transform_dataset


class FlaggedDataset(Dataset):
    """Current-task items (flag 0) followed by replay items (flag 1): (x, y, flag)."""

    def __init__(self, current, replay=None):
        self.current, self.replay = current, replay
        self.n_cur = len(current)

    def __len__(self):
        return self.n_cur + (len(self.replay) if self.replay is not None else 0)

    def __getitem__(self, i):
        if i < self.n_cur:
            x, y = self.current[i]
            return x, y, 0
        x, y = self.replay[i - self.n_cur]
        return x, y, 1


class clientFedDMSv2(clientGenReplay):
    def __init__(self, args, id, train_data, **kwargs):
        super().__init__(args, id, train_data, **kwargs)
        self.replay_source = str(getattr(args, "v2_replay_source", "real"))
        self.replay_weight = float(getattr(args, "local_replay_weight", 1.0))
        self.kd_weight = float(getattr(args, "v2_kd_weight", 0.0))
        self.kd_T = float(getattr(args, "v2_kd_temperature", 2.0))
        self.kd_classes = str(getattr(args, "v2_kd_classes", "historical"))
        if self.kd_classes not in ("historical", "retained"):
            raise ValueError("v2_kd_classes must be historical or retained")
        self.mask_absent = bool(getattr(args, "v2_mask_absent", False))
        self.freeze_absent = bool(getattr(args, "v2_freeze_absent_rows", False))
        self.projection = bool(getattr(args, "v2_projection", False))
        self.gamma = float(getattr(args, "v2_projection_gamma", 1.0))
        capacity = int(getattr(args, "v2_memory_budget", 0)) if self.replay_source == "real" else 0
        self.memory = ExemplarMemory(capacity, id, int(getattr(args, "seed", 0)))
        tfs = PROTOCOL_DATASETS[args.dataset]["transforms"]
        self.train_tf, self.test_tf = tfs[0], tfs[1]
        self.teacher, self.teacher_on_memory = None, None
        self.round_in_task, self.global_round = 0, 0
        self.eval_fn = None  # server hook: eval_fn(client, model, tag) for local diagnostics
        self.grad_diag_rounds = set(int(r) for r in getattr(args, "v2_grad_diag_rounds", [0]))
        self.log = {}

    # --------------------------------------------------------------- data guard
    def load_train_data(self, task, batch_size=None):
        if int(task) != int(self.current_task):
            raise ResurrectionError(f"client {self.id}: training data of task {task} requested during task "
                                    f"{self.current_task}; historical data is only available from the private memory")
        return super().load_train_data(task, batch_size)

    def next_task(self, train, label_info=None, if_label=True):
        super().next_task(train, label_info, if_label)
        if self.kd_weight > 0:  # frozen task-completion teacher = the received global model
            self.teacher = copy.deepcopy(self.model).eval()
            for p in self.teacher.parameters():
                p.requires_grad_(False)
        self.teacher_on_memory = None

    # ------------------------------------------------------------- class sets
    def historical(self):
        return sorted(int(c) for c in set(self.classes_so_far) - set(self.current_labels))

    def retained(self):
        return [c for c in self.memory.classes() if c in set(self.historical())]

    def absent(self):
        if self.replay_source != "real":
            return []
        keep = set(self.retained())
        return [c for c in self.historical() if c not in keep]

    def current_counts(self):
        y = torch.as_tensor(self.train_data.Y).long().view(-1)
        return {int(c): int((y == c).sum()) for c in torch.unique(y).tolist()}

    # ------------------------------------------------------------- replay set
    def build_local_loader(self, train_data):
        self.last_replay_plan = []
        hist = self.historical()
        if self.current_task == 0 or not hist or self.replay_source == "none":
            return self._loader(FlaggedDataset(train_data))
        ratio = getattr(self.args, "replay_real_synth_ratio", "1:1")
        if self.replay_source == "synthetic":
            if self.generator is None:
                return self._loader(FlaggedDataset(train_data))
            plan = replay_plan("matched", len(train_data), ratio, self.classes_so_far, self.current_labels)
            if not plan:
                return self._loader(FlaggedDataset(train_data))
            imgs, labels = synthesize(self.generator, plan, self.nz, self.device, seed=self.replay_seed)
            replay = torch.utils.data.TensorDataset(imgs, labels)
        else:
            keep = self.retained()
            if not keep:  # empty historical buffer: current data only
                return self._loader(FlaggedDataset(train_data))
            plan = replay_plan("matched", len(train_data), ratio, self.classes_so_far, self.current_labels,
                               {c: 1.0 for c in keep})
            x, y = self.memory.replay(plan, self.replay_seed)
            replay = Transform_dataset(x, y, self.train_tf)  # same augmentation as current data
        self.last_replay_plan = plan
        return self._loader(FlaggedDataset(train_data, replay))

    # -------------------------------------------------------------- features
    @torch.no_grad()
    def memory_tensors(self, classes=None):
        """Retained rows with the deterministic test transform (for evaluation / projection only)."""
        x, y = self.memory.rows(classes)
        if x is None:
            return None, None
        return torch.stack([self.test_tf(r) for r in x]), y

    @torch.no_grad()
    def features(self, model, x, batch=256):
        with isolated_rng(), preserved_module_mode(model):
            model.eval()
            return torch.cat([model.base(x[s:s + batch].to(self.device).float()).float().cpu()
                              for s in range(0, len(x), batch)])

    # ----------------------------------------------------------- projection
    def project_on_receipt(self):
        """Restricted minimum-norm correction of the received head (rows = retained historical classes)."""
        S = self.retained()
        if not self.projection or not S or self.current_task == 0:
            return None
        head = self.model.head
        if not isinstance(head, torch.nn.Linear):
            raise AssertionError("restricted projection needs a linear head (cosine_classifier is incompatible)")
        x, y = self.memory_tensors(S)
        started = time.perf_counter()
        H = P.augment(self.features(self.model, x))
        W = P.head_matrix(head)
        comp = sorted(int(c) for c in self.classes_so_far)
        res = P.solve_restricted(W, H, y, torch.full((len(y),), self.gamma, dtype=torch.float64), comp, S)
        rec = {k: res.get(k) for k in ("status", "n_constraints", "initial_violated", "active", "cost",
                                       "correction_norm", "reason")}
        rec["seconds"] = time.perf_counter() - started
        if res["status"] == P.FEASIBLE:
            m_after = P.margins(W + res["delta"], H, y, comp)
            rec["local_certificate"] = float((m_after >= self.gamma - 1e-6).float().mean())
            rec["margin_before_mean"] = float(P.margins(W, H, y, comp).mean())
            new_before = self._current_accuracy()
            P.apply_delta(head, res["delta"])
            rec["current_acc_before"], rec["current_acc_after"] = new_before, self._current_accuracy()
        self.log["projection"] = rec
        return rec

    @torch.no_grad()
    def _current_accuracy(self, n=256):
        """Collateral check on (a fixed prefix of) the client's own current-task rows, test transform."""
        X, Y = self.train_data.X[:n], torch.as_tensor(self.train_data.Y[:n]).long()
        x = torch.stack([self.test_tf(r) for r in X])
        seen = torch.tensor(sorted(int(c) for c in self.classes_so_far))
        with isolated_rng(), preserved_module_mode(self.model):
            self.model.eval()
            out = self.model(x.to(self.device).float()).float().cpu()
        return float((seen[out[:, seen].argmax(1)] == Y).float().mean())

    # ---------------------------------------------------------------- train
    def train(self, task=None):
        self.log = {"round_in_task": self.round_in_task, "global_round": self.global_round}
        train_loader = self.load_train_data(task=task)
        self.model.to(self.device)
        self.project_on_receipt()
        loader = self.build_local_loader(train_loader.dataset)
        hist, absent = self.historical(), self.absent()
        # KD class set (teacher and student normalised over it): all historical classes by default. "retained"
        # restricts it to locally retained ones -- degenerate (KD = 0) when a client retains one class.
        kd_classes = (self.retained() if self.kd_classes == "retained" else hist) if self.kd_weight > 0 else []
        cur_rows = sorted(int(c) for c in self.current_labels)
        freeze = absent if self.freeze_absent else []
        teacher = self.teacher.to(self.device) if (self.teacher is not None and kd_classes) else None
        self.log.update(replay_plan=self.last_replay_plan, absent=absent, retained=self.retained(),
                        kd_classes=kd_classes, frozen_rows=freeze)
        before = D.flat_params(self.model)
        self.model.train()
        start = time.time()
        scaler = GradScaler()
        round_losses, term_sums, n_batches = [], {"new_ce": 0.0, "replay_ce": 0.0, "kd": 0.0}, 0
        want_local = self.eval_fn is not None and self.round_in_task == 0
        for epoch in range(self.local_epochs):
            for b, (x, y, flag) in enumerate(loader):
                if x.size(0) < 2:
                    continue  # train-mode BN at 1x1 spatial (ResNet layer4) rejects batch size 1
                x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
                is_rep = flag.to(self.device) > 0
                if epoch == 0 and b == 0 and self.round_in_task in self.grad_diag_rounds and is_rep.any():
                    self.log["gradients"] = D.term_gradients(
                        self.model, x, y, is_rep, teacher, absent if self.mask_absent else (), kd_classes,
                        self.kd_T, self.replay_weight, self.kd_weight, hist, cur_rows)
                self.optimizer.zero_grad()
                with autocast():
                    out = self.model(x)
                    tlog = None
                    if teacher is not None and is_rep.any():
                        with torch.no_grad():
                            tlog = teacher(x[is_rep])
                terms = loss_terms(out, y, is_rep, tlog, absent if self.mask_absent else (), kd_classes, self.kd_T)
                loss = combine(terms, self.replay_weight, self.kd_weight)
                round_losses.append(float(loss.detach()))
                for k, v in terms.items():
                    term_sums[k] += float(v.detach())
                n_batches += 1
                scaler.scale(loss).backward()
                with RowFreezer(self.model.head, self.optimizer, freeze):
                    scaler.step(self.optimizer)
                scaler.update()
            if getattr(self, "learning_rate_scheduler", None):
                self.learning_rate_scheduler.step()
            if want_local and epoch == 0:
                self.eval_fn(self, self.model, "local_after_epoch1")
        self.optimizer.zero_grad(set_to_none=True)
        if want_local or (self.eval_fn is not None and self.round_in_task == self.args.global_rounds - 1):
            self.eval_fn(self, self.model, "local_pre_upload")
        self.log["update_norms"] = D.update_norms(before, self.model, hist, cur_rows, absent)
        self.log["loss_terms_mean"] = {k: v / max(1, n_batches) for k, v in term_sums.items()}
        self.log["local_retention"] = self.retention(self.model)
        if teacher is not None:
            self.teacher.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.train_time_cost["num_rounds"] += 1
        self.train_time_cost["total_cost"] += time.time() - start
        self.last_train_loss = statistics.mean(round_losses) if round_losses else None

    # ------------------------------------------------------------ retention
    def retention(self, model):
        """Per-class retention of ``model`` on this client's retained historical exemplars (counts only;
        nothing per-example leaves the client)."""
        S = self.retained()
        if not S:
            return None
        x, y = self.memory_tensors(S)
        if self.teacher is not None and self.teacher_on_memory is None:
            with torch.no_grad(), isolated_rng(), preserved_module_mode(self.teacher):
                self.teacher.to(self.device).eval()
                self.teacher_on_memory = torch.cat([self.teacher(x[s:s + 256].to(self.device).float()).float().cpu()
                                                    for s in range(0, len(x), 256)])
                self.teacher.to("cpu")
        rep = D.retention_stats(model, x, y, sorted(int(c) for c in self.classes_so_far), self.device,
                                self.teacher_on_memory, gamma=self.gamma)
        rep.pop("logits")
        return rep["per_class"]

    # --------------------------------------------------- assignment summaries
    def conflict_summary(self, model, classes, per_class, infeasible_cost):
        """Unary and pairwise restricted-projection costs on currently available exemplars (pool or memory).
        Uploads O(C^2) scalars; no features or images leave the client."""
        avail = self.memory.availability()
        cand = {}
        for c in classes:
            if avail.get(c, 0) <= 0:
                continue
            if self.memory.pool is not None and c in self.memory.pool[1]:
                rows = self.memory.pool[1][c][0]  # the same seeded order the memory will select in
                rows = rows[torch.as_tensor(self.memory._order(self.memory.pool[0], c, len(rows))[:per_class])]
            else:
                rows = self.memory.x[c][:per_class]  # retained rows are already in selection order
            cand[c] = rows
        if not cand:
            return {}, {}, {"n_problems": 0}
        cs = sorted(cand)
        x = torch.stack([self.test_tf(r) for c in cs for r in cand[c]])
        y = torch.tensor([c for c in cs for _ in range(len(cand[c]))])
        H = P.augment(self.features(model, x))
        W = P.head_matrix(model.head)
        comp = sorted(int(c) for c in self.classes_so_far)
        g = torch.full((len(y),), self.gamma, dtype=torch.float64)
        stats = {"n_problems": 0, "infeasible": 0, "seconds": 0.0}
        started = time.perf_counter()

        def cost(S):
            m = torch.isin(y, torch.tensor(S))
            r = P.solve_restricted(W, H[m], y[m], g[m], comp, S)
            stats["n_problems"] += 1
            if r["status"] != P.FEASIBLE:
                stats["infeasible"] += 1
                return float(infeasible_cost)  # never zero: failure is a penalty, recorded
            return float(r["cost"])

        unary = {c: cost([c]) for c in cs}
        pair = {}
        for i, a in enumerate(cs):
            for b in cs[i + 1:]:
                pair[(a, b)] = cost([a, b]) - unary[a] - unary[b]
        stats["seconds"] = time.perf_counter() - started
        return unary, pair, stats
