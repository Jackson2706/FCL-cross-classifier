"""CAN client (B09): adaptive replay (Sec. 4.3, Eq. 6-9, App. A.3.3-A.3.4).

Task 0: plain CE. Task t >= 1, at the first round of the task:
- Forgetting-pattern profiling: a throw-away copy of the model trains ``can_profile_iters``
  (tau = 20) iterations on new data plus a buffer split evenly over the old tasks (Eq. 6).
  Acc_c^t is then measured on that buffer's task-t samples (synthetic: clients hold no old
  real data; the paper does not say which data).
- w_c^t = 1 / max(Acc_c^t, eps) (Eq. 7); the personalised buffer gives task t a share
  w_c^t / sum w (Eq. 8), largest remainder.

Every local step: alpha_new * CE(new batch) + alpha_pre * KL(old global model || model) on a
buffer batch (Eq. 9), with alpha from Eq. 13-14 (R-DFCIL scaling).
"""

import copy
import math

import torch
import torch.nn.functional as F
from flcore.clients.client_genreplay import clientGenReplay
from flcore.clients.client_pro import normalise, required


def alphas(task, cpt, base_cur, base_pre):
    """Eq. 13-14 with |Y^t| = cpt and |Y^{1:t-1}| = task * cpt."""
    kappa = math.log2(cpt / 2 + 1)
    delta = math.sqrt(task * cpt / cpt)
    return (1 + 1 / kappa) / delta * base_cur, kappa * delta * base_pre


def allocate(weights, total):
    """Largest-remainder split of ``total`` in proportion to ``weights``."""
    w = torch.as_tensor(weights, dtype=torch.float64)
    raw = w / w.sum() * total
    n = raw.floor().long()
    for i in torch.argsort(raw - n, descending=True)[: total - int(n.sum())]:
        n[i] += 1
    return n.tolist()


def kd(student_logits, teacher_logits, T):
    return F.kl_div(F.log_softmax(student_logits / T, 1), F.softmax(teacher_logits / T, 1),
                    reduction="batchmean") * T * T


class clientCAN(clientGenReplay):
    def __init__(self, args, id, train_data, **kwargs):
        super().__init__(args, id, train_data, **kwargs)
        self.round_in_task = 0
        self.local_seed = 0
        self.pools = {}
        self.old_model = None
        self.buffer = None
        self.buffer_task = None
        self.profile = None  # last {task: (acc, allocation)}

    def _draw(self, counts, gen):
        xs, ys = [], []
        for t, n in zip(sorted(self.pools), counts):
            px, py = self.pools[t]
            pick = torch.randperm(len(py), generator=gen)[:n]
            xs.append(px[pick])
            ys.append(py[pick])
        return torch.cat(xs), torch.cat(ys)

    def _steps(self, model, opt, loader, buffer, task, gen, max_iters=None):
        a_new, a_pre = alphas(task, int(self.args.cpt), float(required(self.args, "can_alpha_cur")),
                              float(required(self.args, "can_alpha_pre")))
        T = float(required(self.args, "can_kd_T"))
        bx = buffer[0]
        it = 0
        model.train()
        for _ in range(1 if max_iters else self.local_epochs):
            for x, y in loader:
                if x.size(0) < 2:
                    continue
                x, y = x.to(self.device), y.to(self.device).long()
                loss = a_new * self.loss(model(x), y)
                pick = torch.randint(len(bx), (x.size(0),), generator=gen)
                xb = bx[pick].float().to(self.device)
                with torch.no_grad():
                    t_out = self.old_model(xb)
                loss = loss + a_pre * kd(model(xb), t_out, T)
                opt.zero_grad()
                loss.backward()
                opt.step()
                it += 1
                if max_iters and it >= max_iters:
                    return it
        return it

    def _profile(self, loader, task, gen):
        size = int(required(self.args, "can_buffer_size"))
        tasks = sorted(self.pools)
        uniform = self._draw(allocate([1.0] * len(tasks), size), gen)
        probe = copy.deepcopy(self.model)
        opt = torch.optim.Adam(probe.parameters(), lr=self.learning_rate) if str(self.args.optimizer).lower() != "sgd" \
            else torch.optim.SGD(probe.parameters(), lr=self.learning_rate)
        iters = int(required(self.args, "can_profile_iters"))
        while iters > 0:  # tau iterations, cycling the loader if it is shorter
            completed = self._steps(probe, opt, loader, uniform, task, gen, max_iters=iters)
            if not completed:
                break  # no trainable batch on this shard
            iters -= completed
        probe.eval()
        eps = float(required(self.args, "can_eps"))
        accs, offset = [], 0
        with torch.no_grad():
            for t, n in zip(tasks, allocate([1.0] * len(tasks), size)):
                xb, yb = uniform[0][offset:offset + n].float().to(self.device), uniform[1][offset:offset + n]
                offset += n
                accs.append(float((probe(xb).argmax(1).cpu() == yb).float().mean()) if n else 0.0)
        counts = allocate([1.0 / max(acc, eps) for acc in accs], size)
        self.profile = {int(t): (acc, n) for t, acc, n in zip(tasks, accs, counts)}
        return self._draw(counts, gen)

    def train(self, task=None):
        loader = self._loader(self.load_train_data(task=task).dataset)
        gen = torch.Generator().manual_seed(int(self.local_seed))
        self.model.to(self.device)
        if not self.pools or self.old_model is None:
            self.model.train()
            for _ in range(self.local_epochs):
                for x, y in loader:
                    if x.size(0) < 2:
                        continue
                    x, y = x.to(self.device), y.to(self.device).long()
                    self.optimizer.zero_grad()
                    self.loss(self.model(x), y).backward()
                    self.optimizer.step()
        else:
            if self.buffer_task != task:
                self.buffer = self._profile(loader, task, gen)
                self.buffer_task = task
            self._steps(self.model, self.optimizer, loader, self.buffer, task, gen)
        self.train_time_cost["num_rounds"] += 1

    @torch.no_grad()
    def class_accuracy(self, model, task):
        """{class: (correct, total)} of ``model`` on this client's current-task shard (CAN Eq. 2)."""
        data = self.load_train_data(task=task).dataset
        if len(data.X) == 0:
            return {}
        model.eval()
        preds = torch.cat([model(normalise(data.X[i:i + 500]).to(self.device)).argmax(1).cpu()
                           for i in range(0, len(data.X), 500)])
        y = torch.as_tensor(data.Y).long()
        return {c: (int((preds[y == c] == c).sum()), int((y == c).sum())) for c in torch.unique(y).tolist()}
