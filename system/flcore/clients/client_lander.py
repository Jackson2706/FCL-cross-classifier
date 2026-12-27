"""LANDER client (B07; Tran et al., CVPR 2024; official code github.com/tmtuan1307/lander).

Task 0 (Eq. 4): CE(y_C, y) + lambda_ltc * B(f_C, e_y).
Task t >= 1 (Eq. 4-6, official ``_local_finetune``):
    cur * (CE over the current task's logits + lambda_ltc * B(f_C, e_y))
  + pre * (KD(old-class logits, previous global model, tau = 2) + MSE(f_C(x_syn), f_S(x_syn)))
with one synthetic batch (same size as the real batch) per real batch from the server's
pool of the previous boundary, augmented with crop + flip.
Follow the released implementation for the MSE hinge and cumulative class counts.
"""

import math

import torch
import torch.nn.functional as F
from flcore.clients.client_genreplay import clientGenReplay
from flcore.clients.client_pro import normalise, required
from flcore.common.ssl import tensor_view


def bounding(att, anchors, r):
    """Apply one hinge to the mean over examples and embedding dimensions."""
    return torch.relu(F.mse_loss(att, anchors) - r)


def kd_ce(student_logits, teacher_logits, tau):
    """Official ``_KD_loss``: soft cross-entropy at temperature tau, averaged over the batch."""
    return -(F.softmax(teacher_logits / tau, 1) * F.log_softmax(student_logits / tau, 1)).sum() / len(student_logits)


def scale_factors(n_old, n_current, base_cur, base_pre):
    total = n_old + n_current
    alpha = math.log2(total / 2 + 1)
    beta = math.sqrt(n_old / total)
    return base_cur * (1 + 1 / alpha) / beta, base_pre * alpha * beta


def round_lr(base, index, rounds, dataset):
    """Restart the release's communication-round schedule for each task."""
    if "imagenet" in dataset.lower():
        return base * 0.1 ** ((index >= 50) + (index >= 75))
    return 0.001 + (base - 0.001) * (1 + math.cos(math.pi * index / rounds)) / 2


class clientLANDER(clientGenReplay):
    def __init__(self, args, id, train_data, **kwargs):
        super().__init__(args, id, train_data, **kwargs)
        self.lte = None  # (num_classes, d) label-text embeddings, set by the server
        self.pool = None  # previous boundary's synthetic images in [0, 1] (fp16 CPU)
        self.old_model = None
        self.task_classes, self.old_classes = [], []
        self.local_seed = 0
        self.round_in_task = 0

    def _att(self, model, x):
        f = model.base(x)
        return model.head(f), model.mapping(f)

    def train(self, task=None):
        a = self.args
        r, ltc = float(required(a, "lander_r")), float(required(a, "lander_ltc"))
        loader = self._loader(self.load_train_data(task=task).dataset)
        gen = torch.Generator().manual_seed(int(self.local_seed))
        lte = self.lte.to(self.device)
        model = self.model.to(self.device).train()
        # The release creates a new local solver on every broadcast. Historical
        # Adam configurations retain their explicit optimizer selection.
        if a.optimizer == "sgd":
            lr = round_lr(a.local_learning_rate, self.round_in_task, a.global_rounds, a.dataset)
            self.optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
        replay = self.pool is not None and self.old_model is not None and len(self.old_classes) > 0
        if replay:
            cur_idx = torch.tensor(self.task_classes, device=self.device)
            old_idx = torch.tensor(self.old_classes, device=self.device)
            remap = torch.full((int(a.num_classes),), -1, dtype=torch.long, device=self.device)
            remap[cur_idx] = torch.arange(len(cur_idx), device=self.device)
            cur, pre = scale_factors(len(self.old_classes), len(self.task_classes),
                                     float(required(a, "lander_alpha_cur")), float(required(a, "lander_alpha_pre")))
            tau = float(required(a, "lander_kd_tau"))
        for _ in range(self.local_epochs):
            for x, y in loader:
                if x.size(0) < 2:
                    continue
                x, y = x.to(self.device), y.to(self.device).long()
                logits, att = self._att(model, x)
                if not replay:
                    loss = self.loss(logits, y) + ltc * bounding(att, lte[y], r)
                else:
                    loss_cur = F.cross_entropy(logits[:, cur_idx], remap[y]) + ltc * bounding(att, lte[y], r)
                    pick = torch.randint(len(self.pool), (x.size(0),), generator=gen)
                    xs = tensor_view(normalise(self.pool[pick]), gen).to(self.device)
                    s_logits, s_att = self._att(model, xs)
                    with torch.no_grad():
                        t_logits, t_att = self._att(self.old_model, xs)
                    loss_pre = kd_ce(s_logits[:, old_idx], t_logits[:, old_idx], tau) + F.mse_loss(s_att, t_att)
                    loss = cur * loss_cur + pre * loss_pre
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
        self.train_time_cost["num_rounds"] += 1
