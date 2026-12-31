"""LANDER (B07; Tran et al., CVPR 2024, arXiv 2403.14101; official code
github.com/tmtuan1307/lander, no license file, so this is a re-implementation).

Label-text embeddings (LTE): CLIP ViT-B/32 text tower on "A photo of a {class}." (the
paper's choice, Sec. 5.4), computed once offline (``assets/lander/``, provenance JSON with
the model commit and sha256); the language model never runs during training. A linear
projector W = ``model.mapping`` (512 -> 512, averaged by FedAvg like every parameter) maps
the penultimate feature to the LTE space.

At every task end except the last (official ``data_generation``, Alg. 1 lines 17-28):
- teacher = global model, student Q = a copy re-initialised with the official weight_init;
- per synthesis round: new noisy layer (``re_init_le``), labels = the seen classes
  repeated over the batch, Adam on G + learnable mean/std (lr 0.01), ``lander_g_steps``
  steps of L = bn * L_bn + oh * CE + adv * L_adv + ltc * B(f_S, e_y) (Eq. 10-16), keeping the
  lowest-loss batch; BN statistics with momentum 0.9 (DeepInversion hook);
- after ``lander_warmup`` rounds the batch joins the pool and Q trains 50 steps (SGD 0.1,
  KL at T = 20 + LTC-weighted feature MSE) on the pool;
- the pool (images in [0, 1], fp16) and the frozen global model go to the clients for the
  next task. Only the latest pool is kept (it covers every class seen so far), as in the code.
"""

import copy
import hashlib
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from flcore.clients.client_lander import bounding, clientLANDER
from flcore.clients.client_pro import normalise, required
from flcore.common.ssl import tensor_view
from flcore.servers.server_genreplay import GenReplayServer
from torch import nn
from flcore.common.protocol import arrays as protocol_arrays


class NLGenerator(nn.Module):
    """Official ``NLGenerator`` (CIFAR): LTE -> BN1d -> per-group noisy Linear -> conv decoder."""

    def __init__(self, lte, ngf=64, img_size=32, nc=3, nl=10, le_emb_size=256, sbz=256):
        super().__init__()
        self.register_buffer("lte", lte.clone())
        self.init_size, self.nl = img_size // 4, nl
        self.nle = int(np.ceil(sbz / nl))
        self.n1 = nn.BatchNorm1d(lte.size(1))
        self.le1 = nn.ModuleList([nn.Linear(lte.size(1), le_emb_size) for _ in range(self.nle)])
        self.l1 = nn.Sequential(nn.Linear(le_emb_size, ngf * 2 * self.init_size ** 2))
        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(ngf * 2), nn.Upsample(scale_factor=2),
            nn.Conv2d(ngf * 2, ngf * 2, 3, 1, 1, bias=False), nn.BatchNorm2d(ngf * 2), nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(ngf * 2, ngf, 3, 1, 1, bias=False), nn.BatchNorm2d(ngf), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ngf, nc, 3, 1, 1), nn.Sigmoid())

    def forward(self, targets):
        le = self.n1(self.lte[targets])
        v = torch.cat([self.le1[i](le[i * self.nl:(i + 1) * self.nl]) for i in range(self.nle) if i * self.nl < len(le)])
        out = self.l1(v).view(len(v), -1, self.init_size, self.init_size)
        return self.conv_blocks(out)

    def re_init_le(self, gen):
        for layer in self.le1:
            with torch.no_grad():
                layer.weight.copy_(torch.randn(layer.weight.shape, generator=gen))
                layer.bias.zero_()


class BNHook:
    """DeepInversion BN-statistics loss with momentum (official ``DeepInversionHook``)."""

    def __init__(self, module, mmt):
        self.module, self.mmt_rate, self.mmt, self.tmp = module, mmt, None, None
        self.hook = module.register_forward_hook(self.fn)

    def fn(self, module, inputs, output):
        x = inputs[0]
        mean, var = x.mean([0, 2, 3]), x.permute(1, 0, 2, 3).reshape(x.size(1), -1).var(1, unbiased=False)
        if self.mmt is None:
            self.r = torch.norm(module.running_var - var, 2) + torch.norm(module.running_mean - mean, 2)
        else:
            m0, v0 = self.mmt
            self.r = torch.norm(module.running_var - (1 - self.mmt_rate) * var - self.mmt_rate * v0, 2) + \
                torch.norm(module.running_mean - (1 - self.mmt_rate) * mean - self.mmt_rate * m0, 2)
        self.tmp = (mean.detach(), var.detach())

    def update_mmt(self):
        mean, var = self.tmp
        self.mmt = (mean, var) if self.mmt is None else (
            self.mmt_rate * self.mmt[0] + (1 - self.mmt_rate) * mean, self.mmt_rate * self.mmt[1] + (1 - self.mmt_rate) * var)

    def remove(self):
        self.hook.remove()


def official_weight_init(m):
    """Official ``weight_init`` for the layers a ResNet-18 + heads contain."""
    if isinstance(m, nn.Conv2d):
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            nn.init.normal_(m.bias)
    elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
        nn.init.normal_(m.weight, mean=1, std=0.02)
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        nn.init.normal_(m.bias)


class SeenHead(nn.Module):
    """The official incremental head (``SimpleLinear`` grown at each task) on a fixed 100-way
    Linear: logits of classes not seen yet are masked, so they get no gradient (new units start
    untouched, as freshly generated ones do) and never win the evaluator's argmax."""

    def __init__(self, linear):
        super().__init__()
        self.linear = linear
        self.register_buffer("seen", torch.zeros(linear.out_features, dtype=torch.bool))

    def forward(self, f):
        return self.linear(f).masked_fill(~self.seen, -1e4)  # finite: 0 * log p stays 0 in the KD terms

    def set_seen(self, classes):
        self.seen.zero_()
        self.seen[torch.as_tensor(classes, dtype=torch.long, device=self.seen.device)] = True


def kldiv(s, t, T, reduction="batchmean"):
    return F.kl_div(F.log_softmax(s / T, 1), F.softmax(t / T, 1), reduction=reduction) * T * T


def adversarial_loss(student, teacher):
    """Encourage divergence while the two models still predict the same class."""
    agree = student.argmax(1) == teacher.argmax(1)
    return -(kldiv(student, teacher, 1.0, "none").sum(1) * agree).mean()


def student_loss(student, teacher, features, targets, temperature, ltc):
    return kldiv(student, teacher, temperature) + ltc * F.mse_loss(features, targets)


def load_lte(path):
    """Label-text embeddings as float32 (no pickle); sha256 checked against the provenance JSON."""
    with open(path[:-4] + ".json") as handle:
        meta = json.load(handle)
    with open(path, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    if digest != meta["sha256_npy"]:
        raise ValueError(f"{path}: sha256 {digest} != provenance {meta['sha256_npy']}")
    return torch.from_numpy(np.load(path, allow_pickle=False)).float()


class LANDERServer(GenReplayServer):
    client_class = clientLANDER

    def __init__(self, args, times):
        if bool(getattr(args, "generator_replay", False)) or float(getattr(args, "consolidation_kd_weight", 0)) != 0:
            raise ValueError("LANDER runs without the A01 generator replay and without consolidation KD")
        path = str(required(args, "lander_lte_path"))
        self.lte = load_lte(path if os.path.isabs(path) else os.path.join(os.getcwd(), path))
        if self.lte.size(0) != int(args.num_classes):
            raise ValueError(f"LTE has {self.lte.size(0)} classes, num_classes = {args.num_classes}")
        feature_dim = args.model.head.in_features
        args.model.mapping = nn.Linear(feature_dim, self.lte.size(1)).to(args.device)  # W, Eq. 2-3
        args.model.head = SeenHead(args.model.head)
        super().__init__(args, times)
        order = protocol_arrays(args)[0]
        self.class_order = [int(c) for c in (order[0] if order.ndim == 2 else order)]
        self.pool = None
        self.old_model = None

    def _prepare_client(self, client, task, round_in_task, global_round):
        super()._prepare_client(client, task, round_in_task, global_round)
        cpt = int(self.args.cpt)
        client.round_in_task = round_in_task
        client.lte = self.lte
        client.local_seed = self._replay_seed(client.id, global_round)
        client.task_classes = self.class_order[task * cpt:(task + 1) * cpt]
        client.old_classes = self.class_order[:task * cpt]
        client.pool, client.old_model = self.pool, self.old_model
        seen = self.class_order[:(task + 1) * cpt]
        self.global_model.head.set_seen(seen)
        client.model.head.set_seen(seen)

    def server_boundary_step(self, task):
        if task >= self.num_tasks - 1:  # the official code synthesises only for a following task
            return {}
        log = self.synthesize(task)
        self.old_model = copy.deepcopy(self.global_model).eval()
        for p in self.old_model.parameters():
            p.requires_grad_(False)
        return {"lander": log}

    def _att(self, model, x):
        f = model.base(x)
        return model.head(f), model.mapping(f)

    def synthesize(self, task):
        a = self.args
        seen = torch.tensor(self.class_order[:(task + 1) * int(a.cpt)])
        sbz, steps = int(required(a, "lander_syn_batch")), int(required(a, "lander_g_steps"))
        warmup, rounds = int(required(a, "lander_warmup")), int(required(a, "lander_syn_rounds"))
        bn_w, oh_w, adv_w = (float(required(a, k)) for k in ("lander_bn", "lander_oh", "lander_adv"))
        ltc, r = float(required(a, "lander_ltc")), float(required(a, "lander_r"))
        gen = torch.Generator().manual_seed(int(a.seed) * 104729 + task)
        torch.manual_seed(int(a.seed) * 104729 + task)  # cuDNN / dropout-free, but keeps G init reproducible
        lte = self.lte.to(self.device)
        teacher = copy.deepcopy(self.global_model).to(self.device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        student = copy.deepcopy(self.global_model).to(self.device)
        student.apply(official_weight_init)
        student.eval()  # official: eval during synthesis, train only inside the student steps
        G = NLGenerator(lte, img_size=self.img_size, nl=int(required(a, "lander_nl")),
                        le_emb_size=int(required(a, "lander_nz")), sbz=sbz).to(self.device).train()
        hooks = [BNHook(m, float(required(a, "lander_bn_mmt"))) for m in teacher.modules() if isinstance(m, nn.BatchNorm2d)]
        pool, losses = [], []
        n = len(seen)
        targets = torch.cat([seen.repeat(sbz // n), seen[torch.randint(n, (sbz % n,), generator=gen)]]).to(self.device)
        mean = torch.full((3,), 0.5, device=self.device, requires_grad=True)  # official: learned across rounds
        std = torch.full((3,), 0.2, device=self.device, requires_grad=True)
        cap = int(required(a, "lander_pool_max"))
        for ep in range(1, rounds + warmup + 1):
            G.re_init_le(gen)
            opt = torch.optim.Adam([{"params": G.parameters()}, {"params": [mean, std], "lr": 0.01}],
                                   lr=float(required(a, "lander_lr_g")), betas=(0.5, 0.999))
            best, best_cost = None, float("inf")
            for _ in range(steps):
                x = G(targets)
                xa = (tensor_view(x, gen) - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)
                t_logits, t_att = self._att(teacher, xa)
                loss_bn = sum(h.r for h in hooks)
                loss_oh = F.cross_entropy(t_logits, targets)
                loss_adv = loss_oh.new_zeros(())
                if adv_w > 0 and ep - 1 > warmup + 1:  # official: after ep_start = warmup + 1
                    s_logits = student(xa)
                    loss_adv = adversarial_loss(s_logits, t_logits)
                loss_f = bounding(t_att, lte[targets], r)
                loss = bn_w * loss_bn + oh_w * loss_oh + adv_w * loss_adv + ltc * loss_f
                if float(loss) < best_cost or best is None:
                    best_cost, best = float(loss), x.detach()
                opt.zero_grad()
                loss.backward()
                opt.step()
            for h in hooks:
                h.update_mmt()
            losses.append(best_cost)
            if warmup <= ep:
                room = cap - sum(len(b) for b in pool)  # official nums: the replay pool never exceeds cap
                if room > 0:
                    pool.append(best.half().cpu()[:room])
                s_opt = torch.optim.SGD(student.parameters(), lr=float(required(a, "lander_student_lr")),
                                        momentum=0.9, weight_decay=2e-4)  # official: fresh SGD per student_train
                self._student_step(student, teacher, s_opt, torch.cat(pool), gen)
        for h in hooks:
            h.remove()
        self.pool = torch.cat(pool)
        return {"best_loss_per_round": losses, "pool_size": int(len(self.pool))}

    def _student_step(self, student, teacher, opt, pool, gen):
        """Distill the teacher with the released feature-loss coefficient."""
        T, bs = float(required(self.args, "lander_student_T")), int(self.args.batch_size)
        student.train()
        for _ in range(int(required(self.args, "lander_student_steps"))):
            pick = torch.randint(len(pool), (min(bs, len(pool)),), generator=gen)
            x = tensor_view(normalise(pool[pick]), gen).to(self.device)
            with torch.no_grad():
                t_logits, t_att = self._att(teacher, x)
            s_logits, s_att = self._att(student, x)
            loss = student_loss(s_logits, t_logits, s_att, t_att, T, float(required(self.args, "lander_ltc")))
            opt.zero_grad()
            loss.backward()
            opt.step()
        student.eval()
