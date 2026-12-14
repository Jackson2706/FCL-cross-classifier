"""CAN: Clients As Navigators (B09; Rong et al., ICML 2025, PMLR 267:52025-52040).

Main text Sec. 4 + appendix A (read from the PMLR PDF). On the clean framework
(generator replay off, FedAvg rounds, common evaluation), the server boundary step is:

1. Expertise map (Eq. 2): e_y = argmax_c Acc(c, y) over the clients' final uploads of
   task t. Each client measures Acc(c, y) on its own training data and sends the scalar;
   the paper says "test set", which our protocol forbids (registry B09, deviation).
2. Generator (Table 4, nz = 256, Adam 2e-3, synthesis batch 256), new for each task, on
   task t's classes: L_G = (1 - lambda) L_nav + lambda L_gap (Eq. 3-5), with
   L_nav = CE(e_y(x), y) and L_gap = -E[1{Pi(x) = y} KL(f_Pi(x) || f_S(x))], where S is the
   server model and Pi a reference model trained only on synthetic data by KD from the
   experts. TARGET-lineage schedule: ``can_syn_rounds`` rounds of ``can_g_steps`` generator
   steps, the last batch of each round kept, and after ``can_warmup`` rounds
   ``can_kd_steps`` steps for Pi on the pool.
3. The task-t pool joins the replay pools; the global model at the end of task t is the
   clients' KD teacher during task t + 1.

Values the paper leaves out are required config keys (no code defaults); the B09 config
records the choices.
"""

import copy

import torch
import torch.nn.functional as F
from flcore.clients.client_can import clientCAN, kd
from flcore.clients.client_pro import normalise, required
from flcore.servers.server_genreplay import GenReplayServer
from torch import nn
from torch.nn.utils import spectral_norm


class CANGenerator(nn.Module):
    """Appendix Table 4. Label conditioning phi(y) = z + E[y] (learned embedding; our choice,
    the paper only says z_y <- phi(y))."""

    def __init__(self, nz, img_size, num_classes, nc=3):
        super().__init__()
        self.s = img_size // 4
        self.emb = nn.Embedding(num_classes, nz)
        self.l1 = nn.Sequential(nn.Linear(nz, 128 * self.s * self.s), nn.BatchNorm1d(128 * self.s * self.s))
        self.blocks = nn.Sequential(
            spectral_norm(nn.Conv2d(128, 128, 3, 1, 1)), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            nn.Upsample(scale_factor=2),
            spectral_norm(nn.Conv2d(128, 64, 3, 1, 1)), nn.BatchNorm2d(64), nn.LeakyReLU(0.2),
            nn.Upsample(scale_factor=2),
            spectral_norm(nn.Conv2d(64, nc, 3, 1, 1)), nn.Sigmoid(), nn.BatchNorm2d(nc))

    def forward(self, z, y):
        return self.blocks(self.l1(z + self.emb(y)).view(len(z), 128, self.s, self.s))


def reset_weights(model):
    for m in model.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    return model


def gap_loss(ref_logits, server_logits, y):
    """Eq. 4: -E[1{Pi correct} * KL(f_Pi || f_S)] (softmax at T = 1)."""
    p_ref = F.softmax(ref_logits, 1)
    kl = (p_ref * (F.log_softmax(ref_logits, 1) - F.log_softmax(server_logits, 1))).sum(1)
    return -((ref_logits.argmax(1) == y).float() * kl).mean()


class CANServer(GenReplayServer):
    client_class = clientCAN

    def __init__(self, args, times):
        if bool(getattr(args, "generator_replay", False)) or float(getattr(args, "consolidation_kd_weight", 0)) != 0:
            raise ValueError("CAN runs without the A01 generator replay and without consolidation KD")
        super().__init__(args, times)
        self.pools = {}  # task -> (normalised synthetic images fp16 CPU, labels)
        self.old_model = None
        self.expertise_log = []

    def _prepare_client(self, client, task, round_in_task, global_round):
        super()._prepare_client(client, task, round_in_task, global_round)
        client.round_in_task = round_in_task
        client.local_seed = self._replay_seed(client.id, global_round)
        client.pools = self.pools
        client.old_model = self.old_model

    def server_boundary_step(self, task):
        experts = self.expertise_map(task)
        log = self.synthesize(task, experts) if experts else {"skipped": "no classes"}
        self.old_model = copy.deepcopy(self.global_model).eval()
        for p in self.old_model.parameters():
            p.requires_grad_(False)
        return {"can": log}

    @torch.no_grad()
    def expertise_map(self, task):
        best = {}  # y -> (acc, client id)
        for cid, (model, _labels) in self.teachers().items():
            data = self.clients[cid].load_train_data(task=task).dataset
            model.eval()
            preds = torch.cat([model(normalise(data.X[i:i + 500]).to(self.device)).argmax(1).cpu()
                               for i in range(0, len(data.X), 500)])
            y = torch.as_tensor(data.Y).long()
            for c in torch.unique(y).tolist():
                acc = float((preds[y == c] == c).float().mean())
                if c not in best or acc > best[c][0]:
                    best[c] = (acc, cid)
        self.expertise_log.append({int(c): [a, int(k)] for c, (a, k) in best.items()})
        return {c: k for c, (a, k) in best.items()}

    def synthesize(self, task, experts):
        a = self.args
        lam = float(required(a, "can_lambda"))
        batch = int(required(a, "can_syn_batch"))
        ref_T = float(required(a, "can_ref_T"))
        gen = torch.Generator().manual_seed(int(a.seed) * 7919 + task)
        teachers = {cid: m.eval() for cid, (m, _) in self.teachers().items()}
        for m in teachers.values():
            for p in m.parameters():
                p.requires_grad_(False)
        server_model = copy.deepcopy(self.global_model).eval()
        for p in server_model.parameters():
            p.requires_grad_(False)
        ref = reset_weights(copy.deepcopy(self.global_model)).to(self.device)
        ref_opt = torch.optim.SGD(ref.parameters(), lr=float(required(a, "can_ref_lr")), momentum=0.9,
                                  weight_decay=1e-4)
        nz = 256  # Table 4: nz = 256 on every dataset
        G = CANGenerator(nz, self.img_size, a.num_classes).to(self.device)
        opt = torch.optim.Adam(G.parameters(), lr=float(required(a, "can_lr_g")))
        classes = torch.tensor(sorted(experts))
        expert_of = torch.tensor([experts[int(c)] for c in classes])
        xs, ys, losses = [], [], []

        def expert_logits(x, y_idx):
            out = None
            for cid in torch.unique(expert_of[y_idx]).tolist():
                sel = (expert_of[y_idx] == cid).nonzero().squeeze(1).to(self.device)
                o = teachers[cid](x[sel])
                out = o.new_zeros(len(x), o.size(1)) if out is None else out
                out = out.index_copy(0, sel, o)
            return out

        for r in range(int(required(a, "can_syn_rounds"))):
            G.train()
            for _ in range(int(required(a, "can_g_steps"))):
                y_idx = torch.randint(len(classes), (batch,), generator=gen)
                y = classes[y_idx].to(self.device)
                x = G(torch.randn(batch, nz, generator=gen).to(self.device), y)
                ref.eval()
                loss = (1 - lam) * F.cross_entropy(expert_logits(x, y_idx), y) + lam * gap_loss(ref(x), server_model(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
            losses.append(float(loss))
            xs.append(x.detach().half().cpu())
            ys.append(y.cpu())
            if r >= int(required(a, "can_warmup")):  # Pi: KD from the experts on the pool so far
                px, py = torch.cat(xs), torch.cat(ys)
                inv = {int(c): i for i, c in enumerate(classes)}
                ref.train()
                for _ in range(int(required(a, "can_kd_steps"))):
                    pick = torch.randint(len(px), (min(batch, len(px)),), generator=gen)
                    xb = px[pick].float().to(self.device)
                    with torch.no_grad():
                        t = expert_logits(xb, torch.tensor([inv[int(v)] for v in py[pick]]))
                    ref_opt.zero_grad()
                    kd(ref(xb), t, ref_T).backward()
                    ref_opt.step()
        self.pools[task] = (torch.cat(xs), torch.cat(ys))
        return {"generator_loss_per_round": losses, "pool_size": int(len(self.pools[task][1])),
                "experts": {int(c): int(k) for c, k in experts.items()}}
