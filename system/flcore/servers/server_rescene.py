"""ReSCENE (B11; Kang et al., arXiv 2609.38833): server-side surrogate replay. Reference
table only: by default the surrogates are initialised from real client images and uploaded.

Per round (Alg. 1): every client condenses each of its current classes into IPC
surrogates by distribution matching under the received global model (Eq. 1: mean feature +
mean logit matching, expectation over parameters perturbed inside a ball of radius rho)
and uploads them; nothing is trained on the clients. The server adds them to the task pool
S_t and trains the global model for ``rescene_server_epochs`` epochs on B_{0:t-1} U S_t with
square-root class sampling (n_c^alpha) and logit adjustment CE(f + tau log pi) (App. D.5),
SGD with cosine annealing. At the task end, temporal herding (Eq. 2) keeps B surrogates per
class, targeting the mean normalised feature of the last ceil(lambda R) rounds.
"""

import copy
import math

import torch
import torch.nn.functional as F
from flcore.clients.client_pro import normalise, required
from flcore.common.ssl import tensor_view
from flcore.servers.server_genreplay import GenReplayServer
from flcore.clients.client_genreplay import clientGenReplay


def perturbed(model, rho, gen, out=None):
    """theta + noise, noise ~ N(0, I) projected onto the ball of radius rho. ``out``: a copy
    of ``model`` to overwrite (saves a deepcopy per step); noise is drawn on ``gen``'s device."""
    m = copy.deepcopy(model) if out is None else out
    noise = [torch.randn(p.shape, generator=gen, device=gen.device) for p in model.parameters()]
    norm = torch.sqrt(sum((n.float() ** 2).sum() for n in noise))
    scale = min(1.0, rho / float(norm))
    with torch.no_grad():
        for q, p, n in zip(m.parameters(), model.parameters(), noise):
            q.copy_(p + n.to(p.device) * scale)
    return m


def herding(z, target, budget):
    """Eq. 2: greedily pick rows of z (unit features) whose running mean is closest to target."""
    chosen, total = [], torch.zeros_like(target)
    free = torch.ones(len(z), dtype=torch.bool, device=z.device)
    for ell in range(1, min(budget, len(z)) + 1):
        dist = ((target - (total + z) / ell) ** 2).sum(1)
        dist[~free] = float("inf")
        i = int(dist.argmin())
        chosen.append(i)
        free[i] = False
        total = total + z[i]
    return torch.tensor(chosen, dtype=torch.long)


class clientReSCENE(clientGenReplay):
    def __init__(self, args, id, train_data, **kwargs):
        super().__init__(args, id, train_data, **kwargs)
        self.local_seed = 0
        self.upload = None  # (surrogates normalised, labels)

    def train(self, task=None):
        """Distribution-matching condensation (Eq. 1); the received model stays fixed."""
        a = self.args
        data = self.load_train_data(task=task).dataset
        x_real = normalise(data.X)
        y = torch.as_tensor(data.Y).long()
        gen = torch.Generator().manual_seed(int(self.local_seed))
        ipc, steps = int(required(a, "rescene_ipc")), int(required(a, "rescene_dm_steps"))
        rho, lr = float(required(a, "rescene_rho")), float(required(a, "rescene_dm_lr"))
        model = self.model.to(self.device).eval()
        noise_gen = torch.Generator(device=self.device).manual_seed(int(self.local_seed))
        m = copy.deepcopy(model).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        xs, ys = [], []
        for c in torch.unique(y).tolist():
            real = x_real[y == c]
            init = real[torch.randperm(len(real), generator=gen)[:ipc]].clone()  # real-image init (FedDM)
            syn = init.to(self.device).requires_grad_(True)
            opt = torch.optim.SGD([syn], lr=lr, momentum=float(required(a, "rescene_dm_momentum")))
            real_d = real.to(self.device)
            for _ in range(steps):
                perturbed(model, rho, noise_gen, out=m)
                with torch.no_grad():
                    h_r = m.base(real_d)
                    f_r = m.head(h_r)
                h_s = m.base(syn)
                f_s = m.head(h_s)
                loss = ((h_s.mean(0) - h_r.mean(0)) ** 2).sum() + ((f_s.mean(0) - f_r.mean(0)) ** 2).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
            xs.append(syn.detach().cpu())
            ys.append(torch.full((len(init),), c, dtype=torch.long))
        self.upload = (torch.cat(xs), torch.cat(ys)) if xs else None
        self.train_time_cost["num_rounds"] += 1


class ReSCENEServer(GenReplayServer):
    client_class = clientReSCENE

    def __init__(self, args, times):
        if bool(getattr(args, "generator_replay", False)) or float(getattr(args, "consolidation_kd_weight", 0)) != 0:
            raise ValueError("ReSCENE runs without generator replay and consolidation KD")
        super().__init__(args, times)
        self.buffer_x, self.buffer_y = [], []  # B_{0:t-1}
        self.pool = []  # current task: (x, y, round)
        self.round_in_task = 0

    def _prepare_client(self, client, task, round_in_task, global_round):
        super()._prepare_client(client, task, round_in_task, global_round)
        client.local_seed = self._replay_seed(client.id, global_round)
        self.round_in_task = round_in_task

    def aggregate_parameters(self):
        """No FedAvg (clients do not train): collect surrogates, then server training."""
        for client in self.selected_clients:
            if client.upload is not None:
                self.pool.append((*client.upload, self.round_in_task))
        self.server_train()

    def training_set(self):
        xs = self.buffer_x + [x for x, _, _ in self.pool]
        ys = self.buffer_y + [y for _, y, _ in self.pool]
        return torch.cat(xs), torch.cat(ys)

    def server_train(self):
        a = self.args
        x, y = self.training_set()
        counts = torch.bincount(y, minlength=a.num_classes).double()
        prior = counts / counts.sum()
        log_prior = torch.where(prior > 0, prior.log(), torch.full_like(prior, -1e9)).float().to(self.device)
        alpha, tau = float(required(a, "rescene_sample_alpha")), float(required(a, "rescene_logit_tau"))
        w_class = counts.pow(alpha)
        weights = (w_class / counts.clamp_min(1))[y]  # P(class) proportional to n_c^alpha, uniform within class
        epochs, bs = int(required(a, "rescene_server_epochs")), int(required(a, "rescene_server_batch"))
        steps_per_epoch = max(1, math.ceil(len(y) / bs))
        model = self.global_model.to(self.device)
        opt = torch.optim.SGD(model.parameters(), lr=float(required(a, "rescene_server_lr")), momentum=0.9,
                              weight_decay=5e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
        gen = torch.Generator().manual_seed(int(a.seed) * 15485863 + len(y))
        model.train()
        for _ in range(epochs * steps_per_epoch):
            idx = torch.multinomial(weights, bs, replacement=True, generator=gen)
            xb = tensor_view(x[idx], gen).to(self.device)  # crop + flip, as the clients' augmentation
            loss = F.cross_entropy(model(xb) + tau * log_prior, y[idx].to(self.device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

    def server_boundary_step(self, task):
        a = self.args
        budget, lam = int(required(a, "rescene_buffer_per_class")), float(required(a, "rescene_temporal_fraction"))
        R = self.global_rounds
        recent = set(range(R - math.ceil(lam * R), R))
        x = torch.cat([p[0] for p in self.pool])
        y = torch.cat([p[1] for p in self.pool])
        r = torch.cat([torch.full((len(p[1]),), p[2]) for p in self.pool])
        model = self.global_model.eval()
        with torch.no_grad():
            z = torch.cat([model.base(x[i:i + 500].to(self.device)).float().cpu() for i in range(0, len(x), 500)])
        z = F.normalize(z, dim=1).to(self.device)  # herding on the GPU (B up to 1000 greedy steps per class)
        kept = {}
        for c in torch.unique(y).tolist():
            members = (y == c).nonzero().squeeze(1)
            win = members[torch.tensor([int(v) in recent for v in r[members]], dtype=torch.bool)]
            if len(win) == 0:  # no upload in the window: use the latest round present
                win = members[r[members] == r[members].max()]
            sel = members[herding(z[members], z[win].mean(0), budget).cpu()]
            self.buffer_x.append(x[sel])
            self.buffer_y.append(y[sel])
            kept[int(c)] = int(len(sel))
        self.pool = []
        return {"rescene_buffer_per_class": kept}
