"""PRO / PRO-MAX client (Nguyen et al., arXiv 2606.15695, Sec. 4, App. C-D).

Model: x -h_theta-> u (base, 512-d) -a_psi-> z -W-> logits; ``self.model.base`` is h_theta and
``self.model.head`` is Sequential(adapter, W) (built by PROServer).

Per local round (Alg. 1/2):
1. controlled-plasticity fit (Eq. 1): CE + lambda_prox * ||Pi_r(Theta) - Pi_r(Theta_g)||^2
   (+ lambda_aux * NT-Xent while the base is unfrozen); the base is trainable only in the
   first ``pro_plastic_rounds`` rounds of a task;
2. [PRO-MAX] drift of a cached calibration subset of the client's own data, transport per
   old class (Eq. 8), sampling from the locally aligned centres;
3. rehearsal (Eq. 3): base frozen; current real base features + pseudo-old features
   u = mu + gamma * sigma * eps inserted before the adapter, class-balanced sampler,
   CE on adapter + classifier only, no proximal term.

Values the paper does not give are required config keys without defaults (see
docs/FedDMS_baseline_registry.md, B12): adapter widths, fit/rehearsal epoch split, aux
projection head, PRO-MAX bandwidth tau_u.
"""

import torch
import torch.nn.functional as F
from flcore.clients.client_genreplay import clientGenReplay
from flcore.common.diagnostics import MEAN, STD
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

EPS = 1e-12  # shortcut: numerical guard for the transport ratio (paper's epsilon is unstated)


def required(args, key):
    if not hasattr(args, key) or getattr(args, key) is None:
        raise ValueError(f"PRO: config key '{key}' is required (not specified in the paper; no default)")
    return getattr(args, key)


def normalise(x_raw):
    """Deterministic test-style input from the raw [0,1] tensors (same quantisation as ToPILImage)."""
    return (x_raw.float().mul(255).to(torch.uint8).float().div(255) - MEAN) / STD


def nt_xent(v1, v2, tau):
    """Symmetric contrastive consistency loss of App. C.3 (sim = dot product of l2-normalised vectors)."""
    v1, v2 = F.normalize(v1, dim=1), F.normalize(v2, dim=1)
    logits = v1 @ v2.T / tau
    target = torch.arange(len(v1), device=v1.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))


def transport(u_before, drift, mu, k, tau_u):
    """Eq. 8: (Delta, q) from the k cached samples nearest to mu before the local update."""
    d = ((u_before - mu) ** 2).sum(1)
    nn_idx = torch.topk(d, min(k, len(d)), largest=False).indices
    alpha = torch.exp(-d[nn_idx] / (2 * tau_u ** 2))
    return (alpha.unsqueeze(1) * drift[nn_idx]).sum(0) / (alpha.sum() + EPS), float(alpha.sum())


def tensor_view(x, generator):
    """Second stochastic view: random crop (pad 4) + horizontal flip on the normalised batch."""
    n = x.size(0)
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i = torch.randint(0, 9, (n,), generator=generator)
    j = torch.randint(0, 9, (n,), generator=generator)
    flip = torch.rand(n, generator=generator) < 0.5
    h, w = x.shape[-2:]
    out = torch.stack([padded[k, :, i[k]:i[k] + h, j[k]:j[k] + w] for k in range(n)])
    out[flip] = out[flip].flip(-1)
    return out


class clientPRO(clientGenReplay):
    def __init__(self, args, id, train_data, **kwargs):
        super().__init__(args, id, train_data, **kwargs)
        self.round_in_task = 0
        self.memory = {}  # {class: (mu, sigma)} base-space memory broadcast by the server
        self.old_classes = []
        self.transport = {}  # PRO-MAX upload: {class: (delta, q)}
        self.local_seed = 0
        self.max_mode = bool(getattr(args, "pro_max", False))

    # ---------------------------------------------------------------- helpers
    def _optimizer(self, params):
        if str(self.args.optimizer).lower() == "sgd":
            return torch.optim.SGD(params, lr=self.learning_rate)
        return torch.optim.Adam(params, lr=self.learning_rate)

    @torch.no_grad()
    def base_features(self, x_raw, batch=500):
        self.model.eval()
        out = [self.model.base(normalise(x_raw[i:i + batch]).to(self.device)).float() for i in
               range(0, len(x_raw), batch)]
        return torch.cat(out) if out else torch.zeros(0, device=self.device)

    @torch.no_grad()
    def class_stats(self):
        """Per current class: (n, sum u, sum u*u) under the current (global) model, no gradients."""
        data = self.load_train_data(task=self.current_task).dataset
        u = self.base_features(data.X)
        y = torch.as_tensor(data.Y).long().to(self.device)
        return {int(c): (int((y == c).sum()), u[y == c].sum(0).double().cpu(), (u[y == c] ** 2).sum(0).double().cpu())
                for c in torch.unique(y)}

    # ------------------------------------------------------------------ train
    def train(self, task=None):
        loader = self.load_train_data(task=task)
        data = loader.dataset
        gen = torch.Generator().manual_seed(int(self.local_seed))
        self.model.to(self.device)
        plastic = self.round_in_task < int(required(self.args, "pro_plastic_rounds"))
        lam_prox = float(required(self.args, "pro_lambda_prox"))
        lam_aux = float(getattr(self.args, "pro_lambda_aux", 0.0)) if plastic else 0.0

        calib_idx = None
        if self.max_mode and self.old_classes:
            size = min(int(required(self.args, "pro_max_calib_size")), len(data))
            calib_idx = torch.randperm(len(data), generator=gen)[:size]
            u_before = self.base_features(data.X[calib_idx])

        # 1. controlled-plasticity fit
        if not plastic:
            for p in self.model.base.parameters():
                p.requires_grad_(False)
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        anchor = [p.detach().clone() for p in trainable]
        aux_head = None
        if lam_aux > 0:
            dims = list(required(self.args, "pro_aux_head"))
            layers, d_in = [], self._feature_dim()
            for d in dims[:-1]:
                layers += [torch.nn.Linear(d_in, d), torch.nn.ReLU()]
                d_in = d
            aux_head = torch.nn.Sequential(*layers, torch.nn.Linear(d_in, dims[-1])).to(self.device)
            trainable_opt = trainable + list(aux_head.parameters())
        else:
            trainable_opt = trainable
        opt = self._optimizer(trainable_opt)
        self.model.train()
        if not plastic:
            self.model.base.eval()  # a frozen encoder keeps its BN statistics too
        for _ in range(int(required(self.args, "pro_fit_epochs"))):
            for x, y in loader:
                if x.size(0) < 2:
                    continue
                x, y = x.to(self.device), y.to(self.device).long()
                opt.zero_grad()
                loss = self.loss(self.model(x), y)
                if lam_prox > 0:
                    loss = loss + lam_prox * sum(((p - a) ** 2).sum() for p, a in zip(trainable, anchor))
                if aux_head is not None:
                    x2 = tensor_view(x.cpu(), gen).to(self.device)
                    loss = loss + lam_aux * nt_xent(aux_head(self.model.base(x)), aux_head(self.model.base(x2)),
                                                    float(getattr(self.args, "pro_tau_ssl", 0.5)))
                loss.backward()
                opt.step()
        for p in self.model.base.parameters():
            p.requires_grad_(False)  # rehearsal never updates the base

        # 2. PRO-MAX local transport (Eq. 8)
        centres = {c: self.memory[c][0] for c in self.old_classes if c in self.memory}
        self.transport = {}
        if calib_idx is not None:
            u_after = self.base_features(data.X[calib_idx])
            drift = u_after - u_before
            k = int(required(self.args, "pro_max_neighbors"))
            tau_u = float(required(self.args, "pro_max_tau_u"))
            for c, mu in centres.items():
                delta, q = transport(u_before.cpu(), drift.cpu(), mu, k, tau_u)
                self.transport[c] = (delta, q)
                centres[c] = mu + delta

        # 3. class-balanced projected rehearsal (Eq. 3, App. C.7)
        u_cur = self.base_features(data.X).cpu()  # base is frozen in rehearsal, features fixed
        y_cur = torch.as_tensor(data.Y).long().cpu()
        head_params = list(self.model.head.parameters())
        opt = self._optimizer(head_params)
        per_class = int(required(self.args, "pro_pseudo_per_class"))
        gamma = float(required(self.args, "pro_gamma"))
        self.model.head.train()
        for _ in range(int(required(self.args, "pro_rehearsal_epochs"))):
            us, ys = [u_cur], [y_cur]
            for c, mu in centres.items():
                sigma = self.memory[c][1]
                us.append(mu + gamma * sigma * torch.randn(per_class, mu.numel(), generator=gen))
                ys.append(torch.full((per_class,), c, dtype=torch.long))
            u_all, y_all = torch.cat(us), torch.cat(ys)
            counts = torch.bincount(y_all)
            weights = 1.0 / counts[y_all].double()
            sampler = WeightedRandomSampler(weights, num_samples=len(y_all), replacement=True, generator=gen)
            for u, y in DataLoader(TensorDataset(u_all, y_all), batch_size=self.batch_size, sampler=sampler):
                opt.zero_grad()
                self.loss(self.model.head(u.to(self.device)), y.to(self.device)).backward()
                opt.step()
        for p in self.model.base.parameters():
            p.requires_grad_(True)
        self.train_time_cost["num_rounds"] += 1

    def _feature_dim(self):
        return next(m for m in self.model.head.modules() if isinstance(m, torch.nn.Linear)).in_features

    def set_memory(self, memory, old_classes):
        self.memory = {c: (mu.clone(), sd.clone()) for c, (mu, sd) in memory.items()}
        self.old_classes = list(old_classes)

