"""Re-Fed+ with a private bounded cache and personalized informative model."""
import copy
import time

import torch
from flcore.clients.clientbase import Client
from torch.utils.data import ConcatDataset, DataLoader


class clientReFedPlus(Client):
    def __init__(self, args, id, train_data, **kwargs):
        super().__init__(args, id, train_data, **kwargs)
        self.cached_samples = []
        self.pim_model = None
        self.max_cache_size = int(getattr(args, "cache_size", 200))

    def refresh_cache(self, global_model, task):
        """Score only the just-completed shard and prior retained examples."""
        if self.max_cache_size <= 0:
            return
        data = self.load_train_data(task=task).dataset
        candidates = self.cached_samples + [(x.detach().cpu().clone(), torch.as_tensor(y).detach().cpu().clone()) for x, y in data]
        if not candidates:
            return
        if self.pim_model is None:
            self.pim_model = copy.deepcopy(global_model).to(self.device)
        model = self.pim_model.eval()  # fixed BN statistics for independent example gradients
        lam = float(getattr(self.args, "lambda_param", 0.5))
        if not 0 < lam <= 1:
            raise ValueError("lambda_param must be in (0, 1]")
        q = (1 - lam) / (2 * lam)
        params = [p for p in model.parameters() if p.requires_grad]
        anchor = [p.detach() for p in global_model.parameters() if p.requires_grad]
        opt = torch.optim.SGD(params, lr=float(getattr(self.args, "pim_lr", 0.01)))
        scores = torch.zeros(len(candidates), device=self.device)
        for step in range(1, int(getattr(self.args, "pim_iterations", 5)) + 1):
            for indices in torch.randperm(len(candidates)).split(self.batch_size):
                rows = [candidates[i] for i in indices.tolist()]
                x = torch.stack([r[0] for r in rows]).to(self.device)
                y = torch.tensor([r[1] for r in rows], device=self.device)
                losses = torch.nn.functional.cross_entropy(model(x), y, reduction="none")
                for idx, loss in zip(indices.tolist(), losses):
                    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
                    scores[idx] += sum(g.square().sum() for g in grads if g is not None) / step
                opt.zero_grad()
                objective = losses.mean() + q * sum((p - a).square().sum() for p, a in zip(params, anchor))
                objective.backward()
                opt.step()
        keep = scores.topk(min(self.max_cache_size, len(candidates))).indices.tolist()
        self.cached_samples = [candidates[i] for i in keep]

    def train(self, task=None):
        start = time.time()
        data = self.load_train_data(task=task).dataset
        joint = ConcatDataset([data, self.cached_samples])
        loader = DataLoader(joint, batch_size=self.batch_size, shuffle=bool(len(joint)))
        self.model.train()
        for _ in range(self.local_epochs):
            for x, y in loader:
                if len(x) < 2:
                    continue
                self.optimizer.zero_grad()
                self.loss(self.model(x.to(self.device)), y.long().to(self.device)).backward()
                self.optimizer.step()
        if self.learning_rate_decay:
            self.learning_rate_scheduler.step()
        self.train_time_cost["num_rounds"] += 1
        self.train_time_cost["total_cost"] += time.time() - start
