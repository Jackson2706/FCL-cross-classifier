import copy
import time

import torch
from flcore.clients.clientbase import Client


class clientSSI(Client):
    """
    FedSSI client implementing surrogate model update (Eq. 5),
    parameter contribution estimation (Eq. 6),
    and target model training with surrogate regularization (Eq. 2).
    """

    def __init__(self, args, id, train_data, **kwargs):
        super().__init__(args, id, train_data, **kwargs)
        self.lambda_q = float(getattr(args, "lambda_q", 0.5))
        self.alpha = float(getattr(args, "ssi_alpha", getattr(args, "alpha", 1.0)))
        # self.num_tasks = args.num_tasks
        self.v_model = self._init_surrogate_model()  # surrogate model v_k
        self.param_contrib = {}  # s_k^t
        self.param_importance = {}  # Ω_k^t

    def _init_surrogate_model(self):
        """Initialize the surrogate model v_k as a copy of the base model."""
        v_model = copy.deepcopy(self.model)
        self.clone_model(self.model, v_model)
        return v_model

    def begin_task(self, anchor, task):
        if task:
            eps = float(getattr(self.args, "ssi_eps", 1e-3))
            for name, param in self.v_model.named_parameters():
                displacement = param.detach() - self.start[name]
                importance = self.param_contrib[name].clamp_min(0) / (displacement.square() + eps)
                self.param_importance[name] = self.param_importance.get(name, 0) + importance
        self.anchor = anchor
        self.start = {k: v.detach().clone() for k, v in self.v_model.named_parameters()}
        self.param_contrib = {k: torch.zeros_like(v) for k, v in self.start.items()}

    def train(self, task=None):
        start = time.time()
        loader = self.load_train_data(task=task)
        anchor = dict(self.anchor.named_parameters())
        self.model.train()
        self.v_model.train()
        q = (1 - self.lambda_q) / (2 * self.lambda_q)
        for _ in range(self.local_epochs):
            for x, y in loader:
                x, y = x.to(self.device), y.long().to(self.device)
                self.v_model.zero_grad()
                self.loss(self.v_model(x), y).backward()
                # Integrate negative loss gradient along the surrogate update path.
                with torch.no_grad():
                    for name, param in self.v_model.named_parameters():
                        if param.grad is not None:
                            delta = -self.learning_rate * (param.grad + 2 * q * (param - anchor[name]))
                            self.param_contrib[name].addcmul_(param.grad, delta, value=-1)
                            param.add_(delta)
                self.optimizer.zero_grad()
                loss = self.loss(self.model(x), y)
                for name, param in self.model.named_parameters():
                    if name in self.param_importance:
                        loss = loss + self.alpha * (self.param_importance[name] * (param - anchor[name]).square()).sum()
                loss.backward()
                self.optimizer.step()
        if self.learning_rate_decay:
            self.learning_rate_scheduler.step()
        self.train_time_cost["num_rounds"] += 1
        self.train_time_cost["total_cost"] += time.time() - start
