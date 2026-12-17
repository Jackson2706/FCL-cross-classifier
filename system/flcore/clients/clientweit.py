"""FedWeIT, Yoon et al. (2021), Eqs. 1–2. Tasks have private heads."""
import torch
from torch import nn
from torch.utils.data import DataLoader
from flcore.clients.clientbase import Client


def lenet_body():
    return nn.Sequential(
        nn.Conv2d(3, 20, 5, padding=2), nn.ReLU(), nn.MaxPool2d(3, 2, 1),
        nn.Conv2d(20, 50, 5, padding=2), nn.ReLU(), nn.MaxPool2d(3, 2, 1),
        nn.AdaptiveAvgPool2d((8, 8)), nn.Flatten(),
        nn.Linear(3200, 800), nn.ReLU(), nn.Linear(800, 500), nn.ReLU(),
    )


def sparse(tensor, fraction):
    """Remove the smallest fraction by magnitude, including exact tie handling."""
    count = int(tensor.numel() * fraction)
    if not 0 <= fraction <= 1:
        raise ValueError("sparsity must be between zero and one")
    if not count:
        return tensor
    indices = tensor.abs().flatten().topk(count, largest=False).indices
    return tensor.flatten().scatter(0, indices, 0).view_as(tensor)


class Task(nn.Module):
    def __init__(self, body, classes, bank):
        super().__init__()
        self.bank = bank
        self.head = nn.Linear(500, classes)
        self.mask = nn.ParameterDict()
        self.adaptive = nn.ParameterDict()
        self.attention = nn.ParameterDict()
        self.bias = nn.ParameterDict()
        for key, layer in body.named_children():
            if hasattr(layer, "weight"):
                self.mask[key] = nn.Parameter(torch.ones_like(layer.bias))
                self.bias[key] = nn.Parameter(layer.bias.detach().clone())
                self.adaptive[key] = nn.Parameter(torch.zeros_like(layer.weight))
                self.attention[key] = nn.Parameter(torch.zeros(len(bank)))

    def masked(self, key, base):
        return base * self.mask[key].view(-1, *([1] * (base.ndim - 1)))

    def local(self, key, base):
        return self.masked(key, base) + self.adaptive[key]


class clientWeIT(Client):
    def initialize(self, body):
        self.model = body.to(self.device)
        self.model.requires_grad_(True)
        self.tasks = []
        self.optimizer = None
        self.learning_rate_decay = False

    def begin(self, bank):
        self.targets = []
        for old in self.tasks:
            old.requires_grad_(False)
            old.adaptive.requires_grad_(True)
            self.targets.append({
                k: old.local(k, self.model[int(k)].weight).detach()
                for k in old.mask
            })
        self.tasks.append(Task(self.model, self.args.num_classes, bank).to(self.device))
        parameters = [*self.model.parameters(), *(p for t in self.tasks for p in t.parameters())]
        optimizer = torch.optim.Adam if self.args.optimizer.lower() == "adam" else torch.optim.SGD
        self.optimizer = optimizer([p for p in parameters if p.requires_grad],
                                   lr=self.learning_rate, weight_decay=self.args.wd)

    def logits(self, x, task):
        state = self.tasks[task]
        params = {}
        for k in state.mask:
            w = state.local(k, self.model[int(k)].weight)
            for alpha, source in zip(state.attention[k], state.bank):
                w = w + alpha * source[k].to(self.device)
            params[k + ".weight"] = w
            params[k + ".bias"] = state.bias[k]
        return state.head(torch.func.functional_call(self.model, params, (x,)))

    def penalty(self):
        l1 = sum(m.abs().sum() for m in self.tasks[-1].mask.values())
        l1 += sum(a.abs().sum() for t in self.tasks for a in t.adaptive.values())
        retro = sum((old.local(k, self.model[int(k)].weight) - target).square().sum()
                    for old, targets in zip(self.tasks, self.targets)
                    for k, target in targets.items())
        return self.args.lambda_l1 * l1 + self.args.lambda_l2 * retro

    def update(self, shared):
        if not len(self.train_data) or not self.local_epochs:
            return None
        state = self.tasks[-1]
        with torch.no_grad():
            for k, value in shared.items():
                base = self.model[int(k)].weight
                base.copy_(torch.where(value != 0, value, base))
        loader = DataLoader(self.train_data, batch_size=self.batch_size, shuffle=True)
        for _ in range(self.local_epochs):
            for x, y in loader:
                self.optimizer.zero_grad(set_to_none=True)
                loss = self.loss(self.logits(x.to(self.device), -1), y.to(self.device))
                (loss + self.penalty()).backward()
                self.optimizer.step()
        fraction = self.args.client_sparsity if self.args.sparse_comm else 0
        return {k: sparse(state.masked(k, self.model[int(k)].weight).detach(), fraction)
                for k in state.mask}

    @torch.no_grad()
    def test_metrics(self, task):
        correct = total = 0
        for i in range(task + 1):
            for x, y in self.load_test_data(i):
                correct += int((self.logits(x.to(self.device), i).argmax(1) == y.to(self.device)).sum())
                total += len(y)
        return correct, total

    @torch.no_grad()
    def train_metrics(self, task):
        loss = total = 0
        for x, y in DataLoader(self.train_data, batch_size=self.batch_size):
            loss += float(self.loss(self.logits(x.to(self.device), task), y.to(self.device))) * len(y)
            total += len(y)
        return loss, total
