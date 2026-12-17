import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader
from flcore.clients.clientbase import Client


class GradientEncodingNet(nn.Module):
    """
    A shallow LeNet-like network used for encoding prototypes into gradients
    for the Proxy Server to reconstruct.
    """
    def __init__(self, num_classes):
        super(GradientEncodingNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = F.adaptive_avg_pool2d(x, 5).flatten(1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
    
class GLFCClient(Client):
    def __init__(self, args, id, train_data, **kwargs):
        super().__init__(args, id, train_data, **kwargs)
        
        self.exemplar_memory = []
        self.memory_per_class = int(getattr(args, "memory_per_class", 20))
        self.best_old_model = None
        self.old_classes = []
        self.active = []

    def finish_task(self, model, encoder):
        """Use the known task boundary. Keep nearest-to-mean local rows per class."""
        data = self.load_train_data(task=self.current_task).dataset
        groups = {}
        model.eval()
        with torch.no_grad():
            for x, y in DataLoader(data, batch_size=self.batch_size):
                features = F.normalize(model.base(x.to(self.device)).flatten(1), dim=1).cpu()
                for image, label, feature in zip(x, y, features):
                    groups.setdefault(int(label), []).append((image.clone(), label.clone(), feature.clone()))
        for rows in groups.values():
            features = torch.stack([r[2] for r in rows])
            order = (features - features.mean(0)).square().sum(1).argsort().tolist()
            self.exemplar_memory.extend(rows[i][:2] for i in order[:self.memory_per_class])
            image, label, _ = rows[order[0]]
            x = image.unsqueeze(0).to(self.device)
            x = x + 0.1 * torch.randn_like(x)
            loss = F.cross_entropy(encoder(x), label.view(1).long().to(self.device))
            yield tuple(g.detach() for g in torch.autograd.grad(loss, encoder.parameters()))

    def train(self, task=None):
        start = time.time()
        data = self.load_train_data(task=task).dataset
        joint = ConcatDataset([data, self.exemplar_memory])
        loader = DataLoader(joint, batch_size=self.batch_size, shuffle=bool(len(joint)))
        self.model.train()
        ids = torch.tensor(self.active, device=self.device)
        labels = torch.full((self.num_classes,), -1, device=self.device, dtype=torch.long)
        labels[ids] = torch.arange(len(ids), device=self.device)
        n_old = len(self.old_classes)
        for _ in range(self.local_epochs):
            for x, y in loader:
                if len(x) < 2:
                    continue
                x, y = x.to(self.device), labels[y.long().to(self.device)]
                logits = self.model(x)[:, ids]
                ce = F.cross_entropy(logits, y, reduction="none")
                grad = 1 - logits.detach().softmax(1).gather(1, y[:, None]).flatten()
                weights = torch.ones_like(grad)
                for group in (y < n_old, y >= n_old):
                    if group.any():
                        weights[group] = grad[group] / grad[group].mean().clamp_min(1e-8)
                loss = (weights * ce).mean()
                if n_old:
                    with torch.no_grad():
                        targets = F.one_hot(y, len(ids)).float()
                        targets[:, :n_old] = self.best_old_model(x)[:, ids[:n_old]].softmax(1)
                        # Eq. 5 reverse KL needs positive normalized targets.
                        targets = F.normalize(targets.clamp_min(1e-8), p=1, dim=1)
                    log_probs = logits.log_softmax(1)
                    rd = (log_probs.exp() * (log_probs - targets.log())).sum(1).mean()
                    loss = 0.5 * (loss + rd)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
        self.train_time_cost["num_rounds"] += 1
        self.train_time_cost["total_cost"] += time.time() - start
