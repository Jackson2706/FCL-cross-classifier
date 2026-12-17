import torch
from flcore.clients.clientfednova import clientNova
from flcore.servers.serveravg import FedAvg


class FedNova(FedAvg):
    client_class = clientNova

    @torch.no_grad()
    def aggregate_parameters(self):
        """FedNova with unit coefficients per optimizer step (plain local SGD)."""
        steps = {c.id: c.train_steps for c in self.selected_clients}
        updates = [(w, steps[i], m) for i, w, m in
                   zip(self.uploaded_ids, self.uploaded_weights, self.uploaded_models, strict=True)
                   if steps[i] > 0 and w > 0]
        if not updates:
            return
        mass = sum(w for w, _, _ in updates)
        tau = sum(w * t for w, t, _ in updates) / mass
        params = [model.parameters() for _, _, model in updates]
        for global_param, *local in zip(self.global_model.parameters(), *params, strict=True):
            delta = torch.zeros_like(global_param)
            for (weight, count, _), param in zip(updates, local):
                delta.add_(param.to(global_param.device) - global_param, alpha=weight * tau / (mass * count))
            global_param.add_(delta)
