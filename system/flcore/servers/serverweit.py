"""FedWeIT Algorithm 1. Only the masked body is aggregated."""
import copy
import random
import torch
from flcore.clients.clientweit import clientWeIT, lenet_body, sparse
from flcore.servers.serverbase import Server


class FedWeIT(Server):
    def __init__(self, args, times):
        super().__init__(args, times)
        if args.base_network != "lenet":
            raise ValueError("FedWeIT supports base_network=lenet")
        self.set_clients(clientWeIT)
        self.global_model = lenet_body().to(self.device).requires_grad_(False)
        for client in self.clients:
            client.initialize(copy.deepcopy(self.global_model))
        self.bank = []

    def train(self):
        fraction = self.args.server_sparsity if self.args.sparse_comm else 0
        shared = {k: layer.weight for k, layer in self.global_model.named_children()
                  if hasattr(layer, "weight")}
        for task in range(self.args.num_tasks):
            self.advance_baseline_task(task)
            sample = random.sample(self.bank, min(len(self.bank), self.num_join_clients))
            for client in self.clients:
                client.begin([weights for owner, weights in sample if owner != client.id])
            trained = set()
            for r in range(self.global_rounds):
                self._current_global_round = task * self.global_rounds + r
                self.selected_clients = self.select_clients()
                sums = {k: torch.zeros_like(w) for k, w in shared.items()}
                count = 0
                for client in self.selected_clients:
                    update = client.update(shared)
                    if update is None:
                        continue
                    trained.add(client.id)
                    count += 1
                    for k in sums:
                        sums[k].add_(update[k])
                if count:
                    for k, weight in shared.items():
                        weight.copy_(sparse(sums[k] / count, fraction))
                self.eval(task, self._current_global_round, flag="local")
            for client in self.clients:
                if client.id in trained:
                    adaptive = client.tasks[-1].adaptive
                    self.bank.append((client.id, {
                        k: torch.threshold(a.detach().abs(), self.args.lambda_l1, 0).mul(a.detach().sign()).cpu()
                        for k, a in adaptive.items()
                    }))
