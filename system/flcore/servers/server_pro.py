"""PRO / PRO-MAX server (B12a / B12b; Nguyen et al., arXiv 2606.15695, App. C.4).

Built on the clean GenReplay framework with the generator off (the B01 path), so it
shares task loading, the protocol checks, explicit global evaluation and run records.
The server only aggregates (FedAvg weighted by sample count, Eq. 6), refreshes the
base-space memory at the end of each task (Eq. 7), and for PRO-MAX aligns old
memories by confidence-weighted transport after each round (Eq. 9). It runs no
gradient-based optimisation.

The shared self-supervised warm-up (App. C.1/D.7) is not implemented. Its objective is
unspecified for images, and whether to apply it to every method is a researcher
decision, so ``pro_warmup_rounds`` must be 0.
"""

import torch
from flcore.clients.client_pro import clientPRO, required
from flcore.servers.server_genreplay import GenReplayServer


def build_head(feature_dim, widths, num_classes):
    layers, d_in = [], feature_dim
    for d in widths:
        layers += [torch.nn.Linear(d_in, int(d)), torch.nn.ReLU()]
        d_in = int(d)
    return torch.nn.Sequential(torch.nn.Sequential(*layers), torch.nn.Linear(d_in, num_classes))


class PROServer(GenReplayServer):
    client_class = clientPRO

    def __init__(self, args, times):
        if bool(getattr(args, "generator_replay", False)) or float(getattr(args, "consolidation_kd_weight", 0)) != 0:
            raise ValueError("PRO runs without generator replay and without consolidation KD")
        if int(getattr(args, "pro_warmup_rounds", 0)) != 0:
            raise NotImplementedError("PRO shared warm-up is not implemented (researcher decision pending)")
        feature_dim = args.model.head.in_features if isinstance(args.model.head, torch.nn.Linear) else None
        if feature_dim is None:
            raise ValueError("PRO expects BaseHeadSplit with a linear head to replace")
        args.model.head = build_head(feature_dim, list(required(args, "pro_adapter_widths")), args.num_classes).to(
            args.device)
        super().__init__(args, times)
        self.memory = {}  # {class: (mu, sigma)} float32 CPU tensors
        self.max_mode = bool(getattr(args, "pro_max", False))
        self.var_floor = float(required(args, "pro_var_floor"))

    def _prepare_client(self, client, task, round_in_task, global_round):
        super()._prepare_client(client, task, round_in_task, global_round)
        client.round_in_task = round_in_task
        client.local_seed = self._replay_seed(client.id, global_round)
        old = sorted(c for c in self.memory if c not in set(int(x) for x in client.current_labels))
        client.set_memory(self.memory, old)

    def aggregate_parameters(self):
        super().aggregate_parameters()
        if not self.max_mode:
            return
        moves = {}
        for client in self.selected_clients:  # Eq. 9: confidence-weighted transport
            for c, (delta, q) in client.transport.items():
                num, den = moves.get(c, (torch.zeros_like(delta), 0.0))
                moves[c] = (num + q * delta, den + q)
        for c, (num, den) in moves.items():
            mu, sigma = self.memory[c]
            self.memory[c] = (mu + num / (den + 1e-12), sigma)

    def boundary(self, task, global_round):
        self._refresh_memory()
        super().boundary(task, global_round)

    @torch.no_grad()
    def _refresh_memory(self):
        """Eq. 7: clients recompute current-class statistics under the aggregated global model."""
        totals = {}
        for client in self.clients:
            client.set_parameters(self.global_model)
            for c, (n, s1, s2) in client.class_stats().items():
                if n == 0:
                    continue
                N, S1, S2 = totals.get(c, (0, 0.0, 0.0))
                totals[c] = (N + n, S1 + s1, S2 + s2)
        for c, (n, s1, s2) in totals.items():
            mu, m2 = s1 / n, s2 / n
            var = torch.clamp(m2 - mu * mu, min=self.var_floor)
            self.memory[c] = (mu.float(), var.sqrt().float())
        self.memory_bytes = sum(2 * mu.numel() * 4 + 8 for mu, _ in self.memory.values())
