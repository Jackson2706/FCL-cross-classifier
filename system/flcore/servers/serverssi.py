import copy

from flcore.clients.clientssi import clientSSI
from flcore.servers.serveravg import FedAvg


class FedSSI(FedAvg):
    client_class = clientSSI

    def begin_task(self, task):
        anchor = copy.deepcopy(self.global_model).eval().requires_grad_(False)
        for client in self.clients:
            client.begin_task(anchor, task)
        super().begin_task(task)
