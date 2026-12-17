from flcore.clients.clientrefedplus import clientReFedPlus
from flcore.servers.serveravg import FedAvg


class ReFedPlus(FedAvg):
    client_class = clientReFedPlus

    def begin_task(self, task):
        if task:
            for client in self.clients:
                client.refresh_cache(self.global_model, task - 1)
        super().begin_task(task)
