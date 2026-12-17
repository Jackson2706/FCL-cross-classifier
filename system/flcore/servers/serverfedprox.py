from flcore.clients.clientfedprox import clientProx
from flcore.servers.serveravg import FedAvg


class FedProx(FedAvg):
    client_class = clientProx
