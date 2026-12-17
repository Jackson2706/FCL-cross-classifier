from flcore.clients.clientl2p import clientL2P
from flcore.servers.serveravg import FedAvg


class FedL2P(FedAvg):
    client_class = clientL2P
