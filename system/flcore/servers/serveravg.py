from flcore.clients.clientavg import clientAVG
from flcore.servers.serverbase import Server


class FedAvg(Server):
    client_class = clientAVG

    def __init__(self, args, times):
        super().__init__(args, times)

        self.set_clients(self.client_class)

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")

        # self.load_model()
        self.Budget = []

    def begin_task(self, task):
        self.advance_baseline_task(task)

    def train(self):
        for task in range(self.args.num_tasks):
            print(f"\n================ Current Task: {task} =================")
            self.begin_task(task)
            for i in range(self.global_rounds):
                glob_iter = i + self.global_rounds * task
                self._current_global_round = glob_iter
                self.selected_clients = self.select_clients()
                if not self.selected_clients:
                    continue
                for client in self.selected_clients:
                    client.train(task=task)
                self.receive_models()
                if getattr(self.args, "teval", False):
                    self.receive_grads()
                self.aggregate_parameters()
                self.send_models()
                self.eval(task=task, glob_iter=glob_iter, flag="global")
