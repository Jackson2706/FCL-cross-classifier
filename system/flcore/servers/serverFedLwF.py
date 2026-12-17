import copy

import torch
from flcore.clients.clientFedLwF import FedLwFClient
from flcore.servers.serverbase import Server


class FedLwFServer(Server):
    def __init__(self, args, times):
        super().__init__(args, times)
        self.set_clients(FedLwFClient)
        
        # This will store the global model from the previous task
        self.teacher_model = None 

    def train(self):
        """
        FedLwF Main Training Loop.
        """
        for task in range(self.args.num_tasks):
            print(f"\n=== FedLwF Task {task} ===")
            old = sorted({int(y) for c in self.clients for y in c.classes_so_far})
            self.advance_baseline_task(task)
            if task:
                for client in self.clients:
                    client.teacher_model = self.teacher_model
                    client.old_classes = old

            # 2. Federated Training Rounds
            for round in range(self.global_rounds):
                self.selected_clients = self.select_clients()
                
                # Send current global model (Student) to clients for training
                self.send_models() 
                
                for client in self.selected_clients:
                    client.train(task=task)
                
                self.receive_models()
                self.aggregate_parameters()
                
                self.eval(task, round, flag="global")
            
            # 3. End of Task: Update Teacher
            # The current Global Model becomes the Teacher for the NEXT task
            print(f"Snapshotting Global Model as Teacher for next task...")
            self.teacher_model = copy.deepcopy(self.global_model)
            
            # Optional: Save to disk to save memory if models are large
            # torch.save(self.teacher_model, f"teacher_task_{task}.pt")