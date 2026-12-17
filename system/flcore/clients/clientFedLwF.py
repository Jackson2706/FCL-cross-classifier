import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from flcore.clients.clientbase import Client


class FedLwFClient(Client):
    def __init__(self, args, id, train_data, **kwargs):
        super().__init__(args, id, train_data, **kwargs)
        self.teacher_model = None
        self.lambda_dist = 1.0  # Balance weight (lambda_o in LwF paper)
        self.T = 2.0            # Temperature, T=2 recommended by LwF paper

    def train(self, task):
        """
        FedLwF Client Training Loop.
        """
        trainloader = self.load_train_data(task=task)
        self.model.to(self.device)
        self.model.train()

        # Setup Teacher for LwF (Knowledge Distillation)
        # Teacher is the Global Model from the END of the previous task
        if self.current_task > 0 and self.teacher_model is not None:
            self.teacher_model.to(self.device)
            self.teacher_model.eval()
            
            # Freeze teacher to save memory/compute
            for param in self.teacher_model.parameters():
                param.requires_grad = False

        for epoch in range(self.local_epochs):
            for x, y in trainloader:
                x, y = x.to(self.device), y.to(self.device)
                
                self.optimizer.zero_grad()
                
                # Forward pass student
                logits = self.model(x)
                
                # --- 1. New Task Loss (Cross Entropy) ---
                # LwF paper Eq (1): L_new = - y_n * log(y_hat_n)
                # Standard CE handles this. 
                # Note: In strict Class-IL, we mask logits or let CE handle the full vector 
                # if labels are global indices.
                loss_ce = self.loss(logits, y)

                loss_kd = torch.tensor(0., device=self.device)

                # --- 2. Old Task Loss (Knowledge Distillation) ---
                # LwF paper Eq (2): L_old(Y_o, Y_hat_o)
                if self.current_task > 0 and self.teacher_model is not None:
                    with torch.no_grad():
                        # Get recorded responses Y_o from original network
                        teacher_logits = self.teacher_model(x)
                    
                    loss_kd = old_class_kd(logits, teacher_logits, self.old_classes, self.T)

                # Total Loss
                # LwF Paper Fig 3: lambda * L_old + L_new + R
                loss = loss_ce + self.lambda_dist * loss_kd
                
                loss.backward()
                self.optimizer.step()


def old_class_kd(student, teacher, old_classes, temperature):
    """Gather the actual historical IDs before either distribution is normalized."""
    if not old_classes:
        return student.new_zeros(())
    return F.kl_div(F.log_softmax(student[:, old_classes] / temperature, dim=1),
                    F.softmax(teacher[:, old_classes].detach() / temperature, dim=1),
                    reduction="batchmean") * temperature ** 2
