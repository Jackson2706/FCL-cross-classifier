import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from flcore.clients.clientMFCL import MFCLClient
from flcore.servers.serverbase import Server
from flcore.trainmodel.mfcl_utils import Generator, get_bn_statistics
from utils.data_utils import dataset_geometry


class MFCLServer(Server):
    def __init__(self, args, times):
        super().__init__(args, times)
        self.set_clients(MFCLClient)
        
        # Generator params
        self.z_dim = 100
        self.generator = Generator(z_dim=self.z_dim, img_channels=3,
                                   img_size=dataset_geometry(args.dataset)[0]).to(self.device)
        self.gen_optimizer = torch.optim.Adam(self.generator.parameters(), lr=0.001)
        self.gen_epochs = int(getattr(args, "gen_epochs", 100)) # "Eg" in Algo 1
        
        # Weights for Generator loss 
        self.w_div = 1.0
        self.w_bn = 10.0 # Often high in Data-free papers
        
        # To store old model for clients
        self.old_model = None
        self.label_map = torch.zeros(0, dtype=torch.long)

    def train_df_generator(self, num_discovered_classes):
        """
        Train Generator Data-Free on the Server (Algorithm 1 Line 17).
        """
        print(f"Server: Training Data-Free Generator for {self.gen_epochs} epochs...")
        self.global_model.eval()
        self.generator.train().requires_grad_(True)
        
        # Hooks for Batch Statistics Loss (Eq 3)
        # We need to capture the statistics of the global model on the synthetic data
        # AND compare them to the stored running_stats of the global model.
        bn_layers = [m for m in self.global_model.modules() if isinstance(m, nn.BatchNorm2d)]
        
        for epoch in range(self.gen_epochs):
            # 1. Sample Noise z
            batch_size = 32
            z = torch.randn(batch_size, self.z_dim, device=self.device)
            
            # 2. Generate Synthetic Data
            x_syn = self.generator(z)
            
            # 3. Generator Loss
            
            # --- L_CE (Eq 1) ---
            # Labels: argmax of first q dimensions of z [cite: 598]
            # Ensure q <= z_dim
            q = min(num_discovered_classes, self.z_dim)
            # z-dimension j stands for the j-th discovered class (was class id j, wrong under any class order)
            targets = self.label_map[:q].to(self.device)[torch.argmax(z[:, :q], dim=1)]
            
            # Associate statistics by module, since residual branches need not execute
            # in module registration order. Keep the graph for generator gradients.
            features = {}
            def capture(layer, inputs, output):
                features[layer] = inputs[0]

            hooks = [layer.register_forward_hook(capture) for layer in bn_layers]
            try:
                output_syn = self.global_model(x_syn)
            finally:
                for hook in hooks:
                    hook.remove()
            loss_ce = F.cross_entropy(output_syn, targets)
            p_avg = F.softmax(output_syn, dim=1).mean(0)
            loss_div = torch.sum(p_avg * p_avg.clamp_min(1e-8).log())
            loss_bn = 0.0
            for layer, feat in features.items():
                # Synthetic Batch Stats
                mu_syn = feat.mean([0, 2, 3])
                var_syn = feat.var([0, 2, 3], unbiased=False)
                
                # Real Stored Stats
                mu_real = layer.running_mean
                var_real = layer.running_var
                
                # Eq. 3, KL(real || synthetic) for diagonal Gaussian channels.
                real = var_real.clamp_min(1e-6)
                syn = var_syn.clamp_min(1e-6)
                loss_bn += 0.5 * ((syn / real).log() + (real + (mu_real - mu_syn).square()) / syn - 1).mean()
            loss_bn /= max(1, len(features))
            loss_g = loss_ce + self.w_div * loss_div + self.w_bn * loss_bn
            
            self.gen_optimizer.zero_grad()
            loss_g.backward(inputs=list(self.generator.parameters()))
            self.gen_optimizer.step()

    def train(self):
        """
        MFCL Main Training Loop [Algorithm 1].
        """
        for task in range(self.args.num_tasks):
            print(f"\n=== MFCL Task {task} ===")
            self.advance_baseline_task(task)
            
            # 1. Update Architecture if needed (e.g. expanding FC head)
            # Assuming global model has all heads pre-allocated or handles masking internally.
            
            # 2. Distribute Generator and Old Model to Clients
            # In base class, send_models() usually copies parameters.
            # We need to explicitly set the extra attributes on clients.
            for client in self.clients:
                client.generator = copy.deepcopy(self.generator) # Send G 
                client.old_model = copy.deepcopy(self.old_model) # Send F_t-1
                client.current_task = task
                client.label_map = self.label_map.clone()  # classes discovered before this task

            # 3. Federated Training Rounds
            for round in range(self.global_rounds):
                # Standard FedAvg steps
                self.selected_clients = self.select_clients()
                self.send_models() 
                
                # Note: Client.train() handles the specific MFCL losses
                for client in self.selected_clients:
                    client.train(task)
                
                self.receive_models()
                self.aggregate_parameters()
                
                self.eval(task, round, flag="global")

            # 4. End of Task: Server Operations 
            
            # a. Save Frozen Old Model (F_t-1)
            self.old_model = copy.deepcopy(self.global_model)
            for param in self.old_model.parameters():
                param.requires_grad = False
                
            for client in self.clients:  # classes of this task, in discovery order
                for c in torch.unique(torch.as_tensor(client.load_train_data(task=task).dataset.Y).long()).tolist():
                    if c not in self.label_map.tolist():
                        self.label_map = torch.cat([self.label_map, torch.tensor([c])])

            # b. Train Data-Free Generator (G)
            # "At the end of each task... server trains a generative model" [cite: 493]
            if task + 1 < self.args.num_tasks:
                self.train_df_generator(num_discovered_classes=len(self.label_map))
            
            # c. Freeze Generator
            # Usually we keep training it or reset? 
            # Paper Algo 1 line 18: "G.freezeModel()". 
            # Line 6: "G, F0 initialize()". It seems G is cumulative or re-trained.
            # Line 17 calls trainDFGenerator.
            # We will keep the state but freeze it for client usage in next task.
            for param in self.generator.parameters():
                param.requires_grad = False