import copy

from utils.data_utils import dataset_geometry
import torch
import torch.nn as nn
from flcore.clients.clientGLFC import GLFCClient, GradientEncodingNet
from flcore.servers.serverbase import Server


class GLFCServer(Server):
    def __init__(self, args, times):
        super().__init__(args, times)
        self.set_clients(GLFCClient)
        
        # Proxy Server Attributes for GLFC
        self.side = dataset_geometry(args.dataset)[0]
        self.proxy_data = [] # Stores reconstructed images
        self.proxy_labels = []
        self.best_old_model = None
        self.best_acc = -1
        
        # Gradient Encoding Net (Same as clients)
        self.gamma_net = GradientEncodingNet(args.num_classes).to(self.device)

    def reconstruct(self, gradients):
        # One prototype per message. The output bias gradient identifies the class.
        label = gradients[-1].argmin().view(1)
        side = self.side
        dummy = torch.randn(1, 3, side, side, device=self.device, requires_grad=True)
        opt = torch.optim.LBFGS([dummy], max_iter=1)

        def closure():
            opt.zero_grad()
            ce = nn.functional.cross_entropy(self.gamma_net(dummy), label)
            grads = torch.autograd.grad(ce, self.gamma_net.parameters(), create_graph=True)
            distance = sum((g - ref).square().sum() for g, ref in zip(grads, gradients))
            dummy.grad, = torch.autograd.grad(distance, dummy)
            return distance

        for _ in range(int(getattr(self.args, "glfc_proxy_steps", 10))):
            opt.step(closure)
        self.proxy_data.append(dummy.detach())
        self.proxy_labels.append(label)

    def select_best_model(self, candidates):
        """
        Evaluates historical global models on the reconstructed proxy data
        to find the one that retains old knowledge best.
        """
        if not self.proxy_data:
            return self.global_model

        best_model = None
        best_acc = -1
        
        # Helper to stack data
        data = torch.cat(self.proxy_data)
        labels = torch.cat(self.proxy_labels)
        
        for model in candidates:
            model.eval()
            with torch.no_grad():
                preds = model(data)
                acc = (preds.argmax(1) == labels).float().mean().item()
            
            if acc > best_acc:
                best_acc = acc
                best_model = model
                
        return best_model

    def train(self):
        history = []
        for task in range(self.args.num_tasks):
            old = sorted({int(y) for c in self.clients for y in c.classes_so_far}) if task else []
            if task:
                for client in self.clients:
                    for gradients in client.finish_task(self.global_model, self.gamma_net):
                        self.reconstruct(gradients)
                self.best_old_model = self.select_best_model(history)
            self.advance_baseline_task(task)
            new = {int(y) for c in self.clients for y in c.current_labels} - set(old)
            for client in self.clients:
                client.old_classes = old
                client.active = old + sorted(new)
                client.best_old_model = self.best_old_model
            for r in range(self.global_rounds):
                self.selected_clients = self.select_clients()
                self.send_models()
                for client in self.selected_clients:
                    client.train(task)
                self.receive_models()
                self.aggregate_parameters()
                self.eval(task, task * self.global_rounds + r, flag="global")
            history.append(copy.deepcopy(self.global_model).eval().requires_grad_(False))
