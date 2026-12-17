"""CIFAR FedCIL with independent local AC-GANs and synthetic consolidation."""
import copy
import torch
from torch import nn, optim
from flcore.clients.clientfedcil import clientFedCIL
from flcore.servers.serverbase import Server
from flcore.trainmodel.FedCIL_models import WGAN


class CriticClassifier(nn.Module):
    def __init__(self, critic, classes):
        super().__init__()
        self.critic = critic
        self.classes = classes

    def forward(self, x):
        return self.critic(x)[2][:, :self.classes]


class serverFedCIL(Server):
    """
    FedCIL Server with WGAN Aggregation

    Responsibilities:
    1. Aggregate local generators from clients
    2. Train global generator on aggregated knowledge
    3. Distribute global generator to clients
    4. Coordinate continual learning across tasks
    """

    def __init__(self, args, times):
        super().__init__(args, times)

        self.Budget = []

        if self.dataset not in {"CIFAR10", "CIFAR100"}:
            raise ValueError("FedCIL requires a supported CIFAR critic and generator")
        if 'cifar' in self.dataset.lower():
            self.img_size = 32
            self.nz = 110 if 'cifar100' in self.dataset.lower() else 100
            self.nc = 3
            self.num_classes = 100 if 'cifar100' in self.dataset.lower() else 10
            self.c_channel_size = 64
            self.g_channel_size = 64
        # --- Initialize Global WGAN Generator ---

        # print(f"nz: {self.nz}")
        self.global_generator = self._create_wgan()

        # --- Optimizers ---
        self.lr = getattr(args, 'lr', 0.0001)
        self.lr_CIFAR = getattr(args, 'lr_CIFAR', 0.0002)
        self.beta1 = getattr(args, 'beta1', 0.5)
        self.beta2 = getattr(args, 'beta2', 0.999)
        self.weight_decay = getattr(args, 'weight_decay', 0.0)
        self.generator_lambda = getattr(args, 'generator_lambda', 10.0)
        self.mode='partial' if 'partial' in self.algorithm.lower() else 'all'

        # TODO Initialize ACGAN: Source output / Auxilary classifier.
        self._initialize_optimizers()

        # --- Training Parameters ---
        self.importance_of_new_task = getattr(args, 'importance_new_task', 0.5)
        self.generator_iterations = getattr(args, 'generator_iterations', 50)

        # Initialize clients
        self.set_clients(clientFedCIL)
        self.global_model = CriticClassifier(self.global_generator.critic, args.num_classes)
        for client in self.clients:
            client.set_local_generator(copy.deepcopy(self.global_generator))
            client.model = CriticClassifier(client.local_generator.critic, args.num_classes)

        # Track learned classes globally
        self.global_classes = []  # Changed to list for compatibility

        print(f"[Server] FedCIL initialized | Dataset: {self.dataset}, "
              f"ImgSize: {self.img_size}, nz: {self.nz}, Classes: {self.num_classes}")

    def _create_wgan(self):
        """
        Create WGAN generator
        This should import from your gan module
        """
        generator = WGAN(
            z_size=self.nz,
            image_size=self.img_size,
            image_channel_size=self.nc,
            c_channel_size=self.c_channel_size,
            g_channel_size=self.g_channel_size,
            dataset=self.dataset
        )
        return generator.to(self.device)

    def _initialize_optimizers(self):
        """Initialize optimizers for generator"""
        if self.global_generator is None:
            return

        # Initialize weights
        self.global_generator.apply(self._weights_init)

        # Create optimizers
        if 'cifar' in self.dataset.lower():
            optimizerD = optim.Adam(
                self.global_generator.critic.parameters(),
                lr=self.lr_CIFAR,
                betas=(self.beta1, self.beta2)
            )
            optimizerG = optim.Adam(
                self.global_generator.generator.parameters(),
                lr=self.lr_CIFAR,
                betas=(self.beta1, self.beta2)
            )
        else:
            optimizerD = optim.Adam(
                self.global_generator.critic.parameters(),
                lr=self.lr,
                weight_decay=self.weight_decay,
                betas=(self.beta1, self.beta2)
            )
            optimizerG = optim.Adam(
                self.global_generator.generator.parameters(),
                lr=self.lr,
                weight_decay=self.weight_decay,
                betas=(self.beta1, self.beta2)
            )

        self.global_generator.set_generator_optimizer(optimizerG)
        self.global_generator.set_critic_optimizer(optimizerD)
        self.global_generator.set_lambda(self.generator_lambda)

        # TODO Gausian Initialize

    def _weights_init(self, m):
        """Initialize network weights"""
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            m.weight.data.normal_(0.0, 0.02)
        elif classname.find('BatchNorm') != -1:
            m.weight.data.normal_(1, 0.02)
            m.bias.data.fill_(0)

    def train(self):
        for task in range(self.args.num_tasks):
            previous = self.global_classes
            self.advance_baseline_task(task)
            self.global_classes = sorted({int(y) for c in self.clients for y in c.classes_so_far})
            replay = copy.deepcopy(self.global_generator.generator).eval().requires_grad_(False) if task else None
            for client in self.clients:
                client.available_labels = self.global_classes
                client.available_labels_past = previous
                client.replay_generator = replay
            for r in range(self.global_rounds):
                self.selected_clients = self.select_clients()
                if not self.selected_clients:
                    continue
                step = task * self.global_rounds + r
                teacher = copy.deepcopy(self.global_generator).eval().requires_grad_(False)
                for client in self.selected_clients:
                    client.local_generator.load_state_dict(self.global_generator.state_dict())
                    client.set_server_generator(teacher)
                    client.glob_iter = step
                    client.train(task=task)
                self.receive_models()
                self.aggregate_generators()
                self.consolidate()
                for client in self.clients:
                    client.local_generator.load_state_dict(self.global_generator.state_dict())
                self.eval(task, step, flag="global")
            self.eval_task(task=task, glob_iter=task, flag="global")

    def consolidate(self):
        """Train on labeled images from uploaded generators, never on latent vectors."""
        sources = [c for c in self.selected_clients if c.classes_so_far and len(c.train_data)]
        if not sources:
            return
        self.global_generator.train()
        trainer = copy.copy(sources[0])
        trainer.local_generator = self.global_generator
        trainer.server_generator = None
        for step in range(self.generator_iterations):
            source = sources[step % len(sources)]
            source.local_generator.eval()
            with torch.no_grad():
                noise, labels, _ = source._generate_noise_with_classes(self.args.batch_size, source.classes_so_far)
                images = source.local_generator.generator(noise.to(self.device))
            trainer._train_wgan_step(images, labels, None, None, self.global_classes, self.global_classes)

    def receive_models(self):
        """Receive models from selected clients"""
        print(f"[Server] Receiving models from {len(self.selected_clients)} clients")

        self.uploaded_generators = []
        for client in self.selected_clients:
            if client.local_generator:
                self.uploaded_generators.append(client.local_generator)

    def aggregate_generators(self):
        """
        Aggregate generators from clients using FedAvg
        """
        if not self.uploaded_generators or not self.global_generator:
            print("[Server] No generators to aggregate")
            return

        print(f"[Server] Aggregating {len(self.uploaded_generators)} generators")

        # Aggregate generator parameters
        global_gen_dict = self.global_generator.generator.state_dict()

        for key in global_gen_dict.keys():
            if 'num_batches_tracked' in key:
                continue

            global_gen_dict[key] = torch.zeros_like(global_gen_dict[key])

            for gen in self.uploaded_generators:
                gen_dict = gen.generator.state_dict()
                global_gen_dict[key] += gen_dict[key] / len(self.uploaded_generators)

        self.global_generator.generator.load_state_dict(global_gen_dict)

        # Aggregate critic (discriminator) parameters
        global_critic_dict = self.global_generator.critic.state_dict()

        for key in global_critic_dict.keys():
            if 'num_batches_tracked' in key:
                continue

            global_critic_dict[key] = torch.zeros_like(global_critic_dict[key])

            for gen in self.uploaded_generators:
                critic_dict = gen.critic.state_dict()
                global_critic_dict[key] += critic_dict[key] / len(self.uploaded_generators)

        self.global_generator.critic.load_state_dict(global_critic_dict)

        print("[Server] Generator aggregation complete")
