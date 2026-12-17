"""Client for FedAvg with optional generative replay (methods B01 / A01 / B03).

Local training is the historical client step (Adam, AMP, real CE +
lambda_rep * replay CE) without the robustness-scenario hook. The synthetic part of
each local round follows ``replay_mode`` (see flcore/common/replay.py).
"""

import copy
import statistics
import time

import torch
from flcore.clients.clientbase import Client
from flcore.common.replay import replay_plan, synthesize
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset


class ReplayDataset(Dataset):
    """Real items then synthetic ones; the third field is the real index or -1."""

    def __init__(self, real_dataset, syn_images, syn_labels):
        self.real_dataset, self.syn_images, self.syn_labels = real_dataset, syn_images, syn_labels
        self.real_len = len(real_dataset)

    def __len__(self):
        return self.real_len + len(self.syn_labels)

    def __getitem__(self, index):
        if index < self.real_len:
            item = self.real_dataset[index]
            return item[0], item[1], index
        return self.syn_images[index - self.real_len], self.syn_labels[index - self.real_len], -1


class clientGenReplay(Client):
    def __init__(self, args, id, train_data, **kwargs):
        super().__init__(args, id, train_data, **kwargs)
        self.nz = 256 if "cifar100" in args.dataset.lower() else 100
        self.generator = None
        self.replay_mode = str(getattr(args, "replay_mode", "matched"))
        self.replay_seed = None  # set by the server before each local round (matched mode)
        self.replay_weights = None  # {class: share}; None -> uniform over missing classes
        self.last_replay_plan = []

    def set_generator_parameters(self, global_generator):
        self.generator = copy.deepcopy(global_generator).to(self.device).eval()
        for p in self.generator.parameters():
            p.requires_grad = False

    def _loader(self, dataset):
        workers = int(getattr(self.args, "local_num_workers", 0))
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=len(dataset) > 0,  # empty shard: no batches
                          num_workers=workers, persistent_workers=workers > 0)

    def build_local_loader(self, train_data):
        self.last_replay_plan = []
        if self.generator is None or self.current_task == 0 or not getattr(self.args, "local_replay", True):
            return self._loader(train_data)
        plan = replay_plan(self.replay_mode, len(train_data), getattr(self.args, "replay_real_synth_ratio", "1:1"),
                           self.classes_so_far, self.current_labels, self.replay_weights)
        if not plan:
            return self._loader(train_data)
        self.last_replay_plan = plan
        seed = self.replay_seed if self.replay_mode == "matched" else None
        imgs, labels = synthesize(self.generator, plan, self.nz, self.device, seed=seed)
        return self._loader(ReplayDataset(train_data, imgs, labels))

    def train(self, task=None):
        train_loader = self.load_train_data(task=task)
        loader = self.build_local_loader(train_loader.dataset)
        self.model.train()
        self.model.to(self.device)
        start = time.time()
        scaler = GradScaler()
        separate = str(getattr(self.args, "local_loss_reduction", "separate")).lower() == "separate"
        replay_weight = float(getattr(self.args, "local_replay_weight", 1.0))
        round_losses = []
        for _ in range(self.local_epochs):
            for x, y, *rest in loader:
                if x.size(0) < 2:
                    continue  # train-mode BN at 1x1 spatial (ResNet layer4) rejects batch size 1
                x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
                self.optimizer.zero_grad()
                with autocast():
                    out = self.model(x)
                    if separate and rest:
                        syn = rest[0].to(self.device) < 0
                        loss = out.new_zeros(())
                        if (~syn).any():
                            loss = loss + self.loss(out[~syn], y[~syn])
                        if syn.any():
                            loss = loss + replay_weight * self.loss(out[syn], y[syn])
                    else:
                        loss = self.loss(out, y)
                round_losses.append(float(loss.detach()))
                scaler.scale(loss).backward()
                scaler.step(self.optimizer)
                scaler.update()
            if getattr(self, "learning_rate_scheduler", None):
                self.learning_rate_scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.train_time_cost["num_rounds"] += 1
        self.train_time_cost["total_cost"] += time.time() - start
        self.last_train_loss = statistics.mean(round_losses) if round_losses else None
