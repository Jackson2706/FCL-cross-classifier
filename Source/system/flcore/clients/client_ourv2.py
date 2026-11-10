import copy
import time
import statistics

import torch
from flcore.clients.clientbase import Client
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset


def _parse_replay_ratio(value):
    """Parse a "real:synthetic" ratio string like "1:2" into (real, synth) positive floats.

    Raises ValueError for malformed input, zero, or negative components.
    """
    if not isinstance(value, str):
        raise ValueError('Replay ratio must be a "real:synthetic" string.')

    parts = value.split(":")
    if len(parts) != 2 or not all(part.strip() for part in parts):
        raise ValueError('Replay ratio must have exactly two values formatted as "real:synthetic".')

    try:
        real, synth = (float(part.strip()) for part in parts)
    except ValueError as exc:
        raise ValueError("Replay ratio components must be positive numbers.") from exc

    if not torch.isfinite(torch.tensor([real, synth])).all() or real <= 0 or synth <= 0:
        raise ValueError("Replay ratio components must be positive finite numbers.")

    return real, synth


class ReplayDataset(Dataset):
    def __init__(self, real_dataset, syn_images, syn_labels):
        self.real_dataset = real_dataset
        self.syn_images = syn_images
        self.syn_labels = syn_labels
        self.real_len = len(real_dataset)

    def __len__(self):
        return self.real_len + len(self.syn_labels)

    def __getitem__(self, index):
        if index < self.real_len:
            # Return real data: (img, label) or (img, label, idx)
            item = self.real_dataset[index]
            # Ensure consistent return length (image, label, dummy_index)
            img, label = item[0], item[1]
            return img, label, index
        else:
            syn_idx = index - self.real_len
            img = self.syn_images[syn_idx]
            label = self.syn_labels[syn_idx]
            # Synthetic index is flagged as -1
            return img, label, -1

class clientOursV2(Client):
    def __init__(self, args, id, train_data, **kwargs):
        super().__init__(args, id, train_data, **kwargs)
        self.img_size = 32 if 'cifar' in args.dataset.lower() else 224
        self.nz = 256 if 'cifar100' in args.dataset.lower() else 100
        self.generator = None

    def set_generator_parameters(self, global_generator):
        self.generator = copy.deepcopy(global_generator).to(self.device).eval()
        for param in self.generator.parameters():
            param.requires_grad = False

    def train(self, task=None):
        # 1. Load data nhẹ nhàng
        train_loader = self.load_train_data(task=task)
        scenario = getattr(self, "robustness_scenario", None)
        if scenario is not None and scenario.enabled:
            attacked_data = scenario.adapt_dataset(
                self.id, train_loader.dataset, self.current_task if task is None else task
            )
            train_loader = DataLoader(
                attacked_data, batch_size=self.batch_size, shuffle=True,
                drop_last=train_loader.drop_last,
            )
        self.real_classes = set(self.current_labels)
        
        # 2. Tạo augmented dataset
        augmented_loader = self.create_augmented_dataset(train_loader.dataset)
    
        self.model.train()
        self.model.to(self.device)
        start_time = time.time()
        
        scaler = GradScaler()
        round_losses = []
        reduction = str(getattr(self.args, "local_loss_reduction", "concat")).lower()
        if reduction not in {"concat", "separate"}:
            raise ValueError("local_loss_reduction must be concat or separate")
        separate = reduction == "separate"
        replay_weight = float(getattr(self.args, "local_replay_weight", 1.0))
        
        for epoch in range(self.local_epochs):
            
            # FIX: Added *_ to catch the 3rd variable (index) returned by ReplayDataset,
            # while still working perfectly if the original train_data only returns 2 variables.
            for x, y, *rest in augmented_loader:
                
                if x.size(0) < 2:
                    continue  # train-mode BN at 1x1 spatial (ResNet layer4) rejects batch size 1
                x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
                
                # Reset gradient TRƯỚC khi forward
                self.optimizer.zero_grad()
                
                with autocast():
                    outputs = self.model(x)
                    if separate and rest:
                        # Eq. local-loss: mean real CE + lambda_rep * mean replay CE.
                        synthetic = rest[0].to(self.device) < 0
                        loss = outputs.new_zeros(())
                        if (~synthetic).any():
                            loss = loss + self.loss(outputs[~synthetic], y[~synthetic])
                        if synthetic.any():
                            loss = loss + replay_weight * self.loss(outputs[synthetic], y[synthetic])
                    else:
                        loss = self.loss(outputs, y)
                round_losses.append(float(loss.detach()))
                
                # Backward & Step với GradScaler
                scaler.scale(loss).backward()
                scaler.step(self.optimizer)
                scaler.update()
                
            # Update LR sau mỗi epoch
            if hasattr(self, 'learning_rate_scheduler') and self.learning_rate_scheduler:
                self.learning_rate_scheduler.step()
        
        # Giải phóng VRAM (grads are re-zeroed before every use, so freeing them is exact).
        self.optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

        self.train_time_cost['num_rounds'] += 1
        self.train_time_cost['total_cost'] += time.time() - start_time
        self.last_train_loss = statistics.mean(round_losses) if round_losses else None

    def _loader(self, dataset):
        # local_num_workers > 0 moves the per-sample PIL transforms to worker
        # processes (same transforms; augmentation RNG then comes from worker seeds).
        workers = int(getattr(self.args, "local_num_workers", 0))
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=True,
                          num_workers=workers, persistent_workers=workers > 0)

    def create_augmented_dataset(self, train_data):
        if (self.generator is None or self.current_task == 0
                or not getattr(self.args, "local_replay", True)):
            return self._loader(train_data)

        # Replay classes from previous tasks
        print(f"Client {self.id}: Augmenting data with synthetic samples for missing classes.")
        missing_classes = list(set(self.classes_so_far) - self.real_classes)
        if not missing_classes:
            return self._loader(train_data)

        ratio_cfg = getattr(self.args, "replay_real_synth_ratio", None)
        if ratio_cfg is None:
            samples_per_class = max(10, len(train_data) // (len(missing_classes) + 1))
        else:
            real, synth = _parse_replay_ratio(ratio_cfg)
            synthetic_total = len(train_data) * (synth / real)
            samples_per_class = max(1, int(synthetic_total // len(missing_classes)))
        all_syn_imgs, all_syn_labels = [], []

        for cid in missing_classes:
            z = torch.randn(samples_per_class, self.nz).to(self.device)
            lbls = torch.full((samples_per_class,), cid, dtype=torch.long).to(self.device)
            with torch.no_grad():
                all_syn_imgs.append(self.generator(z, lbls).cpu())
                all_syn_labels.append(lbls.cpu())

        syn_imgs = torch.cat(all_syn_imgs, dim=0)
        syn_lbls = torch.cat(all_syn_labels, dim=0)
        
        return self._loader(ReplayDataset(train_data, syn_imgs, syn_lbls))
