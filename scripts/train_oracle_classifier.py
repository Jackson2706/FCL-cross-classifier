#!/usr/bin/env python3
"""Train a standalone, frozen classifier for offline generator evaluation.

The oracle is deliberately a plain torchvision model rather than a federated
``BaseHeadSplit`` model: it is trained once on the complete real training split
and is not part of (or available to) FEDRUA training.
"""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import torchvision


REPO_ROOT = Path(__file__).resolve().parents[1]
SYSTEM_ROOT = REPO_ROOT / "system"
if str(SYSTEM_ROOT) not in sys.path:
    sys.path.insert(0, str(SYSTEM_ROOT))

from flcore.utils.json_io import atomic_write_json
from utils.data_utils import load_full_data
from utils.seeding import seed_everything


class SmallCNN(nn.Module):
    """Small fallback useful for CPU smoke tests and lightweight datasets."""

    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


def build_oracle_model(arch, num_classes, device):
    """Build a plain classifier and move it to ``device``."""
    if arch == "resnet18":
        try:
            model = torchvision.models.resnet18(
                weights=None, num_classes=int(num_classes)
            )
        except TypeError:  # Compatibility with older torchvision releases.
            model = torchvision.models.resnet18(
                pretrained=False, num_classes=int(num_classes)
            )
    elif arch in {"small_cnn", "cnn"}:
        model = SmallCNN(int(num_classes))
    else:
        raise ValueError(
            f"Unsupported architecture {arch!r}; choose 'resnet18' or 'small_cnn'."
        )
    return model.to(torch.device(device))


def _channel_first_float(images):
    images = images.detach()
    if images.ndim != 4:
        raise ValueError(f"train_x must be rank 4, got shape {tuple(images.shape)}")
    if images.shape[1] != 3 and images.shape[-1] == 3:
        images = images.permute(0, 3, 1, 2)
    if images.shape[1] != 3:
        raise ValueError(f"expected 3 image channels, got shape {tuple(images.shape)}")
    return images.contiguous().float()


def train_oracle(model, train_x, train_y, epochs, batch_size, lr, device, seed):
    """Train ``model`` with cross entropy and return it plus final train accuracy."""
    seed_everything(seed)
    device = torch.device(device)
    model = model.to(device)
    images = _channel_first_float(train_x)
    labels = train_y.detach().reshape(-1).long()
    if len(images) != len(labels) or len(labels) == 0:
        raise ValueError("train_x and train_y must have the same non-zero length")

    generator = torch.Generator()
    generator.manual_seed(int(seed))
    loader = DataLoader(
        TensorDataset(images, labels),
        batch_size=int(batch_size),
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=float(lr), momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(int(epochs)):
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()

    model.eval()
    correct = 0
    with torch.no_grad():
        eval_loader = DataLoader(
            TensorDataset(images, labels),
            batch_size=int(batch_size),
            shuffle=False,
            num_workers=0,
        )
        for batch_x, batch_y in eval_loader:
            predictions = model(batch_x.to(device)).argmax(dim=1)
            correct += int((predictions.cpu() == batch_y).sum().item())
    return model, float(correct / len(labels))


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def save_oracle(model, out_path, manifest):
    """Atomically save a state dict and a sibling ``manifest.json``."""
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.", dir=str(out_path.parent)
    )
    os.close(fd)
    try:
        torch.save(model.state_dict(), temp_name)
        with open(temp_name, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temp_name, out_path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise

    payload = dict(manifest)
    payload.setdefault("git_commit", _git_commit())
    atomic_write_json(out_path.parent / "manifest.json", payload)


def _data_fingerprint(labels):
    labels = labels.detach().reshape(-1).long().cpu()
    unique, counts = torch.unique(labels, sorted=True, return_counts=True)
    histogram = [[int(label), int(count)] for label, count in zip(unique, counts)]
    encoded = repr(histogram).encode("utf-8")
    return {
        "num_training_samples": int(labels.numel()),
        "label_histogram_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="CIFAR100", choices=["CIFAR100", "IMAGENET1k"])
    parser.add_argument("--arch", default="resnet18", choices=["resnet18", "small_cnn"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--datadir", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    defaults = {
        "CIFAR100": "/media/jackson/Data/FedGCC/dataset/cifar100-classes/",
        "IMAGENET1k": "/media/jackson/Data/FedGCC/dataset/imagenet1k-classes/",
    }
    datadir = args.datadir or defaults[args.dataset]
    datadir = os.path.join(os.fspath(datadir), "")
    out_path = args.out or str(
        REPO_ROOT
        / "outputs"
        / "rebuttal"
        / "oracle"
        / args.dataset
        / "oracle_classifier.pt"
    )
    seed_everything(args.seed)
    train_x, train_y, _, _ = load_full_data(datadir, dataset=args.dataset)
    num_classes = 100 if args.dataset == "CIFAR100" else 1000
    model = build_oracle_model(args.arch, num_classes, args.device)
    model, accuracy = train_oracle(
        model,
        train_x,
        train_y,
        args.epochs,
        args.batch_size,
        args.lr,
        args.device,
        args.seed,
    )
    model.eval()
    model.requires_grad_(False)
    manifest = {
        "dataset": args.dataset,
        "arch": args.arch,
        "epochs": args.epochs,
        "seed": args.seed,
        "num_classes": num_classes,
        "final_train_accuracy": accuracy,
        "data_fingerprint": _data_fingerprint(train_y),
        "git_commit": _git_commit(),
    }
    save_oracle(model, out_path, manifest)
    print(f"Saved frozen oracle to {out_path} (train accuracy: {accuracy:.4f})")
    return model, accuracy


if __name__ == "__main__":
    main()
