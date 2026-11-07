"""CPU-only checks for per-run model summaries."""

import os
import sys
from types import SimpleNamespace

import torch
import torchvision


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "system"))

from flcore.utils.model_report import summarize_model


EXPECTED_KEYS = {
    "backbone",
    "init",
    "num_params",
    "num_trainable_params",
    "param_norm",
    "learning_rate",
}


def _assert_report(report, model):
    assert set(report) == EXPECTED_KEYS
    assert isinstance(report["backbone"], str)
    assert isinstance(report["init"], str)
    assert isinstance(report["num_params"], int)
    assert isinstance(report["num_trainable_params"], int)
    assert isinstance(report["param_norm"], float)
    assert isinstance(report["learning_rate"], float)
    assert report["num_params"] == sum(p.numel() for p in model.parameters())
    assert report["num_trainable_params"] == sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )


def test_scratch_model_report():
    model = torchvision.models.resnet18(weights=None, num_classes=10)
    args = SimpleNamespace(
        model_str="ResNet18",
        local_learning_rate=0.01,
    )
    report = summarize_model(model, args)
    _assert_report(report, model)
    assert report["init"] == "scratch"
    assert report["backbone"] == "ResNet18"
    assert report["param_norm"] > 0.0


def test_pretrained_model_report_if_available():
    scratch = torchvision.models.resnet18(weights=None, num_classes=10)
    try:
        pretrained = torchvision.models.resnet18(
            weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        )
    except Exception:
        print("skipped: no pretrained weights")
        return False

    in_features = pretrained.fc.in_features
    pretrained.fc = torch.nn.Linear(in_features, 10)
    args = SimpleNamespace(
        model_str="ResNet18-pretrained",
        local_learning_rate=0.01,
    )
    report = summarize_model(pretrained, args)
    _assert_report(report, pretrained)
    assert report["init"] == "pretrained"
    assert not torch.equal(pretrained.conv1.weight, scratch.conv1.weight)
    return True


if __name__ == "__main__":
    test_scratch_model_report()
    downloaded = test_pretrained_model_report_if_available()
    print(
        "model report tests passed "
        f"({'pretrained available' if downloaded else 'scratch only'})"
    )
