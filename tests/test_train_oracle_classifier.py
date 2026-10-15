"""CPU smoke tests for the standalone offline oracle trainer."""

import json
import os
from pathlib import Path
import sys
import tempfile

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
import train_oracle_classifier as oracle


def _trained_once(train_x, train_y, initial_state):
    model = oracle.build_oracle_model("small_cnn", 4, "cpu")
    model.load_state_dict(initial_state)
    return oracle.train_oracle(
        model, train_x, train_y, epochs=1, batch_size=8, lr=0.01,
        device="cpu", seed=17
    )


def test_train_save_and_reload_cpu():
    torch.manual_seed(123)
    train_x = torch.randn(40, 3, 32, 32)
    train_y = torch.randint(0, 4, (40,))
    template = oracle.build_oracle_model("small_cnn", 4, "cpu")
    initial_state = {
        key: value.detach().clone() for key, value in template.state_dict().items()
    }

    model_a, accuracy_a = _trained_once(train_x, train_y, initial_state)
    model_b, accuracy_b = _trained_once(train_x, train_y, initial_state)
    assert isinstance(accuracy_a, float) and 0.0 <= accuracy_a <= 1.0
    assert accuracy_a == accuracy_b
    assert torch.equal(
        next(model_a.parameters()).detach(), next(model_b.parameters()).detach()
    )

    model_a.eval()
    model_a.requires_grad_(False)
    assert all(not parameter.requires_grad for parameter in model_a.parameters())
    manifest = {
        "dataset": "SYNTHETIC",
        "arch": "small_cnn",
        "epochs": 1,
        "seed": 17,
        "num_classes": 4,
        "final_train_accuracy": accuracy_a,
        "data_fingerprint": {
            "num_training_samples": 40,
            "label_histogram_sha256": "test-fingerprint",
        },
    }
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "oracle_classifier.pt"
        oracle.save_oracle(model_a, output, manifest)
        assert output.is_file()
        manifest_path = Path(tmp) / "manifest.json"
        assert manifest_path.is_file()
        with manifest_path.open() as handle:
            saved_manifest = json.load(handle)
        expected_keys = set(manifest) | {"git_commit"}
        assert expected_keys <= set(saved_manifest)

        reloaded = oracle.build_oracle_model("small_cnn", 4, "cpu")
        state_dict = torch.load(output, map_location="cpu", weights_only=True)
        reloaded.load_state_dict(state_dict)


if __name__ == "__main__":
    test_train_save_and_reload_cpu()
    print("oracle classifier smoke test passed")
