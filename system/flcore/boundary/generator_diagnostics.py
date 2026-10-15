"""Fixed-latent diagnostics for conditional generators at task boundaries."""

import torch

from flcore.boundary.diagnostics import (
    model_outputs_and_features,
    preserve_diagnostic_state,
)
from flcore.reliability.scorer import ReliabilityScorer
from flcore.reliability.signals import bn_feature_distance


class FixedLatentBank:
    """A deterministic, pre-materialized bank which does not consume global RNG."""

    def __init__(self, nz, num_classes, samples_per_class, seed):
        generator = torch.Generator().manual_seed(int(seed))
        self._z = torch.randn(
            int(num_classes), int(samples_per_class), int(nz), generator=generator
        )

    def latents_for_class(self, class_id):
        """Return the stored latent tensor for ``class_id`` (without resampling)."""

        return self._z[int(class_id)]


@torch.no_grad()
def compute_kid(
    real_features,
    fake_features,
    subset_size=None,
    num_subsets=None,
    degree=3,
    gamma=None,
    coef0=1.0,
):
    """Compute the unbiased polynomial-kernel MMD-squared KID estimator."""

    x = torch.as_tensor(real_features)
    y = torch.as_tensor(fake_features, device=x.device, dtype=x.dtype)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("real_features and fake_features must be 2D with equal feature width")
    if x.shape[0] < 2 or y.shape[0] < 2:
        raise ValueError("KID requires at least two real and two fake samples")
    if torch.equal(x, y):
        return 0.0

    size = min(x.shape[0], y.shape[0]) if subset_size is None else int(subset_size)
    if size < 2 or size > min(x.shape[0], y.shape[0]):
        raise ValueError("subset_size must be between 2 and both sample counts")
    repeats = 1 if num_subsets is None else int(num_subsets)
    if repeats < 1:
        raise ValueError("num_subsets must be positive")
    kernel_gamma = 1.0 / x.shape[1] if gamma is None else float(gamma)
    local_rng = torch.Generator().manual_seed(0)
    estimates = []
    for _ in range(repeats):
        if size == x.shape[0]:
            xs = x
        else:
            indices = torch.randperm(x.shape[0], generator=local_rng)[:size].to(x.device)
            xs = x.index_select(0, indices)
        if size == y.shape[0]:
            ys = y
        else:
            indices = torch.randperm(y.shape[0], generator=local_rng)[:size].to(y.device)
            ys = y.index_select(0, indices)
        k_xx = (kernel_gamma * (xs @ xs.T) + float(coef0)).pow(int(degree))
        k_yy = (kernel_gamma * (ys @ ys.T) + float(coef0)).pow(int(degree))
        k_xy = (kernel_gamma * (xs @ ys.T) + float(coef0)).pow(int(degree))
        diagonal_x = torch.diagonal(k_xx).sum()
        diagonal_y = torch.diagonal(k_yy).sum()
        estimate = (
            (k_xx.sum() - diagonal_x) / (size * (size - 1))
            + (k_yy.sum() - diagonal_y) / (size * (size - 1))
            - 2.0 * k_xy.mean()
        )
        estimates.append(estimate)
    return float(torch.stack(estimates).mean().detach().cpu())


def class_coverage(generated_labels, oracle_predictions, expected_classes):
    """Count intended classes having at least one correctly predicted sample."""

    labels = torch.as_tensor(generated_labels).detach().cpu().reshape(-1)
    predictions = torch.as_tensor(oracle_predictions).detach().cpu().reshape(-1)
    if labels.numel() != predictions.numel():
        raise ValueError("generated_labels and oracle_predictions must have equal length")
    expected = [int(class_id) for class_id in expected_classes]
    covered = sum(
        bool(((labels == class_id) & (predictions == class_id)).any()) for class_id in expected
    )
    return {
        "covered": int(covered),
        "expected": len(expected),
        "coverage": float(covered / len(expected)) if expected else 0.0,
    }


@torch.no_grad()
def mean_uncertainty(logits):
    """Return mean Shannon entropy of the predictive class probabilities."""

    probabilities = torch.softmax(torch.as_tensor(logits), dim=1)
    return float(ReliabilityScorer._entropy(probabilities).mean().detach().cpu())


@torch.no_grad()
def mean_bn_distance(teacher_model, synthetic_images):
    """Return legacy mean BN-feature mismatch using ``teacher_model``."""

    return float(
        bn_feature_distance(teacher_model, synthetic_images, per_sample=False).detach().cpu()
    )


def _features_and_logits(model, images, feature_extractor):
    if feature_extractor is not None:
        try:
            result = feature_extractor(model, images)
        except TypeError:
            result = feature_extractor(images)
        if isinstance(result, (tuple, list)) and len(result) == 2:
            return result[0], result[1]
        features = result
        return features, model(images)
    try:
        return model_outputs_and_features(model, images)
    except TypeError:
        logits = model(images)
        return logits, logits


@torch.no_grad()
def run_generator_diagnostics(
    generator,
    oracle_classifier,
    latent_bank,
    task,
    old_classes,
    device,
    feature_extractor=None,
    real_features_by_class=None,
    baseline_accuracy_by_class=None,
):
    """Evaluate fixed-latent old-class samples using the oracle as BN teacher."""

    classes = [int(class_id) for class_id in old_classes]
    all_images, all_labels, all_logits = [], [], []
    features_by_class = {}
    accuracy_by_class = {}
    with preserve_diagnostic_state(generator, oracle_classifier):
        generator.eval()
        oracle_classifier.eval()
        for class_id in classes:
            z = latent_bank.latents_for_class(class_id).to(device)
            labels = torch.full(
                (z.shape[0],), class_id, dtype=torch.long, device=device
            )
            images = generator(z, labels)
            features, logits = _features_and_logits(
                oracle_classifier, images, feature_extractor
            )
            predictions = logits.argmax(dim=1)
            accuracy_by_class[class_id] = float(
                (predictions == labels).float().mean().detach().cpu()
            )
            features_by_class[class_id] = features.reshape(features.shape[0], -1).detach()
            all_images.append(images)
            all_labels.append(labels)
            all_logits.append(logits)

        if all_labels:
            images = torch.cat(all_images)
            labels = torch.cat(all_labels)
            logits = torch.cat(all_logits)
            predictions = logits.argmax(dim=1)
            accuracy = float((predictions == labels).float().mean().detach().cpu())
            uncertainty = mean_uncertainty(logits)
            bn_distance = mean_bn_distance(oracle_classifier, images)
            coverage = class_coverage(labels, predictions, classes)
        else:
            accuracy, uncertainty, bn_distance = None, None, None
            coverage = class_coverage([], [], classes)

        classwise_kid = {}
        if real_features_by_class is not None:
            for class_id in classes:
                if class_id in real_features_by_class:
                    classwise_kid[str(class_id)] = compute_kid(
                        torch.as_tensor(real_features_by_class[class_id]).to(device),
                        features_by_class[class_id],
                    )
            paired_real, paired_fake = [], []
            for class_id in classes:
                if class_id in real_features_by_class:
                    paired_real.append(torch.as_tensor(real_features_by_class[class_id]).to(device))
                    paired_fake.append(features_by_class[class_id])
            taskwise_kid = (
                compute_kid(torch.cat(paired_real), torch.cat(paired_fake))
                if paired_real else None
            )
            kid_note = None if paired_real else "No matching real feature classes were available."
        else:
            taskwise_kid = None
            kid_note = "KID skipped: real_features_by_class was not provided."

    drops = None
    forgetting = None
    if baseline_accuracy_by_class is not None:
        drops = {
            str(class_id): float(
                baseline_accuracy_by_class.get(
                    class_id, baseline_accuracy_by_class.get(str(class_id))
                ) - accuracy_by_class[class_id]
            )
            for class_id in classes
            if class_id in baseline_accuracy_by_class
            or str(class_id) in baseline_accuracy_by_class
        }
        forgetting = float(sum(drops.values()) / len(drops)) if drops else None

    return {
        "task": int(task),
        "old_classes": classes,
        "old_class_oracle_accuracy": accuracy,
        "accuracy_by_class": {str(key): value for key, value in accuracy_by_class.items()},
        "mean_uncertainty": uncertainty,
        "mean_bn_distance": bn_distance,
        "class_coverage": coverage,
        "classwise_kid": classwise_kid,
        "taskwise_kid": taskwise_kid,
        "kid_note": kid_note,
        "generator_forgetting": forgetting,
        "accuracy_drop_by_class": drops,
    }
