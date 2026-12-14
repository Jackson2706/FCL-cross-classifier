"""Utilities for recording model configuration and parameter statistics."""

import torch


def summarize_model(model, args) -> dict:
    """Return a JSON-serializable summary of a run's model."""

    model_str = str(args.model_str)
    squared_norm = sum(
        parameter.detach().float().pow(2).sum()
        for parameter in model.parameters()
    )
    param_norm = torch.sqrt(squared_norm).item()

    return {
        "backbone": model_str,
        "init": "pretrained" if "pretrained" in model_str.lower() else "scratch",
        "num_params": int(sum(parameter.numel() for parameter in model.parameters())),
        "num_trainable_params": int(
            sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            )
        ),
        "param_norm": float(param_norm),
        "learning_rate": float(args.local_learning_rate),
    }
