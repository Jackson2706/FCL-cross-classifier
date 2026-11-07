"""Immutable latest-client expert snapshots and pool construction helpers."""

import math
from dataclasses import dataclass

from torch import nn

from flcore.scheduler.consolidation import ConsolidationManager


EXPERT_CACHE_CONFIG_DEFAULTS = {
    "expert_cache_mode": "current_only",
    "expert_cache_staleness_gamma": 0.0,
}

SUPPORTED_EXPERT_CACHE_MODES = {
    "current_only",
    "cached",
    "cached_staleness",
}


def resolve_expert_cache_config(args) -> dict:
    """Resolve and validate expert-cache settings from an argument namespace."""

    mode = str(
        getattr(
            args,
            "expert_cache_mode",
            EXPERT_CACHE_CONFIG_DEFAULTS["expert_cache_mode"],
        )
    ).lower()
    if mode not in SUPPORTED_EXPERT_CACHE_MODES:
        raise ValueError(
            f"Unknown expert_cache_mode {mode!r}; "
            f"expected one of {sorted(SUPPORTED_EXPERT_CACHE_MODES)}"
        )
    gamma = float(
        getattr(
            args,
            "expert_cache_staleness_gamma",
            EXPERT_CACHE_CONFIG_DEFAULTS["expert_cache_staleness_gamma"],
        )
    )
    if not math.isfinite(gamma) or gamma < 0.0:
        raise ValueError(
            "expert_cache_staleness_gamma must be a finite non-negative float"
        )
    return {
        "expert_cache_mode": mode,
        "expert_cache_staleness_gamma": gamma,
    }


@dataclass(frozen=True)
class ExpertCacheEntry:
    client_id: int
    model: nn.Module
    class_labels: tuple
    bn_statistics: tuple
    last_update_round: int


class ExpertCache:
    """Store each client's latest immutable classifier snapshot."""

    def __init__(self):
        self._entries: dict[int, ExpertCacheEntry] = {}

    def update(self, client_id, model, class_labels, global_round):
        frozen_model = ConsolidationManager._freeze_model(model)
        entry = ExpertCacheEntry(
            client_id=int(client_id),
            model=frozen_model,
            class_labels=tuple(class_labels),
            bn_statistics=ConsolidationManager._capture_bn_statistics(
                frozen_model
            ),
            last_update_round=int(global_round),
        )
        self._entries[entry.client_id] = entry

    def effective_pool(self, current_info_dict, global_round, mode, gamma) -> dict:
        if mode not in SUPPORTED_EXPERT_CACHE_MODES:
            raise ValueError(
                f"Unknown expert_cache_mode {mode!r}; "
                f"expected one of {sorted(SUPPORTED_EXPERT_CACHE_MODES)}"
            )
        gamma = float(gamma)
        if not math.isfinite(gamma) or gamma < 0.0:
            raise ValueError("expert cache gamma must be finite and non-negative")

        pool = {
            client_id: {**info, "weight_scale": 1.0}
            for client_id, info in current_info_dict.items()
        }
        if mode == "current_only":
            return pool

        for client_id, entry in self._entries.items():
            if client_id in current_info_dict:
                continue
            weight_scale = 1.0
            if mode == "cached_staleness":
                staleness = max(
                    0, int(global_round) - entry.last_update_round
                )
                weight_scale = math.exp(-gamma * staleness)
            pool[client_id] = {
                "model": entry.model,
                "label": list(entry.class_labels),
                "weight_scale": weight_scale,
            }
        return pool

    def missing_expert_classes(
        self, current_info_dict, all_seen_classes
    ) -> tuple:
        covered = {
            label
            for info in current_info_dict.values()
            for label in info.get("label", ())
        }
        return tuple(label for label in all_seen_classes if label not in covered)

    def missing_current_or_cached_classes(
        self, current_info_dict, all_seen_classes
    ) -> tuple:
        covered = {
            label
            for info in current_info_dict.values()
            for label in info.get("label", ())
        }
        for entry in self._entries.values():
            covered.update(entry.class_labels)
        return tuple(label for label in all_seen_classes if label not in covered)
