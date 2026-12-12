import copy
import csv
import json
import math
import os
import random
import tempfile
import time
import numpy as np
import torch
import torch.nn.functional as F
from flcore.boundary.attacks import (
    BOUNDARY_MODES,
    density_gate,
    density_gated_adversarial_loss,
    fgsm_attack,
    pgd_light_attack,
    random_linf_attack,
)
from flcore.boundary.evaluation import evaluate_robust_accuracy
from flcore.boundary.generator_diagnostics import (
    FixedLatentBank,
    run_generator_diagnostics,
)
from flcore.boundary.diagnostics import (
    class_center_distance_matrix,
    classification_margins,
    class_prototypes,
    margin_regularization_loss,
    model_outputs_and_features,
    preserve_diagnostic_state,
    prototype_drift,
    prototype_margin_loss,
    summarize_margins,
    top_two_margins,
)
from flcore.clients.client_ourv2 import clientOursV2
from flcore.experts.cache import ExpertCache, resolve_expert_cache_config
from flcore.hetero.aggregator import client_distill, server_distill
from flcore.reliability.calibration import expected_calibration_error
from flcore.reliability.logging import ReliabilityLogger
from flcore.utils.json_io import atomic_write_json
from flcore.reliability.objectives import (
    weighted_classification_loss,
    weighted_kl_distillation_loss,
)
from flcore.reliability.scorer import ReliabilityScorer
from flcore.reliability.signals import bn_feature_distance
from flcore.reliability.singleton import singleton_owners
from flcore.robustness.privacy import (
    membership_inference_proxy,
    memorization_summary,
    nearest_neighbor_distances,
)
from flcore.robustness.scenarios import RobustnessScenario
from flcore.scheduler.consolidation import ConsolidationManager
from flcore.servers.serverbase import Server
from flcore.servers import fedrua_paper_v1
from flcore.scheduler.task_scheduler import TaskScheduler, build_task_scheduler_from_args
from torch import nn, optim
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from utils.data_utils import (read_client_data_FCL_cifar10,
                              read_client_data_FCL_cifar100,
                              read_client_data_FCL_imagenet1k)


# ==========================================
# 1. ADVANCED GENERATOR & UTILS
# ==========================================
class NormalizeLayer(nn.Module):
    def __init__(self, mean, std):
        super(NormalizeLayer, self).__init__()
        self.register_buffer('mean', torch.Tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.Tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std

def denormalize(tensor, mean, std):
    """Reverses the normalization for visualization"""
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return torch.clamp(tensor, 0, 1)


class Critic(nn.Module):
    def __init__(self, nc=3, ndf=64, num_classes=10, img_size=32):
        super(Critic, self).__init__()
        self.img_size = img_size
        self.label_embedding = nn.Embedding(num_classes, img_size * img_size)
        self.main = nn.Sequential(
            spectral_norm(nn.Conv2d(nc + 1, ndf, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(ndf, ndf * 2, 4, 2, 1)),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(ndf * 2, 1, 4, 2, 1)),
        )

    def forward(self, img, labels):
        label_embed = self.label_embedding(labels).view(-1, 1, self.img_size, self.img_size)
        d_in = torch.cat((img, label_embed), dim=1)
        return self.main(d_in).view(-1, 1)

# ==========================================
# 1. Type A: Lowest Complexity (MLP)
# Perfect for strict resource-constrained testing.
# ==========================================
class MLPGenerator(nn.Module):
    def __init__(self, nz=100, img_size=32, nc=3, num_classes=10, device=None):
        super(MLPGenerator, self).__init__()
        self.nc = nc
        self.img_size = img_size
        self.label_emb = nn.Embedding(num_classes, num_classes)
        
        self.net = nn.Sequential(
            nn.Linear(nz + num_classes, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Linear(512, nc * img_size * img_size),
            nn.Sigmoid()
        )
        self.stats = {'mean': [0.5071, 0.4867, 0.4408], 'std': [0.2675, 0.2565, 0.2761]}
        self.norm = NormalizeLayer(self.stats['mean'], self.stats['std'])

    def forward(self, z, labels):
        gen_input = torch.cat([z, self.label_emb(labels)], dim=1)
        out = self.net(gen_input)
        img = out.view(-1, self.nc, self.img_size, self.img_size)
        return self.norm(img)

# ==========================================
# 3. Type C: Medium-High Complexity (Advanced CNN)
# Your current architecture. (Included here just 
# to show where it sits in the spectrum).
# ==========================================
class AdvancedGenerator(nn.Module):
    def __init__(self, nz=100, ngf=64, img_size=32, nc=3, num_classes=10, device=None):
        super(AdvancedGenerator, self).__init__()
        self.nz = nz
        self.num_classes = num_classes
        self.init_size = img_size // 8
        self.label_emb = nn.Embedding(num_classes, num_classes)
        
        self.l1 = nn.Sequential(
            nn.Linear(nz + num_classes, ngf * 8 * self.init_size ** 2),
            nn.BatchNorm1d(ngf * 8 * self.init_size ** 2),
            nn.ReLU(True)
        )

        self.conv_blocks = nn.Sequential(
            self._upsample_block(ngf*8, ngf*4), 
            self._upsample_block(ngf*4, ngf*2),  
            self._upsample_block(ngf*2, ngf),
            nn.Conv2d(ngf, nc, 3, 1, 1),
            nn.Sigmoid() 
        )
        
        # Consistent normalization for CIFAR
        self.stats = {'mean': [0.5071, 0.4867, 0.4408], 'std': [0.2675, 0.2565, 0.2761]}
        self.norm = NormalizeLayer(self.stats['mean'], self.stats['std'])

    def _upsample_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, 4, 2, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True)
        )

    def forward(self, z, labels):
        gen_input = torch.cat([z, self.label_emb(labels)], dim=1)
        out = self.l1(gen_input)
        out = out.view(out.size(0), -1, self.init_size, self.init_size)
        img = self.conv_blocks(out)
        return self.norm(img)

# ==========================================
# 2. Type B: Low-Medium Complexity (Light CNN)
# A stripped-down version of your current CNN.
# ==========================================
class LightCNNGenerator(AdvancedGenerator):
    def __init__(self, nz=100, img_size=32, nc=3, num_classes=10, device=None):
        # Inherits from your AdvancedGenerator but slashes the feature maps (ngf) from 64 to 16
        super().__init__(nz=nz, ngf=16, img_size=img_size, nc=nc, num_classes=num_classes, device=device)
        
# ==========================================
# 4. Type D: High Complexity (ResNet-Based)
# Strong baseline for high-fidelity generation.
# ==========================================
class UpResBlock(nn.Module):
    """Residual upsampling block for the ResNet Generator"""
    def __init__(self, in_channels, out_channels):
        super(UpResBlock, self).__init__()
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(True)
        
        # Shortcut connection for the residual
        self.shortcut = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(in_channels, out_channels, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(self.up(x))))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return self.relu(out)

class ResNetGenerator(nn.Module):
    def __init__(self, nz=100, ngf=64, img_size=32, nc=3, num_classes=10, device=None):
        super(ResNetGenerator, self).__init__()
        self.init_size = img_size // 8
        self.label_emb = nn.Embedding(num_classes, num_classes)
        
        self.l1 = nn.Sequential(
            nn.Linear(nz + num_classes, ngf * 8 * self.init_size ** 2),
            nn.BatchNorm1d(ngf * 8 * self.init_size ** 2),
            nn.ReLU(True)
        )

        self.res_blocks = nn.Sequential(
            UpResBlock(ngf * 8, ngf * 4),
            UpResBlock(ngf * 4, ngf * 2),
            UpResBlock(ngf * 2, ngf),
            nn.Conv2d(ngf, nc, 3, 1, 1),
            nn.Sigmoid()
        )
        
        self.stats = {'mean': [0.5071, 0.4867, 0.4408], 'std': [0.2675, 0.2565, 0.2761]}
        self.norm = NormalizeLayer(self.stats['mean'], self.stats['std'])

    def forward(self, z, labels):
        gen_input = torch.cat([z, self.label_emb(labels)], dim=1)
        out = self.l1(gen_input)
        out = out.view(out.size(0), -1, self.init_size, self.init_size)
        img = self.res_blocks(out)
        return self.norm(img)

# ==========================================
# 2. SERVER CLASS
# ==========================================
class OursV2(Server):
    def __init__(self, args, times):
        super().__init__(args, times)
        self.expert_cache_config = resolve_expert_cache_config(args)
        self.expert_cache = ExpertCache()
        self._expert_cache_update_counter = 0
        self._expert_cache_records = []
        self.eval_checkpoint = getattr(args, "eval_checkpoint", "pre_consolidation")
        if self.eval_checkpoint not in {
            "pre_consolidation",
            "post_consolidation",
        }:
            raise ValueError(
                "eval_checkpoint must be one of: "
                "pre_consolidation, post_consolidation"
            )
        self.img_size = 32 if 'cifar' in self.dataset.lower() else 224
        self.nz = 256 if 'cifar100' in self.dataset.lower() else 100
        self.generator_diagnostics_enabled = bool(
            getattr(args, "generator_diagnostics", False)
        )
        self.generator_diagnostics_samples_per_class = int(
            getattr(args, "generator_diagnostics_samples_per_class", 64)
        )
        self.oracle_classifier_path = getattr(
            args, "oracle_classifier_path", None
        )
        self.generator_diagnostics_seed = int(
            getattr(args, "generator_diagnostics_seed", 12345)
        )
        self._generator_latent_bank = None
        self._oracle_classifier = None
        self._generator_diagnostics_seen_classes = []
        if self.generator_diagnostics_enabled and (
            not self.oracle_classifier_path
            or not os.path.isfile(os.path.expanduser(
                os.fspath(self.oracle_classifier_path)
            ))
        ):
            print(
                "[Generator Diagnostics] Warning: generator_diagnostics was "
                "enabled, but oracle_classifier_path is missing or does not "
                "exist; disabling generator diagnostics."
            )
            self.generator_diagnostics_enabled = False
        self.generated_samples_per_class = args.generated_samples_per_class if hasattr(args, 'generated_samples_per_class') else 100
        self.generator_distillation = bool(
            getattr(args, "generator_distillation", False)
        )
        self.kd_weight = float(
            getattr(args, "kd_weight", getattr(args, "kd", 0.5))
        )
        (
            self.classifier_distillation,
            self.classifier_kd_weight,
            self.classifier_kd_weighting,
            self.classifier_kd_temperature,
        ) = self._resolve_classifier_kd_config(args, self.kd_weight)
        self.generator_grad_clip = float(
            getattr(args, "generator_grad_clip", 10.0)
        )
        self.last_generator_losses = None
        self.last_classifier_losses = None
        self.last_distillation_loss = None
        self.distillation_enabled = bool(
            self.heterogeneity_config.enabled
            and self.heterogeneity_config.aggregation_mode
            in {"logit_distillation", "synthetic_distillation"}
        )
        self._fixed_logit_transfer_inputs = None
        self._distill_transfer_inputs = None
        
        # New argument for the robustness filter
        self.filter_threshold = getattr(args, 'filter_threshold', 1.5)
        self.client_trust = {}
        self.last_client_trust_all = {}
        reliability_cfg = {
            key: getattr(args, key, default)
            for key, default in self.reliability_config.items()
        }
        self.reliability_scorer = ReliabilityScorer(
            reliability_cfg["reliability_mode"], **reliability_cfg
        )
        self.disagreement_scorer = ReliabilityScorer(
            "mutual_information", **reliability_cfg
        )
        self.confidence_scorer = ReliabilityScorer(
            "confidence", **reliability_cfg
        )
        self.reliability_shuffle_weights = bool(
            getattr(args, "reliability_shuffle_weights", False)
        )
        self.singleton_reliability_mode = self.singleton_reliability_config["mode"]
        singleton_scorer_mode = (
            "none" if self.singleton_reliability_mode in {"disabled", "uniform"}
            else self.singleton_reliability_mode
        )
        self.singleton_reliability_scorer = ReliabilityScorer(
            singleton_scorer_mode, **reliability_cfg
        )
        self.singleton_class_owners = {}
        self.singleton_reliability_history = (
            [] if self.singleton_reliability_mode != "disabled" else None
        )
        self.singleton_unavailable_count = 0
        # Singleton routing is intentionally limited to the homogeneous generator
        # and classifier paths below. Heterogeneous _distillation_weights() modes
        # are out of scope and must not inherit this ownership policy.
        self.reliability_logger = (
            ReliabilityLogger(
                self.save_folder,
                reliability_cfg["reliability_accept_threshold"],
            )
            if self.offlog
            and (
                str(reliability_cfg["reliability_mode"]).lower() != "none"
                or self.singleton_reliability_mode != "disabled"
            )
            else None
        )
        self.boundary_mode = str(self.boundary_config["boundary_mode"]).lower()
        if self.boundary_mode not in BOUNDARY_MODES:
            raise ValueError(
                f"Unknown boundary_mode: {self.boundary_mode}. "
                f"Choose from: {sorted(BOUNDARY_MODES)}"
            )
        self.density_gate_mode = str(
            self.boundary_config["density_gate_mode"]
        ).lower()
        if self.density_gate_mode not in {"median", "all"}:
            raise ValueError("density_gate_mode must be one of: median, all")
        if self.boundary_config["prototype_feature_layer"] != "penultimate":
            raise ValueError("Only prototype_feature_layer=penultimate is supported")
        self.boundary_diagnostics_enabled = bool(
            self.offlog
            and (
                self.boundary_config["boundary_diagnostics"]
                or self.boundary_mode != "none"
            )
        )
        self.boundary_metrics = {
            "mode": self.boundary_mode,
            "consolidations": [],
            "robust_accuracy": [],
            "diagnostics": [],
        } if self.boundary_mode != "none" or self.boundary_diagnostics_enabled else None
        self._boundary_gate_batches = []
        self._boundary_regularizer_batches = []
        self._previous_boundary_prototypes = {}
        self._current_boundary_prototypes = {}
        self._boundary_prototype_samples = {}

        gen_type = getattr(args, 'gen_type', 'advanced').lower()
        print(f"\n[Server] Initializing generator architecture: {gen_type.upper()}")
        
        generator_kwargs = {
            'nz': self.nz, 
            'img_size': self.img_size, 
            'num_classes': args.num_classes,
            'device': self.device
        }

        if gen_type == 'mlp':
            self.global_generator = MLPGenerator(**generator_kwargs).to(self.device)
        elif gen_type == 'light_cnn':
            self.global_generator = LightCNNGenerator(**generator_kwargs).to(self.device)
        elif gen_type == 'advanced':
            self.global_generator = AdvancedGenerator(**generator_kwargs).to(self.device)
        elif gen_type == 'resnet':
            self.global_generator = ResNetGenerator(**generator_kwargs).to(self.device)
        else:
            raise ValueError(f"Unknown gen_type: {gen_type}. Choose from: mlp, light_cnn, advanced, resnet.")

        self.critic = Critic(num_classes=args.num_classes, img_size=self.img_size).to(self.device)
        self.generator_optimizer_lr = float(
            getattr(args, "generator_optimizer_lr", 0.0002)
        )
        self.critic_optimizer_lr = float(
            getattr(args, "critic_optimizer_lr", 0.0002)
        )
        self.classifier_optimizer_lr = float(
            getattr(
                args,
                "classifier_optimizer_lr",
                getattr(args, "c_lr", 0.001),
            )
        )
        self.optimizer_g = optim.Adam(
            self.global_generator.parameters(),
            lr=self.generator_optimizer_lr,
            betas=(0.5, 0.999),
        )
        self.optimizer_cr = optim.Adam(
            self.critic.parameters(),
            lr=self.critic_optimizer_lr,
            betas=(0.5, 0.999),
        )
        # Server.aggregate_parameters() replaces self.global_model with a deep
        # copy, so an optimizer bound here steps orphaned Parameters.
        # legacy_bound_once keeps that historical (no-op replay) behavior for
        # old configs; rebuild_per_consolidation binds a fresh optimizer to the
        # current model at every consolidation (no state across boundaries).
        self.classifier_optimizer_policy = str(
            getattr(args, "classifier_optimizer_policy", "legacy_bound_once")
        ).lower()
        if self.classifier_optimizer_policy not in {
            "legacy_bound_once", "rebuild_per_consolidation"
        }:
            raise ValueError(
                "classifier_optimizer_policy must be legacy_bound_once or "
                "rebuild_per_consolidation"
            )
        if self.classifier_optimizer_policy == "legacy_bound_once":
            print(
                "[Server] WARNING: classifier_optimizer_policy=legacy_bound_once; "
                "server classifier replay does not update the aggregated model."
            )
        self.classifier_optimizer_name = str(
            getattr(args, "classifier_optimizer", "adam")
        ).lower()
        self.classifier_optimizer_momentum = float(
            getattr(args, "classifier_optimizer_momentum", 0.9)
        )
        self.classifier_replay_epochs = int(
            getattr(args, "classifier_replay_epochs", 1)
        )
        self.optimizer_c = self._new_classifier_optimizer()
        self.server_objective = str(getattr(args, "server_objective", "legacy")).lower()
        if self.server_objective not in {"legacy", "paper_v1"}:
            raise ValueError("server_objective must be legacy or paper_v1")
        self.paper_cfg = (
            fedrua_paper_v1.resolve_config(args)
            if self.server_objective == "paper_v1" else None
        )
        self._paper_records = []
        self._paper_boundary = None

        self.prev_generator = None
        self.set_clients(clientOursV2)
        self.generator_broadcast_policy = str(
            getattr(args, "generator_broadcast_policy", "legacy_every_round")
        ).lower()
        if self.generator_broadcast_policy not in {
            "legacy_every_round", "boundary_versioned"
        }:
            raise ValueError(
                "generator_broadcast_policy must be legacy_every_round or "
                "boundary_versioned"
            )
        self._generator_version = 0
        self._client_generator_version = {
            int(client.id): -1 for client in self.clients
        }
        self.robustness_scenario = RobustnessScenario(
            self.num_clients, self.num_classes, seed=getattr(args, "seed", 0),
            **self.robustness_config,
        )
        if self.robustness_scenario.enabled:
            print(
                "[Robustness] modes="
                f"{sorted(self.robustness_scenario.modes)} corrupted_clients="
                f"{list(self.robustness_scenario.corrupted_client_ids)}"
            )
            for client in self.clients:
                client.robustness_scenario = self.robustness_scenario
        self._privacy_records = []

        self.task_scheduler, scheduler_kwargs = build_task_scheduler_from_args(
            args, self.num_clients, self.num_tasks, self.global_rounds
        )
        self.async_mode = bool(getattr(args, 'async_mode', False))
        self._client_loaded_task = {client.id: 0 for client in self.clients}
        self._evaluated_client_stages = set()
        if self.async_mode:
            total_rounds = self.num_tasks * self.global_rounds
            schedule_forecast = TaskScheduler(**scheduler_kwargs)
            self._async_schedule = {
                global_round: schedule_forecast.state_for_round(global_round)
                for global_round in range(total_rounds)
            }
            permanent_dropped = set(
                schedule_forecast.materialized_schedule()["permanent_dropped_clients"]
            )
            eligible_by_boundary = {
                boundary_k: {
                    client.id for client in self.clients
                    if client.id not in permanent_dropped
                    and any(
                        states[client.id].task_id == boundary_k
                        for states in self._async_schedule.values()
                    )
                }
                for boundary_k in range(self.num_tasks)
            }
            self.consolidation_manager = ConsolidationManager(
                eligible_by_boundary,
                trigger=getattr(args, 'consolidation_trigger', 'watermark'),
                timeout_rounds=getattr(args, 'consolidation_timeout_rounds', None),
                quorum=getattr(args, 'consolidation_quorum', 1.0),
            )
            self._async_last_task_upload = {}

    def _new_classifier_optimizer(self):
        params = self.global_model.parameters()
        if self.classifier_optimizer_name == "adam":
            return optim.Adam(params, lr=self.classifier_optimizer_lr)
        if self.classifier_optimizer_name == "sgd":
            return optim.SGD(
                params,
                lr=self.classifier_optimizer_lr,
                momentum=self.classifier_optimizer_momentum,
            )
        raise ValueError("classifier_optimizer must be adam or sgd")

    def _bind_classifier_optimizer(self):
        if getattr(self, "classifier_optimizer_policy", "legacy_bound_once") == "rebuild_per_consolidation":
            self.optimizer_c = self._new_classifier_optimizer()

    @staticmethod
    def _resolve_classifier_kd_config(args, kd_weight):
        enabled = bool(getattr(args, "classifier_distillation", False))
        configured_weight = getattr(args, "classifier_kd_weight", None)
        weight = (
            float(kd_weight)
            if configured_weight is None
            else float(configured_weight)
        )
        if weight < 0.0:
            raise ValueError("classifier_kd_weight must be non-negative")
        weighting = str(
            getattr(args, "classifier_kd_weighting", "uniform")
        ).lower()
        if weighting not in {"uniform", "reliability"}:
            raise ValueError(
                "classifier_kd_weighting must be one of: uniform, reliability"
            )
        configured_temperature = getattr(
            args, "classifier_kd_temperature", None
        )
        if configured_temperature is None:
            kd = float(getattr(args, "kd", 0.5))
            temperature = 1.0 / kd if kd > 0.0 else 2.0
        else:
            temperature = float(configured_temperature)
            if temperature <= 0.0:
                raise ValueError(
                    "classifier_kd_temperature must be positive"
                )
        return enabled, weight, weighting, temperature

    def filter_anomalous_clients(self):
        """
        Filters out corrupted or low-quality client classifiers using L2 weight divergence
        from the current global model. Modifies self.client_info_dict in place.
        """
        if not self.client_info_dict or len(self.client_info_dict) == 0:
            return

        if self.distillation_enabled:
            # Parameter-space distances are undefined across architectures.
            self.client_trust = {
                client_id: 1.0 for client_id in self.client_info_dict
            }
            self.last_client_trust_all = dict(self.client_trust)
            return

        global_weights = torch.cat([p.view(-1) for p in self.global_model.parameters()])
        divergences = {}
        
        # Calculate L2 distance for each client in the dict
        for client_id, info in self.client_info_dict.items():
            client_model = info["model"]
            client_weights = torch.cat(
                [p.view(-1) for p in client_model.parameters()]
            ).to(global_weights.device)  # frozen snapshots may be CPU-resident
            l2_dist = torch.norm(client_weights - global_weights, p=2).item()
            divergences[client_id] = l2_dist
            
        # Calculate dynamic threshold based on the median divergence
        div_values = list(divergences.values())
        if len(div_values) == 0:
            return
            
        median_div = torch.median(torch.tensor(div_values)).item()
        self._set_client_trust(divergences, median_div)
        self.last_client_trust_all = dict(self.client_trust)
        threshold = median_div * self.filter_threshold
        
        # Filter clients
        dropped_ids = []
        safe_dict = {}
        for client_id, div in divergences.items():
            if div <= threshold:
                safe_dict[client_id] = self.client_info_dict[client_id]
            else:
                dropped_ids.append(client_id)

        if len(dropped_ids) > 0:
            print(f"[Server Filter] Dropped {len(dropped_ids)} anomalous clients based on L2 divergence: {dropped_ids}")
            
        # Update the dictionary to only contain safe clients for generator training
        self.client_info_dict = safe_dict

    def _set_client_trust(self, divergences, median_div):
        """Expose soft trust without changing the existing hard-filter decision."""

        floor = float(getattr(self.args, "reliability_trust_floor", 0.0))
        if median_div <= torch.finfo(torch.float32).eps:
            self.client_trust = {
                client_id: (1.0 if divergence <= median_div else floor)
                for client_id, divergence in divergences.items()
            }
            return
        self.client_trust = {
            client_id: max(floor, min(1.0, 1.0 - divergence / median_div))
            for client_id, divergence in divergences.items()
        }

    def _update_client_trust(self):
        """Compute trust even when the optional hard filter is disabled."""

        if not self.client_info_dict:
            self.client_trust = {}
            return
        if self.distillation_enabled:
            self.client_trust = {
                client_id: 1.0 for client_id in self.client_info_dict
            }
            return
        with torch.no_grad():
            global_weights = torch.cat([p.detach().view(-1) for p in self.global_model.parameters()])
            divergences = {}
            for client_id, info in self.client_info_dict.items():
                client_weights = torch.cat([
                    p.detach().view(-1) for p in info["model"].parameters()
                ]).to(global_weights.device)  # frozen snapshots may be CPU-resident
                divergences[client_id] = torch.norm(
                    client_weights - global_weights, p=2
                ).item()
        median_div = torch.median(torch.tensor(list(divergences.values()))).item()
        self._set_client_trust(divergences, median_div)

    def train(self):
        if self.async_mode:
            return self._train_async()

        for task in self.task_scheduler.task_sequence():
            self._task_start_time = time.perf_counter()
            task_states = self.task_scheduler.state_for_round(task * max(1, self.global_rounds))
            print(f"\n--- Task {task} ---")
            if task > 0:
                self._update_client_data(task_states)

            for i in range(self.global_rounds):
                global_round = i + task * self.global_rounds
                round_states = self.task_scheduler.state_for_round(global_round)
                self._current_round_states = round_states
                self._start_round_metrics()
                self.selected_clients = self.select_clients()

                # SIMULATE ATTACK/NOISE: Inject massive noise into the first 2 selected clients
                # Remove or comment out this block when running normal, non-poisoned experiments!
                if getattr(self.args, 'simulate_bad_clients', False):
                    bad_client_count = int(len(self.selected_clients) * 0.20) # 20% bad clients
                    for j in range(bad_client_count):
                        print(f"[Simulate Attack] Injecting severe noise into client ID: {self.selected_clients[j].id}")
                        for param in self.selected_clients[j].model.parameters():
                            param.data += torch.randn_like(param.data) * 5.0 # Massive noise

                for client in self.selected_clients:
                    client_state = round_states[client.id]
                    if client_state.active and not client_state.dropped:
                        client.train(task=client_state.task_id)

                if self.distillation_enabled:
                    self._distillation_round(global_round)
                else:
                    self.receive_models()
                    self.aggregate_parameters()
                    self.send_models()
                self.eval(task=task, glob_iter=global_round, flag="global")

            self._refresh_singleton_class_owners(task)

            # --- NEW: Filter anomalous client classifiers BEFORE Coplay ---
            if getattr(self.args, 'use_filter', True):
                self.filter_anomalous_clients()
            # --------------------------------------------------------------

            with self.server_compute_timer.measure(task):
                self.train_global_generator(global_round=global_round)
                if self.distillation_enabled:
                    self._server_distillation_update(task)
                else:
                    self.train_global_classifier(global_round=global_round)
            self._write_expert_cache_log(
                boundary=task,
                global_round=global_round,
                seen_classes=self.get_seen_classes(),
            )
            self._record_privacy_proxies(task)
            self._record_boundary_diagnostics(task=task, global_round=global_round)
            OursV2._record_generator_forgetting_diagnostics(
                self, task=task, global_round=global_round
            )
            self._record_calibration(task=task, global_round=global_round)
            self._record_boundary_robustness(task=task, global_round=global_round)
            self.visualize_synthetic_data(task)
            self._evaluate_and_broadcast_boundary(task=task, glob_iter=task)
            self._write_metrics_summary()
        self._write_final_checkpoint()
        self._log_final_summary()

    def _write_final_checkpoint(self):
        """Atomically persist the models after every task has completed."""

        checkpoint_dir = os.path.join(self.save_folder, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(checkpoint_dir, "final_model.pt")
        temporary_path = os.path.join(
            checkpoint_dir, f".final_model.pt.{os.getpid()}.tmp"
        )
        checkpoint = {
            "global_model": self.global_model.state_dict(),
            "num_tasks_completed": int(self.num_tasks),
            "note": getattr(self.args, "note", None),
        }
        if hasattr(self, "global_generator"):
            checkpoint["global_generator"] = self.global_generator.state_dict()
            checkpoint["generator_version"] = int(
                getattr(self, "_generator_version", 0)
            )
            checkpoint["generator_broadcast_policy"] = getattr(
                self, "generator_broadcast_policy", "legacy_every_round"
            )
        try:
            torch.save(checkpoint, temporary_path)
            os.replace(temporary_path, checkpoint_path)
        finally:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)

    def _evaluate_and_broadcast_boundary(self, task, glob_iter):
        """Evaluate around the boundary broadcast at the configured checkpoint.

        In heterogeneous distillation modes, broadcasting performs client-side
        ``client_distill()`` rather than an exact parameter copy, so
        post-consolidation evaluation means after that client distillation.
        """

        if self.eval_checkpoint == "post_consolidation":
            self.send_models()
            self.eval_task(task=task, glob_iter=glob_iter, flag="global")
        else:
            self.eval_task(task=task, glob_iter=glob_iter, flag="global")
            self.send_models()

    def _train_async(self):
        """Run asynchronous client clocks with completion-watermark consolidation."""

        total_rounds = self.num_tasks * self.global_rounds
        previous_states = None
        for global_round in range(total_rounds):
            self._start_round_metrics()
            round_states = self.task_scheduler.state_for_round(global_round)
            self._current_round_states = round_states
            pending_completions = []
            for client in self.clients:
                state = round_states[client.id]
                self.consolidation_manager.mark_reached(
                    state.task_id, client.id, global_round
                )
                if previous_states is None:
                    continue
                previous_task = previous_states[client.id].task_id
                if state.task_id <= previous_task:
                    continue
                upload = self._async_last_task_upload.get(client.id)
                if upload is not None and upload["task_id"] == previous_task:
                    pending_completions.append(upload)

            self._update_client_data(round_states)
            self.selected_clients = [
                client for client in self.clients
                if round_states[client.id].active and not round_states[client.id].dropped
            ]

            if getattr(self.args, 'simulate_bad_clients', False):
                bad_client_count = int(len(self.selected_clients) * 0.20)
                for client in self.selected_clients[:bad_client_count]:
                    print(f"[Simulate Attack] Injecting severe noise into client ID: {client.id}")
                    for param in client.model.parameters():
                        param.data += torch.randn_like(param.data) * 5.0

            for client in self.selected_clients:
                client.train(task=round_states[client.id].task_id)
                self._cache_async_task_upload(client, round_states[client.id].task_id)

            if self.distillation_enabled:
                self._receive_distillation_models()
                if self.uploaded_models:
                    self._server_distillation_update(global_round)
            else:
                self._receive_async_models(global_round)
            if self.uploaded_models and not self.distillation_enabled:
                self.aggregate_parameters()
            else:
                if not self.uploaded_models:
                    print(f"[Async] Round {global_round}: no fresh uploads; global model unchanged.")
            self.send_models()
            global_stage = min(global_round // max(1, self.global_rounds), self.num_tasks - 1)
            self.eval(task=global_stage, glob_iter=global_round, flag="global")
            self._record_new_client_stage_metrics(round_states)

            for upload in pending_completions:
                self._publish_async_completion(upload, global_round)
            self._consolidate_ready_boundaries(global_round)
            previous_states = round_states

        # A client's last stage has no later clock transition to publish it.
        final_round = max(0, total_rounds - 1)
        for client in self.clients:
            upload = self._async_last_task_upload.get(client.id)
            if upload is not None:
                self._publish_async_completion(upload, final_round)
        self._consolidate_ready_boundaries(final_round)

        self._write_metrics_summary()
        self._write_final_checkpoint()
        self._log_final_summary()

    def _cache_async_task_upload(self, client, task_id):
        """Retain the local upload before the next global broadcast replaces it."""

        cached_model = (
            self.robustness_scenario.corrupt_upload(client.id, client.model)
            if self.robustness_scenario.enabled else copy.deepcopy(client.model)
        )
        self._async_last_task_upload[client.id] = {
            "client_id": client.id,
            "task_id": int(task_id),
            "model": cached_model,
            "class_labels": list(client.task_dict[int(task_id)]),
            "sample_count": len(client.train_data),
        }

    def _publish_async_completion(self, upload, global_round):
        late_arrival_count = len(self.consolidation_manager.late_arrivals)
        recorded = self.consolidation_manager.record_completion(
            boundary_k=upload["task_id"],
            client_id=upload["client_id"],
            model=upload["model"],
            class_labels=upload["class_labels"],
            sample_count=upload["sample_count"],
            global_round=global_round,
        )
        if (
            not recorded
            and len(self.consolidation_manager.late_arrivals) > late_arrival_count
        ):
            print(
                f"[Async][Consolidation] Late completion for boundary "
                f"{upload['task_id']} from client {upload['client_id']}; not re-running."
            )

    def _consolidate_ready_boundaries(self, global_round):
        for event in self.consolidation_manager.pop_ready(global_round):
            print(
                f"[Async][Consolidation] Boundary {event.boundary_k} READY via "
                f"{event.trigger}; clients={list(event.participating_client_ids)}, "
                f"missing={list(event.missing_client_ids)}."
            )
            if getattr(
                self, "singleton_reliability_mode", "disabled"
            ) != "disabled":
                OursV2._refresh_singleton_class_owners(
                    self, event.boundary_k, global_round=global_round
                )
            previous_client_info = self.client_info_dict
            self.client_info_dict = {
                snapshot.client_id: {
                    "model": copy.deepcopy(snapshot.model),
                    "label": list(snapshot.class_labels),
                    "sample_count": snapshot.sample_count,
                    "bn_statistics": copy.deepcopy(snapshot.bn_statistics),
                }
                for snapshot in event.teacher_snapshots
            }
            for snapshot in event.teacher_snapshots:
                self.expert_cache.update(
                    snapshot.client_id,
                    snapshot.model,
                    snapshot.class_labels,
                    global_round=event.boundary_k,
                )
            try:
                if getattr(self.args, 'use_filter', True):
                    self.filter_anomalous_clients()
                with self.server_compute_timer.measure(event.boundary_k):
                    self.train_global_generator(
                        seen_classes=event.globally_consolidated_classes,
                        global_round=global_round,
                    )
                    if self.distillation_enabled:
                        self._server_distillation_update(event.boundary_k)
                    else:
                        self.train_global_classifier(
                            seen_classes=event.globally_consolidated_classes,
                            global_round=global_round,
                        )
                self._write_expert_cache_log(
                    boundary=event.boundary_k,
                    global_round=global_round,
                    seen_classes=event.globally_consolidated_classes,
                )
                self._record_privacy_proxies(
                    event.boundary_k,
                    seen_classes=event.globally_consolidated_classes,
                )
                self._record_boundary_diagnostics(
                    task=event.boundary_k, global_round=global_round,
                    seen_classes=event.globally_consolidated_classes,
                )
                OursV2._record_generator_forgetting_diagnostics(
                    self, task=event.boundary_k, global_round=global_round
                )
                self._record_calibration(
                    task=event.boundary_k, global_round=global_round
                )
                self._record_boundary_robustness(
                    task=event.boundary_k, global_round=global_round
                )
            finally:
                self.client_info_dict = previous_client_info
            self._evaluate_and_broadcast_boundary(
                task=event.boundary_k, glob_iter=global_round
            )
            self._write_metrics_summary()

    def _refresh_singleton_class_owners(self, boundary, global_round=None):
        """Snapshot full-federation historical ownership once per consolidation."""

        if self.singleton_reliability_mode == "disabled":
            return
        self.singleton_class_owners = singleton_owners(self.clients)
        snapshot = {
            "boundary": int(boundary),
            "global_round": (
                int(global_round) if global_round is not None else None
            ),
            "owners": {
                str(class_id): int(client_id)
                for class_id, client_id in self.singleton_class_owners.items()
            },
        }
        self.singleton_reliability_history.append(snapshot)
        pairs = [
            f"class={class_id}:owner={client_id}"
            for class_id, client_id in self.singleton_class_owners.items()
        ]
        print(
            "[Singleton Reliability] "
            f"boundary={boundary} owners=[{', '.join(pairs)}]"
        )

    def _receive_async_models(self, global_round):
        """Accept only fresh uploads and renormalize sample weights over them."""

        self.uploaded_ids = []
        self.uploaded_weights = []
        self.uploaded_models = []
        self.client_info_dict = {}
        total_samples = sum(len(client.train_data) for client in self.selected_clients)
        if total_samples == 0:
            return
        for client in self.selected_clients:
            sample_count = len(client.train_data)
            self.uploaded_ids.append(client.id)
            self.uploaded_weights.append(sample_count / total_samples)
            uploaded_model = (
                self.robustness_scenario.corrupt_upload(client.id, client.model)
                if self.robustness_scenario.enabled else client.model
            )
            self.uploaded_models.append(uploaded_model)
            self.client_info_dict[client.id] = {
                "model": copy.deepcopy(uploaded_model),
                "label": list(client.classes_so_far),
            }
            self.expert_cache.update(
                client.id,
                uploaded_model,
                client.classes_so_far,
                global_round=global_round,
            )
        self.communication_accountant.record_uplink(
            self.uploaded_models[0], len(self.uploaded_models)
        )

    def _record_new_client_stage_metrics(self, round_states):
        """Evaluate tasks 0..s once, just after each client first reaches stage s."""

        for client in self.clients:
            stage = round_states[client.id].task_id
            key = (client.id, stage)
            if key in self._evaluated_client_stages:
                continue
            accuracies, sample_counts = [], []
            for task_id in range(stage + 1):
                correct, count = client.test_metrics(task=task_id)
                accuracies.append(correct / count if count else 0.0)
                sample_counts.append(count)
            self.task_scheduler.record_client_stage_accuracy(
                client.id, stage, accuracies, sample_counts
            )
            self._evaluated_client_stages.add(key)

    def _update_client_data(self, client_states):
        for i, client in enumerate(self.clients):
            state = client_states[client.id]
            loaded_task = self._client_loaded_task.get(client.id, client.current_task)
            for next_task in range(loaded_task + 1, state.task_id + 1):
                if 'cifar100' in self.args.dataset.lower():
                    read_func = read_client_data_FCL_cifar100
                elif 'cifar10' in self.args.dataset.lower():
                    read_func = read_client_data_FCL_cifar10
                elif 'imagenet1k' in self.args.dataset.lower():
                    read_func = read_client_data_FCL_imagenet1k
                else:
                    raise NotImplementedError(f"Async task loading is unsupported for {self.args.dataset}")
                train_data, label_info = read_func(
                    i, task=next_task, classes_per_task=self.args.cpt, count_labels=True
                )
                client.next_task(train_data, label_info)
                self._client_loaded_task[client.id] = next_task

    def _effective_teacher_pool(self, global_round=None):
        if global_round is None:
            global_round = getattr(self, "_expert_cache_update_counter", 0)
        cfg = self.expert_cache_config
        return self.expert_cache.effective_pool(
            self.client_info_dict,
            global_round,
            cfg["expert_cache_mode"],
            cfg["expert_cache_staleness_gamma"],
        )

    def train_global_generator(self, seen_classes=None, global_round=None):
        self.global_generator.train()
        self.critic.train()
        criterion_ce = nn.CrossEntropyLoss()
        MIN_BN_SAMPLES = 16 # Stabilize BN loss

        # Get only seen classes
        seen_classes = self.get_seen_classes() if seen_classes is None else list(seen_classes)
        if not seen_classes:
            print("No seen classes yet. Skipping generator training.")
            return
        seen_classes_tensor = torch.tensor(seen_classes, dtype=torch.long, device=self.device)
        if getattr(self, "server_objective", "legacy") == "paper_v1":
            started = fedrua_paper_v1.phase_start()
            record, self._paper_boundary = fedrua_paper_v1.train_generator(
                self, self.paper_cfg, seen_classes,
                sum(r["stage"] == "generator" for r in self._paper_records),
                int(getattr(self.args, "g_steps", 200)),
            )
            record["resources"] = fedrua_paper_v1.phase_end(started)
            self._paper_records.append(record)
            self._write_paper_log()
            return

        # Compatibility contract: this is the exact historical objective and
        # optimizer sequence.  Existing JSON configurations take this branch.
        if not self.generator_distillation:
            for _ in range(getattr(self.args, 'g_steps', 200)):
                z = torch.randn(64, self.nz).to(self.device)

                # Sample only from seen classes
                idx = torch.randint(0, len(seen_classes), (64,), device=self.device)
                labels = seen_classes_tensor[idx]

                # 1. Update Critic
                self.optimizer_cr.zero_grad()
                gen_imgs = self.global_generator(z, labels)
                d_loss = -torch.mean(self.critic(gen_imgs.detach(), labels))
                d_loss.backward()
                if torch.isfinite(d_loss):
                    self.optimizer_cr.step()
                else:
                    self.optimizer_cr.zero_grad()
                    print("[Legacy Generator Training] Skipped critic update due to non-finite loss.")

                # 2. Update Generator
                self.optimizer_g.zero_grad()
                loss_adv = -torch.mean(self.critic(gen_imgs, labels))

                total_ce, total_bn, valid_t = 0, 0, 0

                # Loop runs over the filtered safe dictionary!
                for client_id, info in self.client_info_dict.items():
                    mask = np.isin(labels.cpu().numpy(), info["label"])
                    if mask.sum() > 0:
                        valid_t += 1
                        m_idx = torch.tensor(mask, device=self.device)
                        teacher = info["model"].eval().to(self.device)  # snapshot may be CPU
                        preds = teacher(gen_imgs[m_idx])
                        preds = self.robustness_scenario.teacher_logits(
                            client_id, preds, labels[m_idx]
                        )
                        total_ce += criterion_ce(preds, labels[m_idx])
                        if mask.sum() >= MIN_BN_SAMPLES:
                            total_bn += self.get_bn_loss(teacher, gen_imgs[m_idx])

                loss_g = loss_adv + (total_ce / max(1, valid_t)) + 0.1 * (total_bn / max(1, valid_t))
                loss_g.backward()
                if torch.isfinite(loss_g):
                    self.optimizer_g.step()
                else:
                    self.optimizer_g.zero_grad()
                    print("[Legacy Generator Training] Skipped generator update due to non-finite loss.")
            if int(getattr(self.args, 'g_steps', 200)) > 0:
                self._generator_version += 1
            return

        adv_weight = float(getattr(self.args, "adv", 1.0))
        cls_weight = float(getattr(self.args, "oh", 1.0))
        bn_weight = float(getattr(self.args, "bn", 1.0))
        kd = float(getattr(self.args, "kd", 0.5))
        temperature = 1.0 / kd if kd > 0.0 else 2.0
        self._update_client_trust()
        self.global_model.eval()
        self.last_generator_losses = None
        teacher_pool = (
            self._effective_teacher_pool(global_round)
            if hasattr(self, "expert_cache_config")
            and hasattr(self, "expert_cache")
            else self.client_info_dict
        )

        for step in range(getattr(self.args, 'g_steps', 200)):
            z = torch.randn(64, self.nz).to(self.device)
            
            # Sample only from seen classes
            idx = torch.randint(0, len(seen_classes), (64,), device=self.device)
            labels = seen_classes_tensor[idx]

            gen_imgs = self.global_generator(z, labels)

            eligible_weights = None
            if self.reliability_scorer.mode in {
                "mutual_information", "confidence"
            }:
                with torch.no_grad():
                    (
                        eligible_weights,
                        _,
                        _,
                        _,
                        _,
                        _,
                    ) = self._eligible_reliability_signals(
                        gen_imgs,
                        labels,
                        teacher_pool=teacher_pool,
                    )

            # The critic remains available as an ablation.  adv=0 makes it
            # completely inactive so BN matching is the surrogate critic.
            if adv_weight != 0.0:
                self.optimizer_cr.zero_grad()
                d_loss = -torch.mean(self.critic(gen_imgs.detach(), labels))
                d_loss.backward()
                self.optimizer_cr.step()

            self.optimizer_g.zero_grad()
            loss_adv = (
                -torch.mean(self.critic(gen_imgs, labels))
                if adv_weight != 0.0 else gen_imgs.new_tensor(0.0)
            )
            total_cls = gen_imgs.new_tensor(0.0)
            total_kd = gen_imgs.new_tensor(0.0)
            total_bn = gen_imgs.new_tensor(0.0)
            valid_t = 0

            for client_id, info in teacher_pool.items():
                teacher_classes = torch.as_tensor(
                    list(info["label"]), device=labels.device, dtype=labels.dtype
                )
                mask = self._teacher_routing_mask(
                    labels, teacher_classes, client_id
                )
                if mask.sum() > 0:
                    valid_t += 1
                    relevant_imgs = gen_imgs[mask]
                    relevant_labels = labels[mask]
                    teacher = info["model"].eval().to(self.device)
                    teacher_logits = teacher(relevant_imgs)
                    teacher_logits = self.robustness_scenario.teacher_logits(
                        client_id, teacher_logits, relevant_labels
                    )
                    teacher_logits = self._mask_unobserved_teacher_logits(
                        teacher_logits, info.get("label", ())
                    )
                    student_logits = self.global_model(relevant_imgs)

                    with torch.no_grad():
                        if eligible_weights is not None:
                            weights = eligible_weights[mask]
                        else:
                            score_logits = teacher_logits.detach()
                            bn_distance = None
                            if self.reliability_scorer.mode in {
                                "bn_realism", "multi_signal", "calibrated"
                            }:
                                bn_distance = bn_feature_distance(
                                    teacher, relevant_imgs, per_sample=True
                                )
                            trust = relevant_imgs.new_full(
                                (relevant_labels.numel(),),
                                self.client_trust.get(client_id, 1.0),
                            )
                            weights = self.reliability_scorer.score(
                                score_logits,
                                targets=relevant_labels,
                                bn_distance=bn_distance,
                                trust=trust,
                            )
                            weights, _, _, _ = self._apply_singleton_reliability(
                                relevant_imgs,
                                relevant_labels,
                                weights,
                                torch.full_like(
                                    relevant_labels, int(client_id)
                                ),
                            )
                        weight_scale = float(info.get("weight_scale", 1.0))
                        if weight_scale != 1.0:
                            weights = weights * weight_scale

                    total_cls += weighted_classification_loss(
                        teacher_logits, relevant_labels, weights
                    )
                    total_kd += weighted_kl_distillation_loss(
                        teacher_logits, student_logits, weights, temperature
                    )
                    if mask.sum() >= MIN_BN_SAMPLES:
                        # The legacy BN helper is a raw channel sum.  The paper
                        # branch uses a mean per BN feature channel so its scale
                        # is architecture-independent and numerically stable.
                        bn_channels = sum(
                            module.num_features
                            for module in teacher.modules()
                            if isinstance(module, nn.BatchNorm2d)
                        )
                        total_bn += weight_scale * self.get_bn_loss(
                            teacher, relevant_imgs
                        ) / max(1, bn_channels)

            if valid_t == 0:
                continue
            loss_cls = total_cls / valid_t
            loss_kd = total_kd / valid_t
            loss_bn = total_bn / valid_t
            loss_g = (
                adv_weight * loss_adv
                + cls_weight * loss_cls
                + self.kd_weight * loss_kd
                + bn_weight * loss_bn
            )
            loss_g.backward()
            max_grad_norm = (
                self.generator_grad_clip
                if self.generator_grad_clip > 0.0 else float("inf")
            )
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.global_generator.parameters(), max_grad_norm
            )
            if torch.isfinite(loss_g) and torch.isfinite(grad_norm):
                self.optimizer_g.step()
                update_skipped = False
            else:
                self.optimizer_g.zero_grad()
                update_skipped = True
                print(
                    "[Generator Distillation] Skipped update due to non-finite loss or gradient norm."
                )
            self.last_generator_losses = {
                "step": int(step),
                "total": float(loss_g.detach()),
                "cls": float(loss_cls.detach()),
                "kd": float(loss_kd.detach()),
                "bn": float(loss_bn.detach()),
                "adv": float(loss_adv.detach()),
                "mean_weight": float(weights.mean()),
                "grad_norm": float(grad_norm.detach()),
                "update_skipped": update_skipped,
            }

        if self.last_generator_losses is not None:
            self._generator_version += 1
            terms = self.last_generator_losses
            print(
                "[Generator Distillation] "
                f"L_G={terms['total']:.6f} L_cls={terms['cls']:.6f} "
                f"L_kd={terms['kd']:.6f} L_bn={terms['bn']:.6f} "
                f"L_adv={terms['adv']:.6f} mean_w={terms['mean_weight']:.6f} "
                f"grad_norm={terms['grad_norm']:.6f} "
                f"skipped={terms['update_skipped']}"
            )

    def get_bn_loss(self, teacher_model, gen_imgs):
        return bn_feature_distance(teacher_model, gen_imgs, per_sample=False)

    @staticmethod
    def _mask_unobserved_teacher_logits(logits, observed_classes):
        """Remove unsupported classifier outputs from teacher distributions."""

        observed = sorted({int(label) for label in observed_classes})
        if not observed:
            raise ValueError("an eligible teacher must expose at least one class")
        invalid = torch.ones(
            logits.shape[-1], device=logits.device, dtype=torch.bool
        )
        invalid[torch.as_tensor(observed, device=logits.device)] = False
        return logits.masked_fill(invalid, torch.finfo(logits.dtype).min)

    def _singleton_routing_masks(self, labels):
        singleton_mask = torch.zeros_like(labels, dtype=torch.bool)
        available = torch.zeros_like(labels, dtype=torch.bool)
        owner_ids = torch.full_like(labels, -1)
        if self.singleton_reliability_mode == "disabled":
            return singleton_mask, available, owner_ids
        for class_id, client_id in self.singleton_class_owners.items():
            mask = labels == class_id
            singleton_mask |= mask
            owner_ids[mask] = int(client_id)
            if client_id in self.client_info_dict:
                available |= mask
        return singleton_mask, available, owner_ids

    def _teacher_routing_mask(self, labels, teacher_classes, client_id):
        """Keep ordinary routing except where an available sole expert is forced."""

        mask = torch.isin(labels, teacher_classes)
        singleton_mask, available, owner_ids = self._singleton_routing_masks(labels)
        forced_elsewhere = singleton_mask & available & owner_ids.ne(int(client_id))
        forced_here = singleton_mask & available & owner_ids.eq(int(client_id))
        return (mask & ~forced_elsewhere) | forced_here

    def _apply_singleton_reliability(
        self, imgs, labels, ordinary_weights, ordinary_source_ids
    ):
        """Override only available singleton samples; preserve all other weights."""

        singleton_mask, available, owner_ids = self._singleton_routing_masks(labels)
        weights = ordinary_weights.clone()
        source_ids = ordinary_source_ids.clone()
        unavailable = singleton_mask & ~available
        self.singleton_unavailable_count += int(unavailable.sum())
        if self.singleton_reliability_mode == "disabled":
            return weights, source_ids, singleton_mask, available

        for owner_id in torch.unique(owner_ids[available]).tolist():
            mask = available & owner_ids.eq(owner_id)
            teacher = self.client_info_dict[owner_id]["model"].eval().to(self.device)
            with torch.no_grad():
                teacher_logits = self.robustness_scenario.teacher_logits(
                    owner_id, teacher(imgs[mask]), labels[mask]
                )
                teacher_logits = self._mask_unobserved_teacher_logits(
                    teacher_logits,
                    self.client_info_dict[owner_id].get("label", ()),
                )
                if self.singleton_reliability_mode == "uniform":
                    singleton_weights = torch.ones_like(
                        labels[mask], dtype=ordinary_weights.dtype
                    )
                else:
                    bn_distance = None
                    if self.singleton_reliability_mode in {
                        "entropy_bn", "entropy_bn_trust"
                    }:
                        bn_distance = bn_feature_distance(
                            teacher, imgs[mask], per_sample=True
                        )
                    trust = imgs.new_full(
                        (int(mask.sum()),),
                        self.client_trust.get(owner_id, 1.0),
                    )
                    singleton_weights = self.singleton_reliability_scorer.score(
                        teacher_logits,
                        targets=labels[mask],
                        bn_distance=bn_distance,
                        trust=trust,
                    )
            weights[mask] = singleton_weights
            source_ids[mask] = int(owner_id)
        return weights, source_ids, singleton_mask, available

    def _reliability_teacher_signals(
        self, imgs, labels, require_bn=False, teacher_pool=None
    ):
        """Return ensemble logits, source IDs, source trust, and source BN distance."""

        batch_size = labels.numel()
        source_ids = torch.full((batch_size,), -1, device=labels.device, dtype=torch.long)
        teacher_pool = (
            self.client_info_dict if teacher_pool is None else teacher_pool
        )
        if not teacher_pool:
            return None, source_ids, None, None

        self._update_client_trust()
        teacher_ids = list(teacher_pool)
        teacher_logits = []
        for client_id in teacher_ids:
            teacher = teacher_pool[client_id]["model"].eval().to(self.device)
            logits = self.robustness_scenario.teacher_logits(
                client_id, teacher(imgs), labels
            )
            teacher_logits.append(self._mask_unobserved_teacher_logits(
                logits, teacher_pool[client_id].get("label", ())
            ))
        ensemble = torch.stack(teacher_logits, dim=0)

        target_probability = torch.log_softmax(ensemble, dim=-1).exp().gather(
            2, labels.view(1, -1, 1).expand(len(teacher_ids), -1, 1)
        ).squeeze(-1)
        source_index = target_probability.argmax(dim=0)
        teacher_id_tensor = torch.tensor(teacher_ids, device=labels.device, dtype=torch.long)
        source_ids = teacher_id_tensor[source_index]
        trust = torch.tensor(
            [self.client_trust.get(client_id, 1.0) for client_id in teacher_ids],
            device=labels.device, dtype=imgs.dtype,
        )[source_index]

        bn_distance = None
        if require_bn or self.reliability_scorer.mode in {"bn_realism", "multi_signal", "calibrated"}:
            bn_distance = imgs.new_zeros(batch_size)
            for index, client_id in enumerate(teacher_ids):
                mask = source_index == index
                if mask.any():
                    teacher = teacher_pool[client_id]["model"]
                    bn_distance[mask] = bn_feature_distance(
                        teacher, imgs[mask], per_sample=True
                    )
        return ensemble, source_ids, trust, bn_distance

    def _eligible_reliability_signals(
        self, imgs, labels, teacher_pool=None, require_bn=False
    ):
        """Score each sample using only experts that observed its class.

        Multi-expert samples use predictive mutual information.  A sole expert
        uses the configured confidence-feature-trust fallback.  The returned
        feature distance is measured against the selected eligible expert and
        is used only as a gate proxy, not as a manifold test.
        """

        teacher_pool = (
            self.client_info_dict if teacher_pool is None else teacher_pool
        )
        batch_size = labels.numel()
        weights = imgs.new_zeros(batch_size)
        source_ids = torch.full_like(labels, -1)
        feature_distance = imgs.new_full((batch_size,), float("inf"))
        expert_counts = torch.zeros_like(labels)
        singleton_mask = torch.zeros_like(labels, dtype=torch.bool)
        singleton_available = torch.zeros_like(labels, dtype=torch.bool)
        self._update_client_trust()

        for class_id in torch.unique(labels).tolist():
            class_mask = labels.eq(int(class_id))
            eligible_ids = [
                int(client_id)
                for client_id, info in teacher_pool.items()
                if int(class_id) in {int(label) for label in info.get("label", ())}
            ]
            expert_counts[class_mask] = len(eligible_ids)
            if not eligible_ids:
                continue

            class_imgs = imgs[class_mask]
            class_labels = labels[class_mask]
            logits_by_expert = []
            for client_id in eligible_ids:
                teacher = teacher_pool[client_id]["model"].eval().to(self.device)
                logits = teacher(class_imgs)
                logits_by_expert.append(
                    self._mask_unobserved_teacher_logits(
                        self.robustness_scenario.teacher_logits(
                            client_id, logits, class_labels
                        ),
                        teacher_pool[client_id].get("label", ()),
                    )
                )
            ensemble = torch.stack(logits_by_expert, dim=0)
            target_probability = torch.softmax(
                ensemble.detach(), dim=-1
            ).gather(
                2,
                class_labels.view(1, -1, 1).expand(
                    len(eligible_ids), -1, 1
                ),
            ).squeeze(-1)
            selected_index = target_probability.argmax(dim=0)
            selected_ids = torch.tensor(
                eligible_ids, device=labels.device, dtype=labels.dtype
            )[selected_index]
            source_ids[class_mask] = selected_ids

            if len(eligible_ids) >= 2:
                if self.reliability_scorer.mode == "confidence":
                    class_weights = self.confidence_scorer.score(ensemble)
                else:
                    class_weights = self.disagreement_scorer.score(ensemble)
            else:
                singleton_mask[class_mask] = True
                singleton_available[class_mask] = True
                client_id = eligible_ids[0]
                teacher = teacher_pool[client_id]["model"].eval().to(self.device)
                distance = bn_feature_distance(
                    teacher, class_imgs, per_sample=True
                )
                trust = class_imgs.new_full(
                    (class_labels.numel(),),
                    self.client_trust.get(client_id, 1.0),
                )
                if self.singleton_reliability_mode == "uniform":
                    class_weights = class_imgs.new_ones(class_labels.numel())
                elif self.singleton_reliability_mode == "disabled":
                    class_weights = self.disagreement_scorer.score(ensemble)
                else:
                    class_weights = self.singleton_reliability_scorer.score(
                        ensemble.squeeze(0),
                        targets=class_labels,
                        bn_distance=distance,
                        trust=trust,
                    )
            weights[class_mask] = class_weights

            if require_bn:
                for client_id in eligible_ids:
                    selected_mask = class_mask.clone()
                    selected_mask[class_mask] = selected_ids.eq(client_id)
                    if selected_mask.any():
                        teacher = teacher_pool[client_id]["model"].eval().to(
                            self.device
                        )
                        feature_distance[selected_mask] = bn_feature_distance(
                            teacher, imgs[selected_mask], per_sample=True
                        )

        if self.reliability_shuffle_weights and weights.numel() > 1:
            weights = weights[torch.randperm(weights.numel(), device=weights.device)]
        return (
            weights.detach(),
            source_ids,
            feature_distance,
            expert_counts,
            singleton_mask,
            singleton_available,
        )

    def _classifier_kd_teacher_targets(
        self, imgs, labels, ensemble=None, teacher_pool=None
    ):
        """Select one class-support-eligible teacher target per valid sample."""

        teacher_pool = (
            self.client_info_dict if teacher_pool is None else teacher_pool
        )
        teacher_ids = list(teacher_pool)
        batch_size = labels.numel()
        source_ids = torch.full_like(labels, -1)
        valid = torch.zeros(batch_size, device=labels.device, dtype=torch.bool)
        if not teacher_ids:
            return None, valid, source_ids

        if ensemble is None:
            teacher_logits = []
            with torch.no_grad():
                for client_id in teacher_ids:
                    teacher = (
                        teacher_pool[client_id]["model"]
                        .eval()
                        .to(self.device)
                    )
                    logits = teacher(imgs)
                    teacher_logits.append(
                        self._mask_unobserved_teacher_logits(
                            self.robustness_scenario.teacher_logits(
                                client_id, logits, labels
                            ),
                            teacher_pool[client_id].get("label", ()),
                        )
                    )
            ensemble = torch.stack(teacher_logits, dim=0)

        support = torch.stack([
            torch.isin(
                labels,
                torch.as_tensor(
                    list(teacher_pool[client_id]["label"]),
                    device=labels.device,
                    dtype=labels.dtype,
                ),
            )
            for client_id in teacher_ids
        ])
        target_probability = torch.softmax(
            ensemble.detach(), dim=-1
        ).gather(
            2, labels.view(1, -1, 1).expand(len(teacher_ids), -1, 1)
        ).squeeze(-1)
        selected_index = target_probability.masked_fill(
            ~support, -torch.inf
        ).argmax(dim=0)
        valid = support.any(dim=0)

        # Reuse the singleton interface so KD and reliability agree on routing.
        _, singleton_available, owner_ids = self._singleton_routing_masks(labels)
        teacher_id_to_index = {
            int(client_id): index for index, client_id in enumerate(teacher_ids)
        }
        for owner_id in torch.unique(owner_ids[singleton_available]).tolist():
            mask = singleton_available & owner_ids.eq(owner_id)
            selected_index[mask] = teacher_id_to_index[int(owner_id)]
            valid[mask] = True

        teacher_id_tensor = torch.tensor(
            teacher_ids, device=labels.device, dtype=torch.long
        )
        source_ids[valid] = teacher_id_tensor[selected_index[valid]]
        selected_logits = ensemble[
            selected_index, torch.arange(batch_size, device=labels.device)
        ].detach()
        return selected_logits, valid, source_ids

    def train_global_classifier(self, seen_classes=None, global_round=None):
        if not getattr(self.args, "server_classifier_replay", True):
            print("[Server] server_classifier_replay=false; skipping classifier replay.")
            return
        if getattr(self, "server_objective", "legacy") == "paper_v1":
            if self._paper_boundary is None:
                print("No usable boundary state. Skipping classifier training.")
                return
            mean, std = self._norm_stats(next(self.global_model.parameters()))
            started = fedrua_paper_v1.phase_start()
            record = fedrua_paper_v1.train_classifier(
                self, self.paper_cfg, self._paper_boundary,
                self._paper_records[-1]["boundary"],
                int(self.generated_samples_per_class), mean, std,
            )
            record["resources"] = fedrua_paper_v1.phase_end(started)
            self._paper_records.append(record)
            self._write_paper_log()
            return
        self.global_model.train()
        self.global_generator.eval()
        
        seen_classes = self.get_seen_classes() if seen_classes is None else list(seen_classes)
        if not seen_classes:
            print("No seen classes yet. Skipping classifier training.")
            return
        active_prototypes = self._current_boundary_prototypes
        seen_classes_tensor = torch.tensor(seen_classes, dtype=torch.long)

        self._bind_classifier_optimizer()
        samples_per_class = self.generated_samples_per_class
        num_seen_classes = len(seen_classes)
        batch_size = getattr(
            self.args, 'classifier_batch_size',
            getattr(self.args, 'batch_size', 64),
        ) or getattr(self.args, 'batch_size', 64)

        total_samples = num_seen_classes * samples_per_class
        base_labels = seen_classes_tensor.repeat_interleave(samples_per_class)
        # One fresh label permutation (and fresh latents) per replay epoch;
        # epochs=1 reproduces the historical single-pass RNG sequence.
        label_batches = []
        for _ in range(max(1, int(getattr(self, "classifier_replay_epochs", 1)))):
            shuffle_idx = torch.randperm(total_samples)
            label_batches.extend(base_labels[shuffle_idx].split(batch_size))
        num_batches = len(label_batches)
        replay_losses = []
        adversarial_losses = []
        classifier_kd_losses = []
        kd_valid_samples = 0
        kd_ineligible_samples = 0
        teacher_pool = (
            self._effective_teacher_pool(global_round)
            if hasattr(self, "expert_cache_config")
            and hasattr(self, "expert_cache")
            else self.client_info_dict
        )
        
        for i, batch_labels in enumerate(label_batches):
            batch_labels = batch_labels.to(self.device)
            current_batch_size = batch_labels.size(0)
            
            z = torch.randn(current_batch_size, self.nz).to(self.device)
            
            with torch.no_grad():
                imgs = self.global_generator(z, batch_labels)
            
            self.optimizer_c.zero_grad()
            features = None
            if self.boundary_mode == "prototype_margin":
                features, logits = model_outputs_and_features(self.global_model, imgs)
            else:
                logits = self.global_model(imgs)

            singleton_mask = torch.zeros_like(batch_labels, dtype=torch.bool)
            singleton_available = torch.zeros_like(batch_labels, dtype=torch.bool)
            eligible_expert_count = torch.zeros_like(batch_labels)
            ensemble = None
            if (
                self.reliability_scorer.mode == "none"
                and self.singleton_reliability_mode == "disabled"
            ):
                # Compatibility contract: this is the exact historical objective.
                loss = self.KD_loss(logits, batch_labels, T=2.0)
                weights = torch.ones_like(batch_labels, dtype=logits.dtype)
                source_ids = torch.full_like(batch_labels, -1)
            else:
                with torch.no_grad():
                    if self.reliability_scorer.mode in {
                        "mutual_information", "confidence"
                    }:
                        (
                            weights,
                            source_ids,
                            _,
                            eligible_expert_count,
                            singleton_mask,
                            singleton_available,
                        ) = self._eligible_reliability_signals(
                            imgs,
                            batch_labels,
                            teacher_pool=teacher_pool,
                        )
                    elif self.reliability_scorer.mode == "none":
                        self._update_client_trust()
                        weights = torch.ones_like(
                            batch_labels, dtype=logits.dtype
                        )
                        source_ids = torch.full_like(batch_labels, -1)
                    else:
                        ensemble, source_ids, trust, bn_distance = (
                            self._reliability_teacher_signals(
                                imgs, batch_labels, teacher_pool=teacher_pool
                            )
                        )
                        use_teacher_ensemble = self.reliability_scorer.mode in {
                            "entropy", "mutual_information",
                            "multi_signal", "calibrated",
                        }
                        score_logits = (
                            ensemble
                            if use_teacher_ensemble and ensemble is not None
                            else logits.detach()
                        )
                        weights = self.reliability_scorer.score(
                            score_logits,
                            targets=batch_labels,
                            bn_distance=bn_distance,
                            trust=trust,
                        )
                    if self.reliability_scorer.mode not in {
                        "mutual_information", "confidence"
                    }:
                        (
                            weights, source_ids,
                            singleton_mask, singleton_available,
                        ) = self._apply_singleton_reliability(
                            imgs, batch_labels, weights, source_ids
                        )
                    teacher_scales = {
                        int(client_id): float(
                            info.get("weight_scale", 1.0)
                        )
                        for client_id, info in teacher_pool.items()
                    }
                    if any(
                        weight_scale != 1.0
                        for weight_scale in teacher_scales.values()
                    ):
                        sample_scales = torch.tensor(
                            [
                                teacher_scales.get(int(source_id), 1.0)
                                for source_id in source_ids.tolist()
                            ],
                            device=weights.device,
                            dtype=weights.dtype,
                        )
                        weights = weights * sample_scales
                kd = float(getattr(self.args, "kd", 0.5))
                temperature = 1.0 / kd if kd > 0.0 else 2.0
                per_sample_ce = F.cross_entropy(
                    logits / temperature, batch_labels, reduction="none"
                )
                loss = torch.mean(weights * per_sample_ce)

            replay_losses.append(float(loss.detach()))
            loss_kd = logits.new_tensor(0.0)
            if self.classifier_distillation:
                teacher_logits, kd_valid, kd_source_ids = (
                    self._classifier_kd_teacher_targets(
                        imgs,
                        batch_labels,
                        ensemble=ensemble,
                        teacher_pool=teacher_pool,
                    )
                )
                valid_count = int(kd_valid.sum())
                kd_valid_samples += valid_count
                kd_ineligible_samples += current_batch_size - valid_count
                if valid_count:
                    kd_weights = (
                        torch.ones_like(weights[kd_valid])
                        if self.classifier_kd_weighting == "uniform"
                        else weights[kd_valid]
                    )
                    kd_scales = {
                        int(client_id): float(
                            info.get("weight_scale", 1.0)
                        )
                        for client_id, info in teacher_pool.items()
                    }
                    if any(
                        weight_scale != 1.0
                        for weight_scale in kd_scales.values()
                    ):
                        selected_scales = torch.tensor(
                            [
                                kd_scales.get(int(source_id), 1.0)
                                for source_id in kd_source_ids[kd_valid].tolist()
                            ],
                            device=kd_weights.device,
                            dtype=kd_weights.dtype,
                        )
                        kd_weights = kd_weights * selected_scales
                    loss_kd = weighted_kl_distillation_loss(
                        teacher_logits[kd_valid],
                        logits[kd_valid],
                        kd_weights,
                        self.classifier_kd_temperature,
                    )
                    loss = loss + self.classifier_kd_weight * loss_kd
                classifier_kd_losses.append(float(loss_kd.detach()))

            density_mask = density_distance = density_threshold = None
            if self.boundary_mode in {"random_linf", "fgsm", "pgd_light"}:
                with torch.no_grad():
                    if self.reliability_scorer.mode in {
                        "mutual_information", "confidence"
                    }:
                        (
                            _,
                            _,
                            density_distance,
                            _,
                            _,
                            _,
                        ) = self._eligible_reliability_signals(
                            imgs,
                            batch_labels,
                            teacher_pool=teacher_pool,
                            require_bn=True,
                        )
                    else:
                        _, _, _, density_distance = self._reliability_teacher_signals(
                            imgs,
                            batch_labels,
                            require_bn=True,
                            teacher_pool=teacher_pool,
                        )
                    if density_distance is None:
                        density_distance = imgs.new_zeros(current_batch_size)
                    density_mask, density_threshold = density_gate(
                        density_distance,
                        self.boundary_config["density_tau"],
                        self.density_gate_mode,
                    )
                clamp_min, clamp_max = self._input_bounds(imgs)
                epsilon = float(self.boundary_config["adv_epsilon"])
                if self.boundary_mode == "random_linf":
                    adversarial_imgs = random_linf_attack(
                        imgs, epsilon, clamp_min, clamp_max
                    )
                elif self.boundary_mode == "fgsm":
                    adversarial_imgs = fgsm_attack(
                        self.global_model, imgs, batch_labels, epsilon,
                        clamp_min, clamp_max,
                    )
                else:
                    adversarial_imgs = pgd_light_attack(
                        self.global_model, imgs, batch_labels, epsilon,
                        self.boundary_config["pgd_steps"],
                        self.boundary_config["pgd_alpha"],
                        clamp_min, clamp_max,
                    )
                adversarial_logits = self.global_model(adversarial_imgs)
                adversarial_loss = density_gated_adversarial_loss(
                    adversarial_logits, batch_labels, weights, density_mask,
                    self.boundary_config["lambda_adv"],
                )
                loss = loss + adversarial_loss
                adversarial_losses.append(float(adversarial_loss.detach()))
                self._boundary_gate_batches.append({
                    "gate": density_mask.detach().cpu(),
                    "distance": density_distance.detach().cpu(),
                    "tau": density_threshold,
                    "adversarial_loss": float(adversarial_loss.detach()),
                })
            elif self.boundary_mode != "none":
                if self.boundary_mode == "margin_regularization":
                    regularizer = margin_regularization_loss(
                        logits, batch_labels, weights,
                        self.boundary_config["margin_target"],
                        self.boundary_config["margin_lambda"],
                    )
                elif self.boundary_mode == "prototype_margin":
                    regularizer = prototype_margin_loss(
                        features, batch_labels, active_prototypes, weights,
                        self.boundary_config["margin_target"],
                        self.boundary_config["margin_lambda"],
                    )
                else:
                    raise ValueError(f"Unsupported boundary mode: {self.boundary_mode}")
                loss = loss + regularizer
                self._boundary_regularizer_batches.append(float(regularizer.detach()))

            if self.reliability_logger is not None:
                # Correctness is the existing synthetic-label proxy from the
                # global classifier, not a true held-out oracle classifier.
                singleton_log_fields = {}
                if self.singleton_reliability_mode != "disabled":
                    singleton_log_fields = {
                        "singleton_mask": singleton_mask,
                        "singleton_mode": self.singleton_reliability_mode,
                        "singleton_expert_available": singleton_available,
                    }
                self.reliability_logger.add_batch(
                    weights,
                    batch_labels,
                    source_ids,
                    logits.detach().argmax(dim=1).eq(batch_labels),
                    self.reliability_scorer.last_missing_signals,
                    density_gate=density_mask,
                    density_distance=density_distance,
                    density_tau=density_threshold,
                    eligible_expert_count=eligible_expert_count,
                    **singleton_log_fields,
                )
            loss.backward()
            grad_is_finite = all(
                param.grad is None or torch.isfinite(param.grad).all()
                for param in self.global_model.parameters()
            )
            if torch.isfinite(loss) and grad_is_finite:
                self.optimizer_c.step()
            else:
                self.optimizer_c.zero_grad()
                print(
                    f"[Classifier Training] Skipped update due to non-finite loss "
                    f"or gradient (batch {i}/{num_batches})."
                )

        self.last_classifier_losses = {
            "loss_replay": float(np.mean(replay_losses)) if replay_losses else None,
            "loss_adv": float(np.mean(adversarial_losses)) if adversarial_losses else None,
        }

        if self.classifier_distillation:
            self.last_classifier_losses.update({
                "loss_hard": (
                    float(np.mean(replay_losses)) if replay_losses else None
                ),
                "loss_kd": (
                    float(np.mean(classifier_kd_losses))
                    if classifier_kd_losses else None
                ),
                "kd_valid_samples": kd_valid_samples,
                "kd_ineligible_samples": kd_ineligible_samples,
                "classifier_kd_weighting": self.classifier_kd_weighting,
            })
            terms = self.last_classifier_losses
            print(
                "[Classifier Distillation] "
                f"L_hard={terms['loss_hard']:.6f} "
                f"L_kd={terms['loss_kd']:.6f} "
                f"weight={self.classifier_kd_weight:.6f} "
                f"temperature={self.classifier_kd_temperature:.6f} "
                f"weighting={self.classifier_kd_weighting} "
                f"valid={terms['kd_valid_samples']} "
                f"ineligible={terms['kd_ineligible_samples']}"
            )

        if self.reliability_logger is not None:
            self.reliability_logger.finish_consolidation(
                self.reliability_scorer.mode
            )
        if self.boundary_mode in {"random_linf", "fgsm", "pgd_light"}:
            gates = torch.cat([batch["gate"] for batch in self._boundary_gate_batches])
            record = {
                "consolidation": len(self.boundary_metrics["consolidations"]),
                "accepted": int(gates.sum()),
                "total": int(gates.numel()),
                "adversarial_replay_acceptance_ratio": float(gates.float().mean()),
                "mean_adversarial_loss": float(np.mean([
                    batch["adversarial_loss"] for batch in self._boundary_gate_batches
                ])),
                "density_tau": self.boundary_config["density_tau"],
                "density_tau_policy": (
                    "all" if self.density_gate_mode == "all"
                    else "per_batch_median" if self.boundary_config["density_tau"] is None
                    else "fixed"
                ),
            }
            self.boundary_metrics["consolidations"].append(record)
            print(
                "[Boundary] "
                f"mode={self.boundary_mode} L_adv={record['mean_adversarial_loss']:.6f} "
                f"density_acceptance={record['adversarial_replay_acceptance_ratio']:.6f} "
                f"({record['accepted']}/{record['total']})"
            )
            self._boundary_gate_batches = []
            self._write_boundary_log()
        elif self.boundary_mode in {"margin_regularization", "prototype_margin"}:
            values = self._boundary_regularizer_batches
            record = {
                "consolidation": len(self.boundary_metrics["consolidations"]),
                "regularizer": self.boundary_mode,
                "margin_target": float(self.boundary_config["margin_target"]),
                "margin_lambda": float(self.boundary_config["margin_lambda"]),
                "mean_regularizer_loss": float(np.mean(values)) if values else 0.0,
                "active_batches": int(sum(value > 0.0 for value in values)),
                "total_batches": len(values),
            }
            self.boundary_metrics["consolidations"].append(record)
            print(
                "[Boundary] "
                f"mode={self.boundary_mode} L_margin={record['mean_regularizer_loss']:.6f} "
                f"active_batches={record['active_batches']}/{record['total_batches']}"
            )
            self._boundary_regularizer_batches = []
            self._write_boundary_log()

    def KD_loss(self, student_logits, labels, T=2.0):
        return F.cross_entropy(student_logits / T, labels)

    def _write_paper_log(self):
        if self.offlog:
            atomic_write_json(
                os.path.join(self.save_folder, "paper_v1_log.json"), self._paper_records
            )

    def _norm_stats(self, reference):
        """Loader normalization mean/std shaped (1, C, 1, 1); same values as _input_bounds."""

        if "cifar" in self.dataset.lower():
            mean, std = [0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761]
        else:
            mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        return (reference.new_tensor(mean).view(1, -1, 1, 1),
                reference.new_tensor(std).view(1, -1, 1, 1))

    def _input_bounds(self, reference):
        """Normalized valid image range used by CIFAR/ImageNet data pipelines."""

        if "cifar" in self.dataset.lower():
            mean = [0.5071, 0.4867, 0.4408]
            std = [0.2675, 0.2565, 0.2761]
        else:
            mean = [0.485, 0.456, 0.406]
            std = [0.229, 0.224, 0.225]
        shape = (1, len(mean)) + (1,) * (reference.ndim - 2)
        mean = reference.new_tensor(mean).view(shape)
        std = reference.new_tensor(std).view(shape)
        return -mean / std, (1.0 - mean) / std

    def _collect_real_boundary_observations(self, task, seen_classes):
        """Collect logits/features from seen real test tasks under no_grad."""

        features, targets, true_margins, top_margins = [], [], [], []
        max_batches = self.boundary_config["boundary_diagnostic_max_batches"]
        with torch.no_grad():
            for test_task in range(min(int(task) + 1, self.num_tasks)):
                for client in self.clients:
                    for batch_index, (inputs, batch_targets) in enumerate(
                        client.load_test_data(task=test_task)
                    ):
                        if max_batches is not None and batch_index >= int(max_batches):
                            break
                        inputs = inputs[0] if isinstance(inputs, list) else inputs
                        max_samples = self.boundary_config["boundary_diagnostic_max_samples_per_batch"]
                        if max_samples is not None:
                            inputs = inputs[:int(max_samples)]
                            batch_targets = batch_targets[:int(max_samples)]
                        inputs = inputs.to(self.device)
                        batch_targets = batch_targets.to(self.device)
                        batch_features, logits = model_outputs_and_features(
                            self.global_model, inputs
                        )
                        features.append(batch_features.detach().reshape(batch_features.shape[0], -1).cpu())
                        targets.append(batch_targets.detach().cpu())
                        true_margins.append(classification_margins(logits, batch_targets).cpu())
                        top_margins.append(top_two_margins(logits).cpu())
        if not targets:
            return None
        all_features = torch.cat(features)
        all_targets = torch.cat(targets)
        return {
            "features": all_features,
            "targets": all_targets,
            "true_margins": torch.cat(true_margins),
            "top_margins": torch.cat(top_margins),
            "prototypes": class_prototypes(all_features, all_targets, seen_classes),
        }

    def _collect_training_prototypes(self, task, seen_classes):
        """Update a bounded real-train exemplar cache and recompute centers."""

        del task  # Clients already hold their current task's real training split.
        max_batches = self.boundary_config["boundary_diagnostic_max_batches"]
        sample_cap = max(1, int(
            self.boundary_config["boundary_prototype_samples_per_class"]
        ))
        seen_set = set(int(label) for label in seen_classes)
        for client in self.clients:
            loader = DataLoader(
                client.train_data, batch_size=self.batch_size,
                shuffle=True, drop_last=False,
            )
            for batch_index, (inputs, batch_targets) in enumerate(loader):
                if max_batches is not None and batch_index >= int(max_batches):
                    break
                inputs = inputs[0] if isinstance(inputs, list) else inputs
                max_samples = self.boundary_config["boundary_diagnostic_max_samples_per_batch"]
                if max_samples is not None:
                    inputs = inputs[:int(max_samples)]
                    batch_targets = batch_targets[:int(max_samples)]
                for sample, label_tensor in zip(inputs, batch_targets):
                    label = int(label_tensor)
                    if label not in seen_set:
                        continue
                    samples = self._boundary_prototype_samples.setdefault(label, [])
                    if len(samples) < sample_cap:
                        samples.append(sample.detach().cpu().clone())
                if all(
                    len(self._boundary_prototype_samples.get(int(label), [])) >= sample_cap
                    for label in client.current_labels
                ):
                    break

        cached_inputs, cached_targets = [], []
        for label in sorted(seen_set):
            samples = self._boundary_prototype_samples.get(label, [])
            cached_inputs.extend(samples)
            cached_targets.extend([label] * len(samples))
        if not cached_targets:
            return {}
        cached_inputs = torch.stack(cached_inputs)
        cached_targets = torch.tensor(cached_targets, dtype=torch.long)
        feature_batches = []
        with torch.no_grad():
            for start in range(0, len(cached_targets), max(1, self.batch_size)):
                batch = cached_inputs[start:start + self.batch_size].to(self.device)
                batch_features, _ = model_outputs_and_features(self.global_model, batch)
                feature_batches.append(
                    batch_features.detach().reshape(batch_features.shape[0], -1).cpu()
                )
        return class_prototypes(
            torch.cat(feature_batches), cached_targets, seen_classes
        )

    def _margin_diagnostic_summary(self, true_margins, top_margins):
        config = self.boundary_config
        kwargs = {
            "threshold": config["boundary_margin_threshold"],
            "band": config["boundary_margin_band"],
            "bins": config["boundary_histogram_bins"],
            "value_range": config["boundary_histogram_range"],
        }
        return {
            "true_class_margin": summarize_margins(true_margins, **kwargs),
            "top1_top2_margin": summarize_margins(top_margins, **kwargs),
        }

    def _record_boundary_diagnostics(self, task, global_round, seen_classes=None):
        """Observe real/synthetic margins and feature geometry without side effects."""

        if not self.boundary_diagnostics_enabled:
            return
        seen_classes = self.get_seen_classes() if seen_classes is None else sorted(set(seen_classes))
        if not seen_classes:
            return
        try:
            with preserve_diagnostic_state(self.global_model, self.global_generator):
                self.global_model.eval()
                self.global_generator.eval()
                real = self._collect_real_boundary_observations(task, seen_classes)
                if real is None:
                    return

                samples_per_class = max(
                    1, int(self.boundary_config["boundary_diagnostic_samples_per_class"])
                )
                synthetic_targets = torch.tensor(
                    seen_classes, device=self.device, dtype=torch.long
                ).repeat_interleave(samples_per_class)
                with torch.no_grad():
                    noise = torch.randn(len(synthetic_targets), self.nz, device=self.device)
                    synthetic_inputs = self.global_generator(noise, synthetic_targets)
                    _, synthetic_logits = model_outputs_and_features(
                        self.global_model, synthetic_inputs
                    )
                    synthetic_true_margins = classification_margins(
                        synthetic_logits, synthetic_targets
                    ).cpu()
                    synthetic_top_margins = top_two_margins(synthetic_logits).cpu()

                prototypes = self._collect_training_prototypes(task, seen_classes)
                drift = prototype_drift(self._previous_boundary_prototypes, prototypes)
                matrix_labels, matrix = class_center_distance_matrix(
                    prototypes, seen_classes
                )
                off_diagonal = matrix[~torch.eye(
                    len(matrix_labels), dtype=torch.bool
                )] if len(matrix_labels) > 1 else torch.empty(0)
                matrix_summary = {
                    "class_labels": matrix_labels,
                    "shape": list(matrix.shape),
                    "minimum_off_diagonal": float(off_diagonal.min()) if off_diagonal.numel() else None,
                    "maximum_off_diagonal": float(off_diagonal.max()) if off_diagonal.numel() else None,
                    "mean_off_diagonal": float(off_diagonal.mean()) if off_diagonal.numel() else None,
                    "matrix_file": None,
                }
                if self.boundary_config["boundary_save_center_matrix"]:
                    matrix_dir = os.path.join(self.save_folder, "boundary_matrices")
                    os.makedirs(matrix_dir, exist_ok=True)
                    matrix_name = f"class_center_task_{int(task)}.npy"
                    np.save(os.path.join(matrix_dir, matrix_name), matrix.numpy())
                    matrix_summary["matrix_file"] = os.path.join(
                        "boundary_matrices", matrix_name
                    )

                record = {
                    "task": int(task),
                    "global_round": int(global_round),
                    "num_seen_classes": len(seen_classes),
                    "feature_extractor": (
                        "BaseHeadSplit.get_proto: features=global_model.base(inputs); "
                        "logits=global_model.head(features)"
                    ),
                    "prototype_source": (
                        "bounded real-training exemplar cache through the current global classifier"
                    ),
                    "real_test": self._margin_diagnostic_summary(
                        real["true_margins"], real["top_margins"]
                    ),
                    "synthetic_replay": self._margin_diagnostic_summary(
                        synthetic_true_margins, synthetic_top_margins
                    ),
                    "prototype_drift": {
                        "per_class_l2": {str(label): value for label, value in drift.items()},
                        "mean_l2": float(np.mean(list(drift.values()))) if drift else None,
                        "maximum_l2": max(drift.values()) if drift else None,
                        "shared_class_count": len(drift),
                    },
                    "class_center_distance": matrix_summary,
                }
                self._current_boundary_prototypes = prototypes
                self._previous_boundary_prototypes = {
                    label: center.clone() for label, center in prototypes.items()
                }
                self.boundary_metrics["diagnostics"].append(record)
                self._write_boundary_log()
                print(
                    "[Boundary Diagnostics] "
                    f"task={task} real_margin={record['real_test']['true_class_margin']['mean']:.6f} "
                    f"synthetic_margin={record['synthetic_replay']['true_class_margin']['mean']:.6f} "
                    f"boundary_ratio={record['real_test']['true_class_margin']['boundary_sample_ratio']:.6f}"
                )
        except Exception as error:
            print(f"[Boundary Diagnostics] skipped: {error}")

    def _record_generator_forgetting_diagnostics(
        self, task, global_round=None
    ):
        """Persist fixed-latent oracle metrics for previously consolidated classes."""

        # This first check is intentionally side-effect free: default-off runs do
        # no class discovery, model loading, generation, or filesystem access.
        if not getattr(self, "generator_diagnostics_enabled", False):
            return
        if not getattr(self, "offlog", False):
            return

        try:
            oracle = getattr(self, "_oracle_classifier", None)
            if oracle is None:
                checkpoint_path = os.path.abspath(os.path.expanduser(
                    os.fspath(self.oracle_classifier_path)
                ))
                manifest_path = os.path.join(
                    os.path.dirname(checkpoint_path), "manifest.json"
                )
                with open(manifest_path, "r") as handle:
                    manifest = json.load(handle)
                # main.py runs with sys.path rooted at system/, so the top-level
                # scripts/ package isn't importable by default; add the repo root.
                import sys as _sys
                _repo_root = os.path.dirname(os.path.dirname(os.path.dirname(
                    os.path.dirname(os.path.abspath(__file__)))))
                if _repo_root not in _sys.path:
                    _sys.path.insert(0, _repo_root)
                from scripts.train_oracle_classifier import build_oracle_model

                oracle = build_oracle_model(
                    manifest["arch"],
                    int(manifest["num_classes"]),
                    self.device,
                )
                state_dict = torch.load(
                    checkpoint_path, map_location=self.device, weights_only=True
                )
                oracle.load_state_dict(state_dict)
                self._oracle_classifier = oracle

            oracle.to(self.device)
            oracle.eval()
            oracle.requires_grad_(False)

            # "Old" means the exact seen-class snapshot retained after the
            # preceding consolidated boundary, independent of task numbering.
            old_classes = sorted(set(getattr(
                self, "_generator_diagnostics_seen_classes", []
            )))
            current_seen_classes = sorted(set(self.get_seen_classes()))
            record = {
                "task": int(task),
                "old_classes": old_classes,
                "old_class_oracle_accuracy": None,
                "accuracy_by_class": {},
                "mean_uncertainty": None,
                "mean_bn_distance": None,
                "class_coverage": {
                    "covered": 0,
                    "expected": len(old_classes),
                    "coverage": 0.0,
                },
                "classwise_kid": {},
                "taskwise_kid": None,
                "kid_note": (
                    "No previously consolidated classes were available."
                ),
                "generator_forgetting": None,
                "accuracy_drop_by_class": None,
            }
            if old_classes:
                latent_bank = getattr(self, "_generator_latent_bank", None)
                if latent_bank is None:
                    latent_bank = FixedLatentBank(
                        self.nz,
                        self.num_classes,
                        self.generator_diagnostics_samples_per_class,
                        self.generator_diagnostics_seed,
                    )
                    self._generator_latent_bank = latent_bank
                record = run_generator_diagnostics(
                    self.global_generator,
                    oracle,
                    latent_bank,
                    task,
                    old_classes,
                    self.device,
                )
            record["global_round"] = (
                int(global_round) if global_round is not None else None
            )

            global_dir = os.path.join(self.save_folder, "Global")
            json_name = f"generator_metrics_task_{int(task)}.json"
            csv_name = f"generator_metrics_task_{int(task)}.csv"
            atomic_write_json(
                os.path.join(global_dir, json_name), record, json_name
            )
            self._atomic_write_generator_metrics_csv(
                os.path.join(global_dir, csv_name), record
            )
            self._generator_diagnostics_seen_classes = current_seen_classes
        except Exception as error:
            print(
                "[Generator Diagnostics] Warning: diagnostics failed and will "
                f"be disabled: {error}"
            )
            self.generator_diagnostics_enabled = False

    @staticmethod
    def _atomic_write_generator_metrics_csv(path, record):
        """Atomically write one flat row per old class (or one summary row)."""

        fieldnames = [
            "task",
            "global_round",
            "class_id",
            "class_oracle_accuracy",
            "old_class_oracle_accuracy",
            "mean_uncertainty",
            "mean_bn_distance",
            "coverage_covered",
            "coverage_expected",
            "coverage",
            "classwise_kid",
            "taskwise_kid",
            "generator_forgetting",
            "accuracy_drop",
        ]
        coverage = record["class_coverage"]
        old_classes = record["old_classes"] or [None]
        rows = []
        for class_id in old_classes:
            key = None if class_id is None else str(class_id)
            rows.append({
                "task": record["task"],
                "global_round": record.get("global_round"),
                "class_id": class_id,
                "class_oracle_accuracy": (
                    record["accuracy_by_class"].get(key)
                    if key is not None else None
                ),
                "old_class_oracle_accuracy": record["old_class_oracle_accuracy"],
                "mean_uncertainty": record["mean_uncertainty"],
                "mean_bn_distance": record["mean_bn_distance"],
                "coverage_covered": coverage["covered"],
                "coverage_expected": coverage["expected"],
                "coverage": coverage["coverage"],
                "classwise_kid": (
                    record["classwise_kid"].get(key)
                    if key is not None else None
                ),
                "taskwise_kid": record["taskwise_kid"],
                "generator_forgetting": record["generator_forgetting"],
                "accuracy_drop": (
                    (record["accuracy_drop_by_class"] or {}).get(key)
                    if key is not None else None
                ),
            })

        directory = os.path.dirname(os.path.abspath(os.fspath(path)))
        os.makedirs(directory, exist_ok=True)
        fd, temporary_path = tempfile.mkstemp(
            prefix=f".{os.path.basename(os.fspath(path))}.", dir=directory
        )
        try:
            with os.fdopen(fd, "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, path)
        except Exception:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass
            raise

    def _write_boundary_log(self):
        if not self.offlog or self.boundary_metrics is None:
            return
        path = os.path.join(self.save_folder, "boundary_log.json")
        payload = {
            "mode": self.boundary_mode,
            "diagnostics_enabled": self.boundary_diagnostics_enabled,
            "margin_definition": "true_class_logit - maximum_other_class_logit",
            "regularizer_consolidations": self.boundary_metrics["consolidations"],
            "tasks": self.boundary_metrics["diagnostics"],
        }
        atomic_write_json(path, payload, "boundary_log.json")

    def _write_expert_cache_log(
        self, boundary, global_round, seen_classes=None
    ):
        if not self.offlog:
            return
        seen_classes = (
            self.get_seen_classes()
            if seen_classes is None
            else list(seen_classes)
        )
        records = getattr(self, "_expert_cache_records", None)
        if records is None:
            records = []
            self._expert_cache_records = records
        records.append({
            "boundary": int(boundary),
            "global_round": int(global_round),
            "mode": self.expert_cache_config["expert_cache_mode"],
            "classes_with_zero_current_experts": list(
                self.expert_cache.missing_expert_classes(
                    self.client_info_dict, seen_classes
                )
            ),
            "classes_with_zero_current_or_cached_experts": list(
                self.expert_cache.missing_current_or_cached_classes(
                    self.client_info_dict, seen_classes
                )
            ),
            "cache_size": len(self.expert_cache._entries),
        })
        path = os.path.join(self.save_folder, "expert_cache_log.json")
        atomic_write_json(path, records, "expert_cache_log.json")

    def _record_boundary_robustness(self, task, global_round):
        """Evaluate real test data under FGSM/PGD without changing RNG or mode."""

        if (
            self.boundary_mode == "none"
            or not bool(self.boundary_config["boundary_robust_eval"])
        ):
            return
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.random.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        was_training = self.global_model.training
        try:
            self.global_model.eval()
            per_attack = {}
            epsilon = float(self.boundary_config["adv_epsilon"])
            for attack in ("fgsm", "pgd_light"):
                per_task = []
                for test_task in range(min(int(task) + 1, self.num_tasks)):
                    correct = total = 0
                    for client in self.clients:
                        loader = client.load_test_data(task=test_task)
                        first_parameter = next(self.global_model.parameters())
                        dummy = first_parameter.new_empty(1, 3, self.img_size, self.img_size)
                        clamp_min, clamp_max = self._input_bounds(dummy)
                        batch_correct, batch_total = evaluate_robust_accuracy(
                            self.global_model, loader, self.device, attack, epsilon,
                            self.boundary_config["pgd_steps"],
                            self.boundary_config["pgd_alpha"], clamp_min, clamp_max,
                            self.boundary_config["robust_eval_max_batches"],
                        )
                        correct += batch_correct
                        total += batch_total
                    per_task.append({
                        "task": test_task,
                        "correct": correct,
                        "total": total,
                        "accuracy": correct / total if total else None,
                    })
                valid = [item["accuracy"] for item in per_task if item["accuracy"] is not None]
                per_attack[attack] = {
                    "per_task": per_task,
                    "average_accuracy": float(np.mean(valid)) if valid else None,
                }
            record = {
                "task": int(task),
                "global_round": int(global_round),
                "epsilon": epsilon,
                "pgd_steps": int(self.boundary_config["pgd_steps"]),
                "pgd_alpha": self.boundary_config["pgd_alpha"],
                **per_attack,
            }
            self.boundary_metrics["robust_accuracy"].append(record)
            print(
                "[Boundary Robustness] "
                f"FGSM={per_attack['fgsm']['average_accuracy']} "
                f"PGD={per_attack['pgd_light']['average_accuracy']}"
            )
        except Exception as error:
            print(f"[Boundary Robustness] skipped: {error}")
        finally:
            self.global_model.train(was_training)
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.random.set_rng_state(torch_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)

    def _record_calibration(self, task, global_round):
        """Best-effort ECE on real test predictions without perturbing RNG state."""

        if self.reliability_logger is None:
            return
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.random.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        was_training = self.global_model.training
        try:
            logits_batches, target_batches = [], []
            self.global_model.eval()
            with torch.no_grad():
                for test_task in range(min(int(task) + 1, self.num_tasks)):
                    for client in self.clients:
                        for batch_index, (inputs, targets) in enumerate(
                            client.load_test_data(task=test_task)
                        ):
                            max_batches = getattr(self.args, "ece_max_batches", None)
                            if max_batches is not None and batch_index >= int(max_batches):
                                break
                            if isinstance(inputs, list):
                                inputs[0] = inputs[0].to(self.device)
                            else:
                                inputs = inputs.to(self.device)
                            targets = targets.to(self.device)
                            logits_batches.append(self.global_model(inputs).cpu())
                            target_batches.append(targets.cpu())
            if not logits_batches:
                return
            logits = torch.cat(logits_batches)
            targets = torch.cat(target_batches)
            bins = int(getattr(self.args, "ece_bins", 15))
            temperature = float(
                getattr(self.args, "calibration_temperature", 1.0)
            )
            ece = expected_calibration_error(
                logits, targets, bins=bins, temperature=temperature
            )
            self.reliability_logger.add_calibration(
                ece=ece,
                task=task,
                global_round=global_round,
                num_samples=targets.numel(),
                bins=bins,
                temperature=temperature,
            )
        except Exception as error:
            print(f"[Calibration] ECE skipped: {error}")
        finally:
            self.global_model.train(was_training)
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.random.set_rng_state(torch_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)

    def _record_privacy_proxies(self, task, seen_classes=None):
        """Persist bounded, read-only heuristic privacy-risk measurements."""

        if not (self.offlog and self.robustness_config["privacy_proxies"]):
            return
        cap = max(1, int(self.robustness_config["privacy_max_samples"]))
        seen_classes = self.get_seen_classes() if seen_classes is None else list(seen_classes)
        if not seen_classes:
            return
        try:
            with preserve_diagnostic_state(self.global_model, self.global_generator):
                self.global_model.eval()
                self.global_generator.eval()
                real_images, real_targets = [], []
                heldout_images, heldout_targets = [], []
                for client in self.clients:
                    for index in range(len(client.train_data)):
                        if len(real_targets) >= cap:
                            break
                        item = client.train_data[index]
                        image = item[0][0] if isinstance(item[0], list) else item[0]
                        real_images.append(torch.as_tensor(image).detach().cpu())
                        real_targets.append(int(item[1]))
                    if len(real_targets) >= cap:
                        break
                for client in self.clients:
                    loader = client.load_test_data(task=min(int(task), self.num_tasks - 1))
                    for inputs, targets in loader:
                        inputs = inputs[0] if isinstance(inputs, list) else inputs
                        remaining = cap - len(heldout_targets)
                        if remaining <= 0:
                            break
                        heldout_images.extend(inputs[:remaining].detach().cpu())
                        heldout_targets.extend(int(value) for value in targets[:remaining])
                    if len(heldout_targets) >= cap:
                        break
                if not real_images:
                    return

                sample_count = min(cap, max(2, len(real_images)))
                labels = torch.tensor(
                    [seen_classes[index % len(seen_classes)] for index in range(sample_count)],
                    dtype=torch.long, device=self.device,
                )
                with torch.no_grad():
                    noise = torch.randn(sample_count, self.nz, device=self.device)
                    generated = self.global_generator(noise, labels).detach().cpu()
                real = torch.stack(real_images[:cap])
                distances = nearest_neighbor_distances(generated, real)
                record = {
                    "task": int(task),
                    "proxy_notice": (
                        "Heuristic privacy-risk proxies only; no formal privacy guarantee."
                    ),
                    "nn_distance": {
                        "space": "normalized_input_pixel_l2",
                        **memorization_summary(
                            distances,
                            self.robustness_config["memorization_tau"],
                        ),
                    },
                }
                record["generator_memorization_score"] = record["nn_distance"][
                    "generator_memorization_score"
                ]
                if heldout_images and heldout_targets:
                    with torch.no_grad():
                        member_logits = self.global_model(real.to(self.device))
                        heldout = torch.stack(heldout_images[:cap])
                        heldout_logits = self.global_model(heldout.to(self.device))
                    record["membership_inference_proxy"] = membership_inference_proxy(
                        member_logits.cpu(), torch.tensor(real_targets[:len(real)]),
                        heldout_logits.cpu(), torch.tensor(heldout_targets[:len(heldout)]),
                    )
                self._privacy_records.append(record)
            path = os.path.join(self.save_folder, "privacy_log.json")
            atomic_write_json(
                path, {"consolidations": self._privacy_records}, "privacy_log.json"
            )
            print(
                "[Privacy proxy] input-NN min="
                f"{record['nn_distance']['min']} score="
                f"{record['generator_memorization_score']} (heuristic only)"
            )
        except Exception as error:
            print(f"[Privacy proxy] skipped: {error}")

    def visualize_synthetic_data(self, task):
        debug_dir = os.path.join("output_debug", self.args.dataset, f"task_{task}")
        os.makedirs(debug_dir, exist_ok=True)
        
        self.global_generator.eval()
        
        all_seen_classes = set()
        for client in self.clients:
            all_seen_classes.update(client.classes_so_far)
        
        all_seen_classes = sorted(list(all_seen_classes))
        
        if not all_seen_classes:
            print("No seen classes found to visualize.")
            return

        print(f"[Vis] Generating samples for {len(all_seen_classes)} seen classes: {all_seen_classes}")

        with torch.no_grad():
            labels = torch.tensor(all_seen_classes, dtype=torch.long).to(self.device)
            z = torch.randn(len(labels), self.nz).to(self.device)
            
            imgs = self.global_generator(z, labels)
            stats = self.global_generator.stats
            
            save_path = os.path.join(debug_dir, f"all_seen_classes_task_{task}.png")
            save_image(imgs, save_path, nrow=5 if self.dataset == 'CIFAR10' else 10 if self.dataset == 'CIFAR100' else 50, normalize=False)
            print(f"[Vis] Saved all-class grid to {save_path}")

    def _distillation_temperature(self):
        kd = float(getattr(self.args, "kd", 0.5))
        return 1.0 / kd if kd > 0.0 else 2.0

    def _make_distillation_transfer_set(self):
        """Generate the shared transfer inputs used in both KD directions.

        ``logit_distillation`` fixes its first generator-produced batch for the
        whole run. ``synthetic_distillation`` refreshes the batch from the
        current consolidated global generator on every server update.
        """

        if (
            self.heterogeneity_config.aggregation_mode == "logit_distillation"
            and self._fixed_logit_transfer_inputs is not None
        ):
            inputs, labels = self._fixed_logit_transfer_inputs
            self._distill_transfer_labels = labels
            return inputs

        sample_count = self.heterogeneity_config.distill_transfer_size
        seen_classes = self.get_seen_classes() or list(range(self.num_classes))
        labels = torch.tensor(
            [seen_classes[index % len(seen_classes)] for index in range(sample_count)],
            dtype=torch.long,
            device=self.device,
        )
        generator_was_training = self.global_generator.training
        self.global_generator.eval()
        with torch.no_grad():
            z = torch.randn(sample_count, self.nz, device=self.device)
            inputs = self.global_generator(z, labels).detach()
        self.global_generator.train(generator_was_training)
        self._distill_transfer_labels = labels
        if self.heterogeneity_config.aggregation_mode == "logit_distillation":
            self._fixed_logit_transfer_inputs = (inputs, labels)
        return inputs

    def _receive_distillation_models(self):
        """Capture teachers without treating model parameters as wire payloads."""

        self.uploaded_ids = []
        self.uploaded_weights = []
        self.uploaded_models = []
        self.client_info_dict = {}
        total_samples = sum(len(client.train_data) for client in self.selected_clients)
        if total_samples <= 0:
            return
        for client in self.selected_clients:
            uploaded_model = (
                self.robustness_scenario.corrupt_upload(client.id, client.model)
                if self.robustness_scenario.enabled else client.model
            )
            sample_count = len(client.train_data)
            self.uploaded_ids.append(client.id)
            self.uploaded_weights.append(sample_count / total_samples)
            self.uploaded_models.append(uploaded_model)
            self.client_info_dict[client.id] = {
                "model": copy.deepcopy(uploaded_model),
                "label": list(client.classes_so_far),
                "sample_count": sample_count,
            }

    def _distillation_weights(self, teachers, transfer_inputs):
        sample_counts = torch.tensor(
            [
                max(0, int(info.get("sample_count", 0)))
                for info in self.client_info_dict.values()
            ],
            device=self.device,
            dtype=transfer_inputs.dtype,
        )
        if sample_counts.sum() <= 0:
            sample_counts.fill_(1.0)
        teacher_weights = sample_counts / sample_counts.sum()

        with torch.no_grad():
            ensemble = torch.stack([
                teacher.eval().to(self.device)(transfer_inputs)
                for teacher in teachers
            ])
            trust = None
            if self.client_trust:
                trust = float(np.mean([
                    self.client_trust.get(client_id, 1.0)
                    for client_id in self.client_info_dict
                ]))
            sample_reliability = self.reliability_scorer.score(
                ensemble,
                targets=self._distill_transfer_labels,
                trust=trust,
            )
        return teacher_weights[:, None] * sample_reliability[None, :]

    def _server_distillation_update(self, timer_key):
        if not self.client_info_dict:
            print("[Distillation] No client teachers; server model unchanged.")
            return
        self._bind_classifier_optimizer()
        transfer_inputs = self._make_distillation_transfer_set()
        self._distill_transfer_inputs = transfer_inputs
        teachers = [info["model"] for info in self.client_info_dict.values()]
        weights = self._distillation_weights(teachers, transfer_inputs)
        with self.server_distillation_timer.measure(timer_key):
            loss = server_distill(
                self.global_model,
                teachers,
                transfer_inputs,
                weights,
                self._distillation_temperature(),
                optimizer=self.optimizer_c,
            )
        self.last_distillation_loss = float(loss)
        upload_clients = [
            next(client for client in self.clients if client.id == client_id)
            for client_id in self.client_info_dict
        ]
        self._record_distillation_communication(
            upload_clients, "uplink", len(transfer_inputs)
        )
        logit_bytes = len(upload_clients) * len(transfer_inputs) * self.num_classes * 4
        self.communication_accountant.record_uplink_bytes(logit_bytes)
        print(
            f"[Distillation] server loss={loss:.6f} teachers={len(teachers)} "
            f"transfer_samples={len(transfer_inputs)}"
        )

    def _broadcast_distillation(self):
        transfer_inputs = self._distill_transfer_inputs
        if transfer_inputs is None:
            transfer_inputs = self._make_distillation_transfer_set()
            self._distill_transfer_inputs = transfer_inputs
        self.global_model.eval()
        with torch.no_grad():
            server_logits = self.global_model(transfer_inputs).detach()
        for client in self.clients:
            client_distill(
                client.model,
                server_logits,
                transfer_inputs,
                self._distillation_temperature(),
                self.heterogeneity_config.client_distill_steps,
                optimizer=client.optimizer,
            )
            client.set_generator_parameters(self.global_generator)
        self._record_distillation_communication(
            self.clients, "downlink", len(transfer_inputs)
        )
        logit_bytes = len(self.clients) * len(transfer_inputs) * self.num_classes * 4
        self.communication_accountant.record_downlink_bytes(logit_bytes)
        self.communication_accountant.record_downlink(
            self.global_generator, len(self.clients)
        )

    def _distillation_round(self, timer_key):
        self._receive_distillation_models()
        if self.uploaded_models:
            self._server_distillation_update(timer_key)
        self.send_models()

    def receive_models(self):
        if not self.robustness_scenario.enabled:
            self.client_info_dict = {}
            for client in self.selected_clients:
                self.client_info_dict[client.id] = {
                    "model": copy.deepcopy(client.model),
                    "label": list(client.classes_so_far),
                }
                self._expert_cache_update_counter += 1
                self.expert_cache.update(
                    client.id,
                    client.model,
                    client.classes_so_far,
                    global_round=self._expert_cache_update_counter,
                )
            if getattr(self, "server_objective", "legacy") == "paper_v1":
                self._record_update_deviation()
            super().receive_models()
        else:
            super().receive_models()
            attacked_models = []
            self.client_info_dict = {}
            for client_id, model in zip(self.uploaded_ids, self.uploaded_models):
                attacked = self.robustness_scenario.corrupt_upload(client_id, model)
                attacked_models.append(attacked)
                client = next(c for c in self.selected_clients if c.id == client_id)
                self.client_info_dict[client_id] = {
                    "model": copy.deepcopy(attacked),
                    "label": list(client.classes_so_far),
                }
                self._expert_cache_update_counter += 1
                self.expert_cache.update(
                    client_id,
                    attacked,
                    client.classes_so_far,
                    global_round=self._expert_cache_update_counter,
                )
            self.uploaded_models = attacked_models
        model = self.uploaded_models[0] if self.uploaded_models else self.global_model
        self.communication_accountant.record_uplink(model, len(self.uploaded_models))

    def _record_update_deviation(self):
        """Delta_k = ||theta_k - theta_ref||; theta_ref is the model sent this round."""

        with torch.no_grad():
            reference = torch.cat([p.detach().view(-1) for p in self.global_model.parameters()])
            deltas = {
                client_id: float(torch.norm(torch.cat([
                    p.detach().view(-1) for p in info["model"].parameters()
                ]).to(reference.device) - reference))
                for client_id, info in self.client_info_dict.items()
            }
        factors = fedrua_paper_v1.update_deviation_factors(
            deltas, self.paper_cfg["paper_update_alpha"], self.paper_cfg["paper_update_tau"]
        )
        for client_id, factor in factors.items():
            self.client_info_dict[client_id]["update_deviation"] = deltas[client_id]
            self.client_info_dict[client_id]["update_factor"] = factor

    def send_models(self):
        if self.distillation_enabled:
            self._broadcast_distillation()
            return
        generator_recipients = []
        for client in self.clients:
            client.set_parameters(self.global_model)
            if (
                self.generator_broadcast_policy == "legacy_every_round"
                or self._client_generator_version[int(client.id)]
                != self._generator_version
            ):
                client.set_generator_parameters(self.global_generator)
                self._client_generator_version[int(client.id)] = (
                    self._generator_version
                )
                generator_recipients.append(client)
        self.communication_accountant.record_downlink(self.global_model, len(self.clients))
        if generator_recipients:
            self.communication_accountant.record_downlink(
                self.global_generator, len(generator_recipients)
            )


    def get_seen_classes(self):
        all_seen_classes = set()
        for client in self.clients:
            if hasattr(client, 'classes_so_far'):
                all_seen_classes.update(client.classes_so_far)
        return sorted(list(all_seen_classes))
