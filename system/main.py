import argparse
import copy
import json
import os
import sys
import time
import warnings
from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import torch
import torchvision
from flcore.common import legacy_protocol
from flcore.servers.server_genreplay import GenReplayServer
from flcore.servers.server_can import CANServer
from flcore.servers.server_lander import LANDERServer
from flcore.servers.server_feddms import SWITCHES as FEDDMS_SWITCHES, FedDMSServer
from flcore.servers.server_feddms_v2 import NUMERIC as FEDDMS_V2_NUMERIC, SWITCHES as FEDDMS_V2_SWITCHES, FedDMSv2Server
from flcore.servers.server_exemplar import CLIFServer, FEATServer, FedCBDRServer, FeDMRAServer
from flcore.servers.server_pro import PROServer
from flcore.servers.server_rescene import ReSCENEServer
from flcore.common import protocol as feddms_protocol
from flcore.servers.serveraffcl import FedAFFCL
from flcore.servers.serverala import FedALA
from flcore.servers.serveras import FedAS
from flcore.servers.serveravg import FedAvg
from flcore.servers.servercoplay import serverCoplay
from flcore.servers.serverdbe import FedDBE
from flcore.servers.serverdgr import serverDGR
from flcore.servers.serverfcil import FedFCIL
from flcore.servers.serverfedcil import serverFedCIL
from flcore.servers.serverfednova import FedNova
from flcore.servers.serverfedprox import FedProx
from flcore.servers.serverl2p import FedL2P
from flcore.servers.serverrefedplus import ReFedPlus
from flcore.servers.serverssi import FedSSI
from flcore.servers.serverstgm import FedSTGM
from flcore.servers.servertarget import FedTARGET
from flcore.servers.serverweit import FedWeIT
from flcore.trainmodel.AFFCL_models import AFFCLModel
from flcore.trainmodel.alexnet import *
from flcore.trainmodel.bilstm import *
from flcore.trainmodel.mobilenet_v2 import *
from flcore.trainmodel.models import *
from flcore.trainmodel.transformer import *
from flcore.trainmodel.vit_prompt_l2p import *
from utils import data_utils
from utils.seeding import seed_everything
from flcore.tracking import WandbTracker, normalize_wandb_config

warnings.simplefilter("ignore")

# Algorithms of the FedDMS framework; their configs go through the protocol checks.
FEDDMS_ALGORITHMS = {"GenReplay": GenReplayServer, "PRO": PROServer, "CAN": CANServer,
                     "FeDMRA": FeDMRAServer, "FedCBDR": FedCBDRServer, "FEAT": FEATServer, "CLIF": CLIFServer, "ReSCENE": ReSCENEServer,
                     "LANDER": LANDERServer, "FedDMS": FedDMSServer,
                     "FedDMSv2": FedDMSv2Server}


def run(args):
    # Previously only Torch was seeded, leaving NumPy-driven client selection
    # nondeterministic. Seed all training RNGs before any model/server is built.
    args.seed = seed_everything(getattr(args, "seed", 0))
    order, assign = None, None
    if getattr(args, "protocol_dir", None) or getattr(args, "protocol", None):
        order, assign, _ = feddms_protocol.arrays(args)  # built from configs/protocols, no files
    if args.algorithm in FEDDMS_ALGORITHMS or getattr(args, "common_protocol", False):
        feddms_protocol.validate(args, getattr(args, "explicit_keys", ()),
                                 extra_switches=tuple(FEDDMS_SWITCHES) if args.algorithm == "FedDMS" else
                                 (*FEDDMS_V2_SWITCHES, *FEDDMS_V2_NUMERIC) if args.algorithm == "FedDMSv2" else (),
                                 legacy=args.algorithm not in FEDDMS_ALGORITHMS)
        args.run_hashes = feddms_protocol.run_hashes(args, getattr(args, "config_path", None))
        for key in ("git_commit", "git_dirty_diff_sha256", "config_sha256", "requirements_lock_sha256"):
            setattr(args, key, args.run_hashes[key])  # flat scalars so the W&B config carries them
    if "CIFAR100" in args.dataset:
        data_utils.set_cifar100_data_dir(getattr(args, "data_dir", None))
        data_utils.set_cifar100_class_order_path(order)
    if "CIFAR" in args.dataset.upper() or args.dataset in data_utils.PROTOCOL_DATASETS:
        data_utils.set_cifar_data_mode(
            getattr(args, "cifar_data_mode", "legacy_full_raw"),
            getattr(args, "num_clients", None),
            assign,
        )
        if getattr(args, "cifar_data_mode", None) == "partitioned_normalized":
            data_utils.set_protocol_dataset(args.dataset, getattr(args, "data_dir", None),
                                            order,
                                            getattr(args, "train_rows_per_class", None),
                                            getattr(args, "test_images_per_class", None),
                                            getattr(args, "required_n_train", None))

    time_list = []
    model_str = args.model
    args.model_str = model_str

    for i in range(args.prev, args.times):
        print(f"\n============= Running time: {i}th =============")
        print("Creating server and clients ...")
        start = time.time()

        # Generate args.model
        if model_str == "CNN": # non-convex
            if "CIFAR100" in args.dataset:
                args.model = FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600).to(args.device)
            elif "CIFAR10" in args.dataset:
                args.model = FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600).to(args.device)
            elif "IMAGENET1k" in args.dataset:
                args.model = FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600).to(args.device)
            elif "IMAGENET1k224" in args.dataset:
                args.model = FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=179776).to(args.device)
            else:
                args.model = FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=10816).to(args.device)

        elif model_str == "ResNet50":
            args.model = torchvision.models.resnet50(pretrained=False, num_classes=args.num_classes).to(args.device)
        elif model_str == "ResNet50-pretrained":
            weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1
            args.model = torchvision.models.resnet50(weights=weights, num_classes=args.num_classes).to(args.device)
        elif model_str == "ResNet34":
            args.model = torchvision.models.resnet34(pretrained=False, num_classes=args.num_classes).to(args.device)
        elif model_str == "ResNet18-pretrained":
            backbone = torchvision.models.resnet18(
                weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1
            )
            in_features = backbone.fc.in_features
            backbone.fc = nn.Linear(in_features, args.num_classes)
            args.model = backbone.to(args.device)
        elif model_str == "ResNet18":
            args.model = torchvision.models.resnet18(pretrained=False, num_classes=args.num_classes).to(args.device)
        elif model_str == "Swin_t":
            args.model = torchvision.models.swin_t(weights=None, num_classes=args.num_classes).to(args.device)
        elif model_str == "AFFCLModel":    
            args.model = AFFCLModel(args).to(args.device)
        elif model_str == "VitL2P":
            args.model = VitL2P(
                num_classes=args.num_classes,
                n_prompts=args.n_prompts,
                prompt_length=args.prompt_length,
                prompt_pool=args.prompt_pool,
                pool_size=args.pool_size,
            ).to(args.device)
        else:
            raise NotImplementedError

        # select algorithm
        if args.algorithm == "FedAvg":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedAvg(args, i)
        
        elif args.algorithm == "FedProx":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedProx(args, i)
        
        elif args.algorithm == "FedNova":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedNova(args, i)
            
        elif args.algorithm == "FedSSI":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedSSI(args, i)

        elif args.algorithm == "ReFedPlus":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = ReFedPlus(args, i)

        elif args.algorithm == "FedALA":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedALA(args, i)

        elif args.algorithm == "FedDBE":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedDBE(args, i)

        elif args.algorithm == "FedWeIT":
            # args.model = None
            server = FedWeIT(args, i)

        elif args.algorithm == "PreciseFCL":
            # args.head = copy.deepcopy(args.model.classifier.fc_classifier)
            # args.model.classifier.fc_classifier = nn.Identity()
            # args.model.classifier = BaseHeadSplit_AFFCL(args.model.classifier, args.head)
            server = FedAFFCL(args, i)

        elif args.algorithm == 'FedAS':
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedAS(args, i)

        # elif args.algorithm == "FedFCIL":
        #     server = FedFCIL(args, i)
            
        elif args.algorithm == "FedSTGM":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedSTGM(args, i)

        elif args.algorithm == "FedTARGET":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedTARGET(args, i)

        elif args.algorithm == "FedL2P":
            if model_str != "VitL2P" or not args.prompt_pool:
                raise ValueError("FedL2P requires model=VitL2P and prompt_pool=true")
            checkpoint = getattr(args, "l2p_backbone_path", None)
            if checkpoint:
                args.model.load_backbone(checkpoint)
            else:
                print("Warning: FedL2P has no l2p_backbone_path. The frozen ViT is randomly initialized.")
            args.model.feat.requires_grad_(False)
            args.model.feat.prompt.requires_grad_(True)
            server = FedL2P(args, i)
        
        elif args.algorithm in FEDDMS_ALGORITHMS:
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FEDDMS_ALGORITHMS[args.algorithm](args, i)
        elif args.algorithm == "Coplay":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = serverCoplay(args, i)
        elif args.algorithm == "FedDGR":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = serverDGR(args, i)
        elif args.algorithm == "FedCIL":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = serverFedCIL(args, i)
        elif args.algorithm == "GLFC":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            from flcore.servers.serverGLFC import GLFCServer
            server = GLFCServer(args, i)
        elif args.algorithm == "MFCL":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            from flcore.servers.serverMLCL import MFCLServer
            server = MFCLServer(args, i)
        elif args.algorithm == "FedLwF":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            from flcore.servers.serverFedLwF import FedLwFServer
            server = FedLwFServer(args, i)
        else:
            print(args.algorithm)
            raise NotImplementedError

        tracker_config = normalize_wandb_config(args)
        if tracker_config["enabled"] and tracker_config["name"] is None:
            if getattr(args, "run_name", None) is not None:
                tracker_config["name"] = args.run_name
            else:
                tracker_config["name"] = f"{args.dataset}_{model_str}_{args.algorithm}_{args.optimizer}_lr{args.local_learning_rate}_{args.note}" if args.note else f"{args.dataset}_{model_str}_{args.algorithm}_{args.optimizer}_lr{args.local_learning_rate}"
        tracker = WandbTracker(tracker_config, vars(args), server.save_folder)
        server.tracker = tracker
        if getattr(args, "common_protocol", False) and args.algorithm not in FEDDMS_ALGORITHMS:
            legacy_protocol.attach(server)  # same global evaluation as the clean methods
        try:
            server.train()
        except BaseException:
            tracker.finish(exit_code=1)  # the dashboard must agree with the launcher's FAILED status
            raise
        tracker.finish()

        time_list.append(time.time()-start)

    print(f"\nAverage time cost: {round(np.average(time_list), 2)}s.")
    
    # Global average
    print("All done!")

if __name__ == "__main__":
    total_start = time.time()

    parser = argparse.ArgumentParser()
    parser.add_argument('--cfp', type=str, default=None, help='Configuration path for training')
    parser.add_argument('--note', type=str, default=None, help='Optional note to add to save name')
    parser.add_argument('--wandb', type=bool, default=False, help='Log on wandb')
    parser.add_argument('--offlog', type=bool, default=False, help='Save wandb logger')
    parser.add_argument('--log', type=bool, default=False, help='Print logger')
    parser.add_argument('--debug', type=bool, default=False, help='When use Debug, turn off forgetting')
    # parser.add_argument('--cpt', type=int, default=20, help='Class per task')
    parser.add_argument('--nt', type=int, default=None, help='Num tasks')
    parser.add_argument('--seval', action='store_true', help='Log Spatio Gradient')
    parser.add_argument('--teval', action='store_true', help='Log Temporal Gradient')
    parser.add_argument('--pca_eval', action='store_true', help='Log PCA Gradient')
    parser.add_argument('--generated_samples_per_class', type=int, default=100, help='Synthetic samples per class for server-side consolidation (GenReplay/FedDMS)')
    parser.add_argument('--gen_type', type=str, default='advanced', choices=['mlp', 'light_cnn', 'advanced', 'resnet'], help='Select generator complexity for ablation')
    parser.add_argument('--num_clients', type=int, default=None, help='Number of clients (overrides config file)')
    parser.add_argument('--run_name', type=str, default=None, help='Custom name for the run (overrides default naming scheme)')
    args = parser.parse_args()

    _is_yaml = str(args.cfp).lower().endswith(('.yaml', '.yml'))
    with open(args.cfp, 'r') as f:
        if _is_yaml:
            import yaml
            cfdct = yaml.safe_load(f)
        else:
            cfdct = json.load(f)
    cfdct['explicit_keys'] = sorted(cfdct)  # keys written in the file, before CLI defaults
    cfdct['config_path'] = os.path.abspath(args.cfp)

    # CLI flags that mirror config keys. For legacy JSON configs these overrides are
    # applied UNCONDITIONALLY (unchanged historical behavior). For YAML configs the
    # file is authoritative: a mirror override is applied only when the CLI flag was
    # explicitly provided (its value differs from the argparse default) or the key is
    # absent from the config -- so e.g. generated_samples_per_class in the YAML is not
    # clobbered by the argparse default.
    _cli_mirror_keys = ['wandb', 'offlog', 'log', 'debug', 'seval', 'teval',
                        'pca_eval', 'generated_samples_per_class', 'gen_type',
                        'run_name']
    if _is_yaml:
        # Limitation: a CLI value equal to its argparse default is indistinguishable
        # from omission (and type=bool cannot reliably express false). Set those
        # explicit values in YAML instead.
        _defaults = parser.parse_args([])
        if args.note is not None:
            cfdct['note'] = args.note
        if args.nt is not None:
            cfdct['num_tasks'] = args.nt
        cfdct.setdefault('nt', args.nt)
        for _k in _cli_mirror_keys:
            if getattr(args, _k) != getattr(_defaults, _k) or _k not in cfdct:
                cfdct[_k] = getattr(args, _k)
    else:
        if args.note is not None:
            cfdct['note'] = args.note
        if args.nt is not None:
            cfdct['num_tasks'] = args.nt


        cfdct['nt'] = args.nt
        cfdct['wandb'] = args.wandb
        cfdct['offlog'] = args.offlog
        cfdct['log'] = args.log
        cfdct['debug'] = args.debug
        cfdct['seval'] = args.seval
        cfdct['teval'] = args.teval
        cfdct['pca_eval'] = args.pca_eval
        cfdct['generated_samples_per_class'] = args.generated_samples_per_class
        cfdct['gen_type'] = args.gen_type
        # cfdct['num_clients'] = args.num_clients
        cfdct['run_name'] = args.run_name
    print(args.seval)
    print(args.teval)
    print(args.pca_eval)

    if "tgm" not in cfdct:
        cfdct['tgm'] = True

    if "coreset" not in cfdct:
        cfdct['coreset'] = False

    # Top-level reproducibility contract for legacy JSON configurations.
    cfdct.setdefault('seed', 0)

    args = Namespace(**cfdct)

    # An explicit CUDA_VISIBLE_DEVICES from the launcher wins over the YAML device_id.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.device_id))

    if args.device == "cuda" and not torch.cuda.is_available():
        print("\ncuda is not avaiable.\n")
        args.device = "cpu"
    print(args)
    run(args)
