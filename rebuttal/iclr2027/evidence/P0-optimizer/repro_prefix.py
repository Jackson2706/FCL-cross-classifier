# Pre-fix reproduction at commit b9f92e8: real Server.aggregate_parameters + real OursV2.train_global_classifier.
import copy, sys, torch
sys.path.insert(0, "tests"); sys.path.insert(0, "system")
from torch import optim
from types import SimpleNamespace
from test_classifier_optimizer_binding import TinyNet, TinyGenerator, NZ
from flcore.servers.serverbase import Server
from flcore.servers.server_ourv2 import OursV2
def build(rebind):
    torch.manual_seed(0)
    s = OursV2.__new__(OursV2); s.device = torch.device("cpu"); s.args = SimpleNamespace(batch_size=8)
    s.global_model = TinyNet(); s.global_generator = TinyGenerator(); s.nz = NZ
    s.generated_samples_per_class = 8; s._current_boundary_prototypes = {}; s.client_info_dict = {}
    s.boundary_mode = "none"; s.reliability_scorer = SimpleNamespace(mode="none")
    s.singleton_reliability_mode = "disabled"; s.classifier_distillation = False; s.reliability_logger = None
    s.optimizer_c = optim.Adam(s.global_model.parameters(), lr=0.05)   # server_ourv2.py:450 verbatim
    cm = copy.deepcopy(s.global_model)
    with torch.no_grad():
        for p in cm.parameters(): p.add_(0.1)
    s.uploaded_models = [cm]; s.uploaded_weights = [1.0]
    Server.aggregate_parameters(s)
    if rebind:  # positive control
        s.optimizer_c = optim.Adam(s.global_model.parameters(), lr=0.05)
    return s
for rebind in (False, True):
    s = build(rebind)
    cur = {id(p) for p in s.global_model.parameters()}
    bound = {id(p) for g in s.optimizer_c.param_groups for p in g["params"]}
    before = [p.detach().clone() for p in s.global_model.parameters()]
    bn_before = s.global_model.bn.running_mean.clone()
    s.train_global_classifier(seen_classes=[0, 1, 2])
    d = sum(float((a - p).abs().sum()) for a, p in zip(before, s.global_model.parameters()))
    g = sum(float(p.grad.abs().sum()) for p in s.global_model.parameters() if p.grad is not None)
    print(f"rebind={rebind} identity_overlap={len(cur & bound)}/{len(cur)} grad_abs_sum_current={g:.4f} "
          f"param_delta_current={d:.6f} bn_running_mean_delta={float((s.global_model.bn.running_mean-bn_before).abs().sum()):.6f}")
