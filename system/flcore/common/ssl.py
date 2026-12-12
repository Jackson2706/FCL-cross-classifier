"""Self-supervised pieces shared by PRO's in-stream regulariser and the optional
federated SSL warm-up (PRO App. C.1/C.3/D.4). The warm-up is a protocol switch on the
clean framework (``ssl_warmup_rounds``, 0 = off = main table)."""

import copy

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def mlp(d_in, widths):
    """Linear-ReLU stack ending in a linear layer of width widths[-1]."""
    layers = []
    for d in widths[:-1]:
        layers += [torch.nn.Linear(d_in, int(d)), torch.nn.ReLU()]
        d_in = int(d)
    return torch.nn.Sequential(*layers, torch.nn.Linear(d_in, int(widths[-1])))


def nt_xent(v1, v2, tau):
    """Symmetric contrastive consistency loss of App. C.3 (sim = dot product of l2-normalised vectors)."""
    v1, v2 = F.normalize(v1, dim=1), F.normalize(v2, dim=1)
    logits = v1 @ v2.T / tau
    target = torch.arange(len(v1), device=v1.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))


def tensor_view(x, generator):
    """Stochastic view: random crop (reflect pad 4) + horizontal flip on a normalised batch."""
    n = x.size(0)
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i = torch.randint(0, 9, (n,), generator=generator)
    j = torch.randint(0, 9, (n,), generator=generator)
    flip = torch.rand(n, generator=generator) < 0.5
    h, w = x.shape[-2:]
    out = torch.stack([padded[k, :, i[k]:i[k] + h, j[k]:j[k] + w] for k in range(n)])
    out[flip] = out[flip].flip(-1)
    return out


def average_states(states, weights):
    """Sample-count weighted FedAvg of state dicts; integer buffers are taken from the first."""
    total = float(sum(weights))
    out = {}
    for key, ref in states[0].items():
        if ref.is_floating_point():
            out[key] = sum(s[key].double() * (w / total) for s, w in zip(states, weights)).to(ref.dtype)
        else:
            out[key] = ref.clone()
    return out


def ssl_warmup(server, rounds, epochs, tau, head_widths, seed):
    """Federated SimCLR warm-up of the global base encoder on each client's task-0 data,
    labels unused. Local auxiliary heads persist per client and are discarded afterwards."""
    base = server.global_model.base
    heads = {}
    device = server.device
    for r in range(rounds):
        states, counts = [], []
        for client in server.select_clients():
            gen = torch.Generator().manual_seed(int(seed) * 1_000_003 + r * 1009 + client.id)
            data = client.load_train_data(task=0).dataset
            local = copy.deepcopy(base).to(device).train()
            if client.id not in heads:
                heads[client.id] = mlp(_feature_dim(server), head_widths).to(device)
            head = heads[client.id]
            params = list(local.parameters()) + list(head.parameters())
            if str(server.args.optimizer).lower() == "sgd":
                opt = torch.optim.SGD(params, lr=client.learning_rate)
            else:
                opt = torch.optim.Adam(params, lr=client.learning_rate)
            loader = DataLoader(data, batch_size=client.batch_size, shuffle=True, generator=gen)
            for _ in range(int(epochs)):
                for x, _y in loader:
                    if x.size(0) < 2:
                        continue
                    v1, v2 = tensor_view(x, gen).to(device), tensor_view(x, gen).to(device)
                    opt.zero_grad()
                    nt_xent(head(local(v1)), head(local(v2)), tau).backward()
                    opt.step()
            states.append({k: v.detach().cpu() for k, v in local.state_dict().items()})
            counts.append(len(data))
        base.load_state_dict(average_states(states, counts))
    server.send_models()


def _feature_dim(server):
    head = server.global_model.head
    return next(m for m in head.modules() if isinstance(m, torch.nn.Linear)).in_features
