"""LANDER (B07): losses with known answers, the stored label-text embeddings, the generator,
and an end-to-end CPU smoke on the synthetic world."""

import hashlib
import json
import math
import os

import numpy as np
import pytest
import torch
from feddms_fixtures import NUM_CLASSES, REPO, build_server, genreplay_args, make_world
from flcore.clients.client_lander import bounding, kd_ce, scale_factors
from flcore.servers.server_lander import LANDERServer, NLGenerator, SeenHead, load_lte

LTE_ASSET = os.path.join(REPO, "assets", "lander", "cifar100_clip_vitb32.npy")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(str(tmp_path_factory.mktemp("world")))


def write_lte(path, arr):
    np.save(path, arr.astype(np.float32))
    with open(path, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    with open(path[:-4] + ".json", "w") as handle:
        json.dump({"sha256_npy": digest}, handle)


def test_stored_lte_matches_provenance():
    lte = load_lte(LTE_ASSET)
    assert lte.shape == (100, 512) and torch.isfinite(lte).all()
    meta = json.load(open(LTE_ASSET[:-4] + ".json"))
    assert meta["model"] == "openai/clip-vit-base-patch32" and meta["prompt"] == "A photo of a {name}."
    assert meta["names"][0] == "apple" and meta["names"][99] == "worm"  # CIFAR-100 fine-label order


def test_load_lte_rejects_tampered_file(tmp_path):
    path = str(tmp_path / "lte.npy")
    write_lte(path, np.ones((3, 4)))
    np.save(path, np.zeros((3, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="sha256"):
        load_lte(path)


def test_bounding_and_kd_known_answers():
    att, anchor = torch.zeros(2, 4), torch.ones(2, 4)  # MSE = 1
    assert float(bounding(att, anchor, 0.25)) == pytest.approx(0.75)
    assert float(bounding(att, anchor, 5.0)) == 0.0  # inside the radius: no penalty
    s, t = torch.tensor([[0.0, 0.0]]), torch.tensor([[0.0, 0.0]])
    assert float(kd_ce(s, t, 2.0)) == pytest.approx(math.log(2))  # soft CE of two uniforms


def test_scale_factors_release():
    cur, pre = scale_factors(n_old=20, n_current=10, base_cur=0.2, base_pre=0.4)
    alpha, beta = math.log2(16), math.sqrt(20 / 30)
    assert cur == pytest.approx(0.2 * (1 + 1 / alpha) / beta)
    assert pre == pytest.approx(0.4 * alpha * beta)


def test_generator_shape_and_noisy_layer_reinit():
    G = NLGenerator(torch.randn(10, 16), img_size=32, nl=4, le_emb_size=8, sbz=10)
    x = G(torch.arange(10))
    assert x.shape == (10, 3, 32, 32) and float(x.min()) >= 0 and float(x.max()) <= 1
    w0 = G.le1[0].weight.clone()
    G.re_init_le(torch.Generator().manual_seed(1))
    assert not torch.equal(w0, G.le1[0].weight)


def test_seen_head_masks_unseen_classes():
    head = SeenHead(torch.nn.Linear(4, 5))
    head.set_seen([0, 3])
    f = torch.randn(6, 4)
    out = head(f)
    assert set(out.argmax(1).tolist()) <= {0, 3}
    torch.nn.functional.cross_entropy(out, torch.tensor([0, 3, 0, 3, 0, 3])).backward()
    g = head.linear.weight.grad
    assert g[[1, 2, 4]].abs().sum() == 0 and g[[0, 3]].abs().sum() > 0  # unseen units stay untouched


def test_lander_end_to_end(world, tmp_path, monkeypatch):
    data_dir, proto_dir, _ = world
    monkeypatch.chdir(tmp_path)
    lte_path = str(tmp_path / "lte.npy")
    write_lte(lte_path, np.random.default_rng(0).normal(size=(NUM_CLASSES, 6)))
    keys = dict(algorithm="LANDER", optimizer="sgd", local_learning_rate=0.04, method_id="B07", generator_replay=False, consolidation_kd_weight=0.0,
                compat_visualization_draw=False, replay_mode="matched", global_rounds=2,
                lander_lte_path=lte_path, lander_r=0.015, lander_ltc=5.0, lander_alpha_cur=0.2,
                lander_alpha_pre=0.4, lander_kd_tau=2.0, lander_syn_batch=8, lander_lr_g=2e-3, lander_g_steps=2,
                lander_syn_rounds=3, lander_warmup=1, lander_bn=1.0, lander_oh=0.5, lander_adv=1.0, lander_nz=8,
                lander_nl=4, lander_bn_mmt=0.9, lander_student_lr=0.1, lander_student_T=20.0,
                lander_student_steps=2, lander_pool_max=20)
    server = build_server(LANDERServer, genreplay_args(data_dir, proto_dir, str(tmp_path / "o"), batch_size=64, **keys))
    assert server.global_model.mapping.out_features == 6  # W is part of the averaged model
    server.train()
    assert all(c.optimizer.state for c in server.clients)  # sub-batch shards trained
    assert server.clients[0].optimizer.param_groups[0]["lr"] == pytest.approx(0.0205)
    assert server.pool is not None and len(server.pool) == 20  # 4 kept batches of 8, capped at 20
    assert float(server.pool.min()) >= 0 and float(server.pool.max()) <= 1
    c = server.clients[0]
    assert len(c.old_classes) == 3 * len(c.task_classes)  # last task: three old tasks
    assert int(server.global_model.head.seen.sum()) == NUM_CLASSES  # all classes seen after the last task
    assert server.global_eval.summary()["final_average_accuracy"] >= 0


def test_release_losses_and_schedule():
    from flcore.clients.client_lander import round_lr
    from flcore.servers.server_lander import adversarial_loss, student_loss
    x = torch.tensor([[0.], [2.]])
    assert bounding(x, torch.zeros_like(x), 1.).item() == pytest.approx(1.)
    s = torch.tensor([[2., 0.], [0., 2.]], requires_grad=True)
    t = torch.tensor([[1., 0.], [1., 0.]])
    loss = adversarial_loss(s, t)
    assert loss.item() < 0
    loss.backward()
    assert s.grad[0].norm() > 0 and s.grad[1].norm() == 0
    assert student_loss(t.double(), t.double(), x, torch.zeros_like(x), 20., 5.).item() == pytest.approx(10.)
    assert round_lr(.04, 0, 20, "CIFAR100") == pytest.approx(.04)
    assert round_lr(.04, 19, 20, "IMAGENET100") == pytest.approx(.04)


def test_lander_campaign_solver():
    import sys
    from pathlib import Path
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import feddms_paper as paper
    runs = paper.expand([0], ["main"], ["LANDER"])
    assert len(runs) == 9
    for run in runs:
        cfg = run["cfg"]
        assert cfg["baseline_revision"] == 3
        assert cfg["optimizer"] == "sgd" and cfg["local_learning_rate"] == 0.04
