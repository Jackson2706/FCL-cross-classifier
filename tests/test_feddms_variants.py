"""FedDMS variants A02-A08 and Ours end to end on the tiny synthetic world (CPU)."""

import numpy as np
import pytest
import torch
from feddms_fixtures import CPT, K, NUM_CLASSES, T, build_server, genreplay_args, make_world
from flcore.servers.server_feddms import FedDMSServer, check_switches

OFFS = dict(feddms_assignment="none", feddms_projection="none", feddms_projection_scope="personalized",
            feddms_replay="uniform", feddms_transfer="uploads")
VARIANTS = {
    "A02": dict(feddms_transfer="probe"),
    "A03": dict(feddms_projection="margin", feddms_projection_scope="global", feddms_transfer="projected_global"),
    "A04": dict(feddms_projection="kl", feddms_projection_scope="global", feddms_transfer="projected_global"),
    "A05": dict(feddms_assignment="uniform", feddms_projection="margin", feddms_transfer="steward"),
    "A06": dict(feddms_assignment="conflict", feddms_replay="partitioned"),
    "A07": dict(feddms_assignment="random", feddms_projection="margin", feddms_replay="partitioned",
                feddms_transfer="steward"),
    "A08": dict(feddms_assignment="conflict", feddms_projection="margin", feddms_transfer="steward"),
    "Ours": dict(feddms_assignment="conflict", feddms_projection="margin", feddms_replay="partitioned",
                 feddms_transfer="steward"),
}
PER_CLASS = 3


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(str(tmp_path_factory.mktemp("world")))


def variant_args(world, tmp_path, vid, **extra):
    data_dir, proto_dir, _ = world
    kw = dict(**extra,algorithm="FedDMS", method_id=vid, replay_mode="matched", compat_visualization_draw=False,
              offlog=True, consolidation_kd_weight=1.0, feddms_probes_per_class=PER_CLASS, global_rounds=2,
              **{**OFFS, **VARIANTS[vid]})
    return genreplay_args(data_dir, proto_dir, str(tmp_path / "out"), **kw)


def test_switch_rules():
    with pytest.raises(ValueError):
        check_switches({**OFFS, "feddms_projection": "margin"})  # personalized without assignment
    with pytest.raises(ValueError):
        check_switches({**OFFS, "feddms_replay": "partitioned"})
    with pytest.raises(ValueError):
        check_switches({**OFFS, "feddms_transfer": "steward"})
    with pytest.raises(ValueError):
        check_switches({**OFFS, "feddms_assignment": "uniform", "feddms_projection": "kl"})
    for v in VARIANTS.values():
        check_switches({**OFFS, **v})


@pytest.mark.parametrize("vid", list(VARIANTS))
def test_variant_end_to_end(world, tmp_path, monkeypatch, vid):
    monkeypatch.chdir(tmp_path)
    server = build_server(FedDMSServer, variant_args(world, tmp_path, vid))
    server.train()
    f = server.feddms
    assert len(server.bank) == NUM_CLASSES * PER_CLASS  # every task's classes frozen
    assert server.bank.task.tolist() == sorted(server.bank.task.tolist())
    log = server.feddms_log
    kinds = {(e["kind"], e.get("scope")) for e in log}
    ev = server.global_eval.records
    assert [r["task"] for r in ev if r["phase"] == "post"] == list(range(T))
    rec = server.boundary_log
    assert all(r["classifier"]["probe_rows"] > 0 for r in rec)  # X = P u S' at every boundary
    assert all(r["transfer"]["source"] == f["feddms_transfer"] for r in rec)
    if f["feddms_assignment"] != "none":
        assign = [e for e in log if e["kind"] == "assignment"]
        assert [e["task"] for e in assign] == list(range(T - 1))  # none after the last task
        assert server.obligations.shape == (K, NUM_CLASSES * PER_CLASS)
        if f["feddms_assignment"] in ("random", "conflict"):
            assert (server.obligations.sum(0) <= 1).all()  # each probe has at most one steward
        if f["feddms_assignment"] == "conflict":
            assert all("conflict" in e for e in assign)
    if server.personal:
        assert ("ordinary", "personalized") in kinds and ("boundary", "personalized") in kinds
        pers = [e for e in log if e.get("scope") == "personalized" and e["kind"] != "teacher"]
        assert all(e["round"] < server.global_rounds - 1 for e in pers if e["kind"] == "ordinary")
        assert not any(e["kind"] == "boundary" and e["task"] == T - 1 for e in pers)  # skipped at the final boundary
    if server.central:
        assert ("ordinary", "global") in kinds and ("boundary", "global") in kinds
    if not (server.personal or server.central):
        assert not any(e["kind"] in ("ordinary", "boundary") for e in log)
    summary = server._summary_extra()
    assert summary["feddms_probes"] == NUM_CLASSES * PER_CLASS and summary["feddms_probe_memory_bytes"] > 0


def test_personalized_correction_changes_client_heads_not_the_global(world, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # demanding margins (gamma floor 3) so the tiny world's probes need a real correction
    server = build_server(FedDMSServer, variant_args(world, tmp_path, "A05", feddms_gamma_min=3.0))
    applied = []
    orig = FedDMSServer.send_models

    def spy(self):
        pending = self._personal_pending
        orig(self)
        if pending:
            g = self.global_model.head.weight.detach()
            for c in self.clients:
                if int(c.id) in pending:
                    applied.append(float((c.model.head.weight.detach() - g).abs().max()))

    monkeypatch.setattr(FedDMSServer, "send_models", spy)
    server.train()
    assert applied and max(applied) > 0  # some client head differs from the global head after a sync


def test_partitioned_replay_follows_assignment(world, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server = build_server(FedDMSServer, variant_args(world, tmp_path, "A06"))
    plans = []
    orig = server.clients[0].__class__.build_local_loader

    def spy(self, train_data):
        out = orig(self, train_data)
        if self.replay_weights is not None and self.last_replay_plan:
            plans.append((dict(self.replay_weights), [c for c, _ in self.last_replay_plan]))
        return out

    monkeypatch.setattr(server.clients[0].__class__, "build_local_loader", spy)
    server.train()
    assert plans and all(set(cls) <= set(w) for w, cls in plans)
