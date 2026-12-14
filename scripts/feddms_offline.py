"""Stage 3 offline T-A experiment on recorded boundary snapshots (Round 3 Sec. 3).

    python -B scripts/feddms_offline.py --snapshots <dir> --protocol-dir <dir> --data-dir ~/data/cifar100-classes \
        --boundaries 1 3 --out ta.json

Refuses to run unless a binding ``FEDDMS_STAGE3_PREREG.md`` is committed at the repo root
(the pre-registration must exist before any snapshot is opened). Uses, for boundary b:
G = b{b}_pre global model; T0 teachers = b{b}_pre uploads; for every earlier task t < b the probes
are frozen from the b{t}_post generator and scored by the b{t}_pre uploads (completion time), which
are also the T-reference models; S' comes from the b{b}_post generator (the version the
consolidation at b uses). Snapshots are read only.
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import torch

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(REPO, "system"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feddms_diagnose import load_model  # noqa: E402
from flcore.common import diagnostics as D  # noqa: E402
from flcore.common.generators import build_generator  # noqa: E402
from flcore.common.snapshots import load_snapshot  # noqa: E402
from flcore.feddms import offline as O  # noqa: E402
from flcore.feddms import probes as fp  # noqa: E402

PREREG = "FEDDMS_STAGE3_PREREG.md"


def prereg_committed():
    path = os.path.join(REPO, PREREG)
    if not os.path.exists(path):
        return False
    out = subprocess.run(["git", "ls-files", "--error-unmatch", PREREG], cwd=REPO, capture_output=True)
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", PREREG], cwd=REPO).returncode
    return out.returncode == 0 and dirty == 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--snapshots", required=True)
    p.add_argument("--protocol-dir", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--boundaries", type=int, nargs="+", default=[1, 3])
    p.add_argument("--cpt", type=int, default=20)
    p.add_argument("--num-classes", type=int, default=100)
    p.add_argument("--nz", type=int, default=256)
    p.add_argument("--gen-type", default="advanced")
    p.add_argument("--samples-per-class", type=int, required=True, help="S per label (the run's consolidation pool)")
    p.add_argument("--probes-per-class", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if not prereg_committed():
        raise SystemExit(f"{PREREG} must be committed (clean) before any snapshot is opened")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    order = np.load(os.path.join(args.protocol_dir, "class_order.npy"), allow_pickle=False)
    order = order[0] if order.ndim == 2 else order
    nc, cpt = args.num_classes, args.cpt
    results = []
    for b in args.boundaries:
        _, pre = load_snapshot(os.path.join(args.snapshots, f"b{b}_pre"))
        _, post = load_snapshot(os.path.join(args.snapshots, f"b{b}_post"))
        K = len(pre["clients"])
        bank, reference = fp.ProbeBank(K, nc), {}
        for t in range(b):
            _, pre_t = load_snapshot(os.path.join(args.snapshots, f"b{t}_pre"))
            _, post_t = load_snapshot(os.path.join(args.snapshots, f"b{t}_post"))
            gen_t = build_generator(args.gen_type, args.nz, 32, nc, device)
            gen_t.load_state_dict(post_t["generator"])
            classes = [int(c) for c in order[t * cpt:(t + 1) * cpt]]
            ups = {int(k): load_model(s, nc, device) for k, s in pre_t["uploads"].items()}
            elig = {c: {int(k) for k, info in pre_t["clients"].items() if c in set(info["classes_so_far"])}
                    for c in classes}
            x, y = fp.freeze_probes(gen_t, classes, t, args.seed, args.nz, device, args.probes_per_class)
            bank.add(x, y, t, ups, elig, device)
            for c in classes:
                reference[c] = [ups[k] for k in sorted(elig[c])]
        teachers = {int(k): (load_model(s, nc, device), pre["clients"][int(k)]["classes_so_far"])
                    for k, s in pre["uploads"].items()}
        gen_b = build_generator(args.gen_type, args.nz, 32, nc, device)
        gen_b.load_state_dict(post["generator"])
        seen = [int(c) for c in order[:(b + 1) * cpt]]
        task_of = {c: i // cpt for i, c in enumerate(seen)}
        xt, yt = D.load_rows(args.data_dir, seen, D.TEST_ROWS)
        res = O.run_ta(load_model(pre["global_model"], nc, device), bank, teachers, reference, gen_b, seen,
                       args.samples_per_class, args.nz, device, args.seed, (xt, yt), task_of, b + 1, b)
        G = load_model(pre["global_model"], nc, device)
        old = [int(c) for c in order[:b * cpt]]
        cur = [int(c) for c in order[b * cpt:(b + 1) * cpt]]
        xc, yc = D.load_rows(args.data_dir, cur, D.CALIB_ROWS)  # evaluation only
        xo, yo = D.load_rows(args.data_dir, old, D.TEST_ROWS)
        diag = {"gradient_cosine": O.gradient_cosine(G, bank.x, bank.y, xc, yc, device),
                "probe_real_correlation": O.probe_real_correlation(G, bank.x, bank.y, xo, yo, old, device),
                "probe_log": bank.log}
        for r in res:
            r["diagnostics"] = diag
        results += res
        print(json.dumps([{k: r[k] for k in ("variant", "arm", "old", "new", "avg")} for r in res]), flush=True)
    with open(args.out, "w") as handle:
        json.dump(results, handle, indent=1, default=float)


if __name__ == "__main__":
    main()
