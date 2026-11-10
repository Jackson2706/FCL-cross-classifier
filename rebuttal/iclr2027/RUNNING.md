# RUNNING — tested commands (host: Vast.ai container, 1x RTX 2080 Ti 22 GB, 80 CPU, 188 GB RAM)

Paths
- Project root: `/workspace/FCL-cross-classifier` (`FEDRUA_PROJECT_ROOT`); Git root is the project root (Source/ and Submissions/ tracked together).
- Shared root (`REBUTTAL_SHARED_ROOT`): `/workspace/FCL-cross-classifier/rebuttal/iclr2027`.
- Storage: the container overlay (32 GB quota) lives on the host's Samsung 980 PRO NVMe; the raw device is not
  mountable from this unprivileged container. `/workspace` is NOT a persistent volume (`workspace_is_volume=false`):
  copy `Source/outputs/iclr2027*`, `rebuttal/iclr2027/` and `/workspace/fedrua_data/protocols/` off-box before the lease ends.
- Data: `/workspace/fedrua_data` (symlinked as `/media/jackson/Data/FedGCC/dataset`, the path hard-coded in `system/utils/data_utils.py`).

## Environment setup (done 2026-11-07)
```bash
source /venv/main/bin/activate                     # Python 3.12.15
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # torch 2.14.1+cu126 (sm_75 kernels present)
uv pip install pytest wilds wandb scipy scikit-learn matplotlib pandas kornia timm glog psutil tqdm UMNN gdown
pip freeze > rebuttal/iclr2027/evidence/pip_freeze.txt   # also saved per run as environment.txt
```

## Dataset and protocols
```bash
mkdir -p /workspace/fedrua_data/raw && cd /workspace/fedrua_data/raw
curl -sL -o cifar-100-python.tar.gz https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz   # md5 eb9058c3a382ffc7106e4002c42a8d85
mkdir -p /media/jackson/Data/FedGCC && ln -sfn /workspace/fedrua_data /media/jackson/Data/FedGCC/dataset
cd /workspace/FCL-cross-classifier/Source
python -B scripts/prepare_cifar100_classes.py --tar /workspace/fedrua_data/raw/cifar-100-python.tar.gz --out /workspace/fedrua_data/cifar100-classes
for s in 0 1 2 3 4; do
  python -B scripts/make_fcl_protocol.py --out-dir /workspace/fedrua_data/protocols/cifar100_T5_K20_iid_seed$s --allocation iid --seed $s
  python -B scripts/make_fcl_protocol.py --out-dir /workspace/fedrua_data/protocols/cifar100_T5_K20_dir0.1_seed$s --allocation dirichlet --alpha 0.1 --seed $s
done
```

## Tests
```bash
cd /workspace/FCL-cross-classifier/Source && python -m pytest -q -p no:cacheprovider tests    # 165 passed at last run
```

## Launch (immutable code snapshot + resumable runner)
```bash
cd /workspace/FCL-cross-classifier/Source
SNAP=/workspace/snapshots/$(date -u +%Y%m%dT%H%M%S); mkdir -p $SNAP
rsync -a --exclude outputs --exclude __pycache__ --exclude .DS_Store ./ $SNAP/Source/ && chmod -R a-w $SNAP
python -B scripts/run_rebuttal_experiments.py --matrix configs/<matrix>.yaml --output-root outputs/<runs_root> \
    --code-root $SNAP/Source --dry-run                         # inspect plan
nohup python -B scripts/run_rebuttal_experiments.py --matrix configs/<matrix>.yaml --output-root outputs/<runs_root> \
    --code-root $SNAP/Source --keep-going --resume > outputs/<runs_root>/driver.log 2>&1 &
```
Resume = the same command with `--resume` (completed runs are skipped; runs restart from round 0 — see HANDOFF limits).
Per run: `outputs/<runs_root>/<family>/<variant>/seed_<s>/` holds manifest.json (effective config, code snapshot path and
sha256, protocol file hashes, unconsumed keys), config_resolved.yaml, dirty.patch, git_status.txt, environment.txt,
status.json, attempts/*/stdout.log|stderr.log, metrics.json, accuracy_matrix.csv, and `server_output` (symlink to the
server folder with paper_v1_log.json and checkpoints/final_model.pt).

## Peer (Codex) invocation
Headless recipe tested from `codex exec --help` (codex-cli 0.167.0, logged in via ChatGPT):
```bash
codex exec -s read-only --skip-git-repo-check -C <snapshot> -o <task>/result.md "$(cat <task>/prompt.md)"
```
Result on this host: the agent starts, but every shell call fails with
`bwrap: No permissions to create a new namespace` (unprivileged container); `--enable use_legacy_landlock` panics
("filesystem-restricted execution requires bubblewrap"). Running with `--dangerously-bypass-approvals-and-sandbox`
was refused by this session's permission policy. **Headless peer review is therefore blocked here.**

### Two-terminal Codex fallback (user action)
In a second terminal on this host (the user decides the Codex sandbox flags):
```bash
cd /workspace/FCL-cross-classifier && codex
```
and paste the worker prompt from `CAMPAIGN.md` Appendix A, then: "Claim task packets under
rebuttal/iclr2027/collab/tasks/*/packet.json whose assignee is codex and STATUS is blocked; write each result to the
packet's return_path." The base snapshot for P0-audit-001 is `/workspace/wt/base-b9f92e8`.
