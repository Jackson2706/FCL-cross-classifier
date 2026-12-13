#!/usr/bin/env bash
# Read-only environment and data check (no training, no installs).
#   bash scripts/check_environment.sh          # env, GPU, disk, W&B login, data manifests, protocols, assets
#   bash scripts/check_environment.sh --full   # also sha256 of every class file against its MANIFEST (minutes)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
FULL=0; [ "${1:-}" = "--full" ] && FULL=1
if [ "${CONDA_DEFAULT_ENV:-}" != "feddms" ] && [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "$HOME/miniconda3/etc/profile.d/conda.sh" && conda activate feddms
fi
fail=0
ok()  { printf '  ok    %s\n' "$*"; }
bad() { printf '  FAIL  %s\n' "$*"; fail=1; }
warn(){ printf '  warn  %s\n' "$*"; }

echo "environment"
[ "${CONDA_DEFAULT_ENV:-}" = feddms ] && ok "conda env feddms" || bad "conda env is '${CONDA_DEFAULT_ENV:-none}', expected feddms"
if diff <(pip freeze 2>/dev/null | grep -v '@ file' | sort -f) <(grep -v '^#' requirements.lock | grep -v '@ file' | sort -f) >/dev/null; then
  ok "installed packages match requirements.lock"
else
  bad "installed packages differ from requirements.lock: diff <(pip freeze | sort -f) <(sort -f requirements.lock)"
fi
python -I - <<'PY' || fail=1
import sys, torch
print(f"  ok    python {sys.version.split()[0]}, torch {torch.__version__}, CUDA build {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}")
if not torch.cuda.is_available():
    print("  FAIL  CUDA not available"); sys.exit(1)
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  ok    GPU {i}: {p.name}, {p.total_memory // 2**20} MiB, sm_{p.major}{p.minor}")
PY
nvidia-smi --query-gpu=index,memory.used,memory.total,driver_version --format=csv,noheader | sed 's/^/  info  in use now: /'
free_gib=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
[ "$free_gib" -ge 20 ] && ok "disk free ${free_gib} GiB" || bad "disk free ${free_gib} GiB (< 20)"
if [ -n "${WANDB_API_KEY:-}" ] || { [ -f "$HOME/.netrc" ] && grep -qE "api\.wandb\.ai|coreweave\.com" "$HOME/.netrc"; }; then
  ok "W&B credential present (runs log online to ${WANDB_ENTITY:-jackson2706}/${WANDB_PROJECT:-FedDMS})"
else
  warn "no W&B credential: runs log offline (wandb/); upload later with scripts/sync_wandb.sh after 'wandb login'"
fi
python -I -c "import sys; sys.path.insert(0,'system'); import flcore.feddms.projection, flcore.servers.server_feddms; bad=[m for m in ('cvxpy','clarabel','osqp') if m in sys.modules]; print('  ok    online FedDMS path imports no cvxpy/clarabel/osqp' if not bad else f'  FAIL  online path imported {bad}'); sys.exit(1 if bad else 0)" 2>/dev/null || fail=1

echo "data, protocols, assets"
FULL=$FULL python -I - <<'PY' || fail=1
import glob, hashlib, json, os, sys, yaml
full = os.environ["FULL"] == "1"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
bad = 0
for path in sorted(glob.glob("configs/datasets/*.yaml")):
    rec = yaml.safe_load(open(path))["record"]
    root = os.path.expanduser(rec["root"]); man = os.path.join(root, "MANIFEST.json")
    if not os.path.isfile(man):
        print(f"  FAIL  {rec['dataset']}: {man} missing"); bad = 1; continue
    if sha(man) != rec["manifest_sha256"]:
        print(f"  FAIL  {rec['dataset']}: MANIFEST.json differs from {path}"); bad = 1; continue
    files = json.load(open(man))["files"]
    missing = [f for f in files if not os.path.isfile(os.path.join(root, f))]
    if missing:
        print(f"  FAIL  {rec['dataset']}: {len(missing)} class files missing"); bad = 1; continue
    if full:
        wrong = [f for f, h in files.items() if sha(os.path.join(root, f)) != h]
        print(f"  {'FAIL' if wrong else 'ok  '}  {rec['dataset']}: {len(files) - len(wrong)}/{len(files)} class files match sha256"); bad |= bool(wrong)
    else:
        print(f"  ok    {rec['dataset']}: manifest pinned, {len(files)} class files present ({root})")
m = json.load(open("outputs/feddms_v1_protocols/MANIFEST.json"))["protocols"]
need = [f"{yaml.safe_load(open(d))['protocol_prefix']}_{yaml.safe_load(open(p))['tag']}_n{yaml.safe_load(open(d))['n_train']}_seed{s}"
        for d in glob.glob("configs/datasets/*.yaml") for p in glob.glob("configs/protocols/*.yaml") for s in (0, 1, 2)]
wrong = [n for n in need if n not in m or any(sha(f"outputs/feddms_v1_protocols/{n}/{f}") != h for f, h in m[n]["files"].items())]
print(f"  {'FAIL' if wrong else 'ok  '}  protocols: {len(need) - len(wrong)}/{len(need)} match MANIFEST.json {wrong[:3] if wrong else ''}"); bad |= bool(wrong)
for j in sorted(glob.glob("assets/lander/*.json")):
    meta = json.load(open(j)); npy = j[:-5] + ".npy"
    good = os.path.isfile(npy) and sha(npy) == meta.get("sha256_npy", sha(npy))
    print(f"  {'ok  ' if good else 'FAIL'}  {npy}"); bad |= not good
sys.exit(bad)
PY
[ "$fail" -eq 0 ] && echo "all checks passed" || { echo "some checks FAILED"; exit 1; }
