"""No tracked file may contain something shaped like a W&B API key."""

import re
import subprocess

from feddms_fixtures import REPO

# a key-shaped value, not the bare pattern quoted in the preserved prompt
KEY = re.compile(r"""(wandb_v1_[A-Za-z0-9_]{10,}|WANDB_API_KEY=["']?[A-Za-z0-9_]{20,}|\b[0-9a-f]{40}\b(?=.*wandb))""")


def test_no_wandb_keys_in_tracked_files():
    files = subprocess.run(["git", "-C", REPO, "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    hits = []
    for name in files:
        if name.endswith((".npy", ".pt", ".png", ".pdf")) or name in ("tests/test_no_secrets.py", "scripts/check_no_secrets.sh"):  # the scanners hold the patterns
            continue
        try:
            text = open(f"{REPO}/{name}", encoding="utf-8").read()
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue
        hits += [f"{name}: {m.group(0)[:12]}..." for m in KEY.finditer(text)]
    assert not hits, hits
