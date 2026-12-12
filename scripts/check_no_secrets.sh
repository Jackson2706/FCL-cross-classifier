#!/bin/sh
# Fails if a W&B key (or a KEY= assignment) is staged/tracked outside markdown docs.
if git grep -nE "wandb_v1_|WANDB_API_KEY=" -- ':!*.md' ':!scripts/check_no_secrets.sh' ':!tests/test_no_secrets.py'; then
  echo "secret-like string found; refusing to commit" >&2
  exit 1
fi
