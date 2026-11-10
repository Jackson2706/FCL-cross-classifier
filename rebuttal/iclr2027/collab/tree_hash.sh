#!/bin/bash
# Integrity fingerprint of the coordinator checkout: tracked diff + untracked file contents (excluding run outputs and collab records).
cd /workspace/FCL-cross-classifier
{ git rev-parse HEAD; git diff HEAD; git ls-files --others --exclude-standard -- Source tools | grep -v '^Source/outputs/' | sort | xargs -r sha256sum; } | sha256sum | cut -c1-16
