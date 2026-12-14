#!/usr/bin/env python3
"""LANDER label-text embeddings (B07): CLIP ViT-B/32 text tower, prompt 'A photo of a {name}.'

    python scripts/make_lander_clip_features.py --dataset cifar10 --out assets/lander
    python scripts/make_lander_clip_features.py --dataset imagenet100 \
        --manifest ~/data/imagenet100_64-classes/MANIFEST.json --out assets/lander

Same recipe and model commit as assets/lander/cifar100_clip_vitb32.* (CLIPModel.get_text_features,
projected, not normalised; float32 [C, 512]). Row c is class c of the dataset's per-class files.
ImageNet-100 names are the first WordNet synonym of each selected ILSVRC class. Needs
transformers + torch (not part of the feddms env).
"""

import argparse
import hashlib
import json
import os

import numpy as np
import torch
from transformers import CLIPModel, CLIPTokenizer

MODEL, REV = "openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
CIFAR10 = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["cifar10", "imagenet100"], required=True)
    p.add_argument("--manifest", help="ImageNet-100 MANIFEST.json (class selection)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.dataset == "cifar10":
        names = CIFAR10
    else:
        with open(a.manifest) as handle:
            names = [c["name"].split(",")[0].strip() for c in json.load(handle)["classes"]]
    from huggingface_hub import HfApi
    # weights only from safetensors (no pickle): transformers resolves them for revision "main";
    # refuse if "main" no longer points at the commit the CIFAR-100 file was made from
    head = HfApi().model_info(MODEL, revision="main").sha
    if head != REV:
        raise SystemExit(f"{MODEL} main is {head}, expected {REV}")
    tok = CLIPTokenizer.from_pretrained(MODEL, revision="main")
    model = CLIPModel.from_pretrained(MODEL, revision="main", use_safetensors=True).eval()
    prompts = [f"A photo of a {n.replace('_', ' ')}." for n in names]
    with torch.no_grad():
        arr = model.get_text_features(**tok(prompts, padding=True, return_tensors="pt")).float().numpy()
    stem = os.path.join(a.out, f"{a.dataset}_clip_vitb32")
    np.save(stem + ".npy", arr)
    with open(stem + ".npy", "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    meta = {"model": MODEL, "model_commit": REV, "prompt": "A photo of a {name}.", "names": names,
            "shape": list(arr.shape), "dtype": "float32",
            "output": "CLIPModel.get_text_features (projected, not normalised)", "sha256_npy": digest}
    with open(stem + ".json", "w") as handle:
        json.dump(meta, handle, indent=1)
    print(stem, arr.shape, digest)


if __name__ == "__main__":
    main()
