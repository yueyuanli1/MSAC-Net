#!/usr/bin/env python3
"""
Download pretrained backbone weights used by MSAC-Net.

The training code expects weights at these paths (relative to repo root):
    pretrained/RadImageNet_pytorch/ResNet50.pt          (RadImageNet)
    pretrained/RadImageNet_pytorch/DenseNet121.pt       (RadImageNet)
    pretrained/RadImageNet_pytorch/InceptionV3.pt       (RadImageNet)
    pretrained/torchvision/VGG16.pth                    (ImageNet, torchvision)
    pretrained/vit_models/imagenet21k/ViT-B_16.npz      (ImageNet-21k, Google ViT)

If a file is missing at train time, the model silently falls back to random
initialization (see src/models/...py :: load_weights). Use this script to fetch
the real weights so results are comparable to the paper.

Official sources (verified 2026-12):
    RadImageNet (Mei et al., Radiology: AI 2022):
        https://github.com/BMEII-AI/RadImageNet
        PyTorch weights, official Google Drive:
        https://drive.google.com/file/d/1RHt2GnuOYlc_gcoTETtBDSW73mFyRAtR/view
        The Drive download is a ZIP containing ResNet50.pt / DenseNet121.pt /
        InceptionV3.pt (plus InceptionResNetV2). This script extracts the three
        needed files into pretrained/RadImageNet_pytorch/.
    VGG16 (torchvision official):
        https://download.pytorch.org/models/vgg16-397923af.pth
    ViT-B/16 ImageNet-21k (Google official, .npz):
        https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz

License: the weights are distributed by their respective owners for research
use; cite RadImageNet (Mei et al. 2022) when using the RadImageNet weights.
This script does NOT relicense the weights; the repository MIT license applies
only to the code.

Usage:
    python scripts/download_pretrained.py --all
    python scripts/download_pretrained.py --backbone ResNet50
    python scripts/download_pretrained.py --all --verify   # verify SHA256 if recorded

Integrity:
    After downloading, the script prints each file's SHA256. On the first run
    record these values in pretrained/sha256.json (template provided). Subsequent
    runs with --verify will check against the recorded values and fail on mismatch.
"""

import argparse
import hashlib
import json
import os
import sys
import urllib.request
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# file_key -> (relative destination, source url, expected filename inside zip or None)
SOURCES = {
    "RadImageNet": {
        "url": "https://drive.google.com/uc?export=download&id=1RHt2GnuOYlc_gcoTETtBDSW73mFyRAtR",
        "dest_dir": "pretrained/RadImageNet_pytorch",
        "zip_members": {
            "ResNet50.pt": "ResNet50.pt",
            "DenseNet121.pt": "DenseNet121.pt",
            "InceptionV3.pt": "InceptionV3.pt",
        },
    },
    "VGG16": {
        "url": "https://download.pytorch.org/models/vgg16-397923af.pth",
        "dest_dir": "pretrained/torchvision",
        "members": {"VGG16.pth": "VGG16.pth"},
    },
    "ViT-B_16": {
        "url": "https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz",
        "dest_dir": "pretrained/vit_models/imagenet21k",
        "members": {"ViT-B_16.npz": "ViT-B_16.npz"},
    },
}

BACKBONE_TO_SOURCE = {
    "ResNet50": "RadImageNet",
    "DenseNet121": "RadImageNet",
    "InceptionV3": "RadImageNet",
    "VGG16": "VGG16",
    "ViT-B_16": "ViT-B_16",
}


def download(url, dest_path, chunk_size=1 << 20):
    """Stream download with Google Drive virus-scan confirmation handling."""
    tmp = dest_path + ".part"
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    print(f"[download] {url}\n       -> {dest_path}")

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        # Google Drive large-file confirmation: parse confirm token from HTML body.
        ctype = resp.headers.get("Content-Type", "")
        data = resp.read()
        if "text/html" in ctype and b"confirm=" in data:
            import re
            m = re.search(rb"confirm=([0-9A-Za-z_\-]+)", data)
            if m:
                token = m.group(1).decode()
                sep = "&" if "?" in url else "?"
                confirm_url = f"{url}{sep}confirm=t&uuid={token}"
                print("[download] Google Drive confirmation token detected; retrying.")
                return download(confirm_url, dest_path, chunk_size)
        with open(tmp, "wb") as f:
            f.write(data)
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
    os.replace(tmp, dest_path)
    print(f"[download] saved ({os.path.getsize(dest_path) / 1e6:.1f} MB)")
    return dest_path


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_recorded():
    p = os.path.join(REPO_ROOT, "pretrained", "sha256.json")
    if os.path.exists(p):
        with open(p, "r") as f:
            return json.load(f), p
    return {}, p


def verify_or_record(dest_path, recorded, record_path, do_verify):
    digest = sha256(dest_path)
    key = os.path.relpath(dest_path, REPO_ROOT)
    print(f"[sha256]  {key}: {digest}")
    if do_verify:
        expected = recorded.get(key)
        if expected and expected.lower() != digest.lower():
            print(f"[ERROR] SHA256 mismatch for {key}:\n  expected={expected}\n  actual  ={digest}")
            sys.exit(2)
        elif not expected:
            print(f"[warn] no recorded SHA256 for {key}; skipping verification.")
    return digest


def fetch_source(src_key, do_verify, recorded, record_path):
    src = SOURCES[src_key]
    dest_dir = os.path.join(REPO_ROOT, src["dest_dir"])
    os.makedirs(dest_dir, exist_ok=True)
    archive = os.path.join(dest_dir, f"_download_{src_key}.bin")

    if "zip_members" in src:
        download(src["url"], archive)
        print(f"[extract] {src_key} zip -> {dest_dir}")
        with zipfile.ZipFile(archive) as zf:
            names = zf.namelist()
            for member, out_name in src["zip_members"].items():
                match = next((n for n in names if os.path.basename(n).lower() == member.lower()), None)
                if match is None:
                    print(f"[warn] member {member} not found in archive. "
                          f"Available: {[os.path.basename(n) for n in names]}")
                    continue
                out_path = os.path.join(dest_dir, out_name)
                with zf.open(match) as fin, open(out_path, "wb") as fout:
                    fout.write(fin.read())
                verify_or_record(out_path, recorded, record_path, do_verify)
        os.remove(archive)
    else:
        for member, out_name in src["members"].items():
            out_path = os.path.join(dest_dir, out_name)
            if os.path.exists(out_path):
                print(f"[skip] exists: {out_path}")
                verify_or_record(out_path, recorded, record_path, do_verify)
                continue
            download(src["url"], out_path)
            verify_or_record(out_path, recorded, record_path, do_verify)


def main():
    ap = argparse.ArgumentParser(description="Download MSAC-Net pretrained backbone weights")
    ap.add_argument("--all", action="store_true", help="Download all backbones")
    ap.add_argument("--backbone", choices=list(BACKBONE_TO_SOURCE.keys()),
                    help="Download weights for a single backbone")
    ap.add_argument("--verify", action="store_true",
                    help="Verify SHA256 against pretrained/sha256.json when a value is recorded")
    args = ap.parse_args()

    if not args.all and not args.backbone:
        ap.error("specify --all or --backbone")

    recorded, record_path = load_recorded()
    if args.all:
        sources = list(SOURCES.keys())
    else:
        sources = [BACKBONE_TO_SOURCE[args.backbone]]

    for src_key in dict.fromkeys(sources):  # de-duplicate, keep order
        print(f"\n===== {src_key} =====")
        fetch_source(src_key, args.verify, recorded, record_path)

    print("\nDone. If this was the first run, copy the printed SHA256 values into "
          f"{record_path} to enable --verify next time.")


if __name__ == "__main__":
    main()
