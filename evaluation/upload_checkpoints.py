#!/usr/bin/env python3
"""Convert the EmoValidBench ER/IP/EX checkpoints to safetensors and push them
to the Hugging Face Hub.

This is the script that produced the public checkpoint repository. It is
included so the release is reproducible, and so the checkpoints can be
re-uploaded or mirrored elsewhere without guesswork. **Readers evaluating a
model do not need this script** — `epitome_empathy.py` downloads what it needs
on its own.

What it does, per checkpoint
----------------------------
1. `torch.load(..., weights_only=True)` the original `model.pt` state dict.
2. Re-save it as `model.safetensors` (fp32, no dtype or shape change).
3. Reload the safetensors file and assert every tensor is **bit-identical** to
   the original. Conversion aborts on any mismatch.
4. Copy the training `log.txt` next to it as `training_log.txt`.

It then writes `checkpoints.json` (a machine-readable manifest with backbone
ids, SHA-256 digests, sizes and parameter counts) and `SHA256SUMS.txt`, and
uploads the staging folder.

Usage
-----
    export HF_TOKEN=hf_...
    python upload_checkpoints.py \
        --checkpoint-dir /path/to/pretrained \
        --repo-id <user>/EmoValidBench-EPITOME \
        --staging-dir /scratch/stage \
        --model-card MODEL_CARD.md

    # Convert and verify without touching the network:
    python upload_checkpoints.py --checkpoint-dir ... --staging-dir ... --convert-only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from epitome_empathy import BACKBONES

SPLIT_ORDER = ("multilingual", "en", "ja")
MECH_ORDER = ("ER", "IP", "EX")
MECH_NAME = {"ER": "Emotional Reaction", "IP": "Interpretation", "EX": "Exploration"}


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def convert_one(src_pt: Path, dst: Path) -> dict:
    """Convert one model.pt to safetensors, verifying bit-exactness."""
    state = torch.load(src_pt, map_location="cpu", weights_only=True)
    if not hasattr(state, "keys"):
        sys.exit(f"[error] {src_pt} is {type(state)}, expected a state dict")

    # safetensors refuses aliased storages; detach + clone makes each independent.
    clean = {k: v.detach().cpu().clone() for k, v in state.items()}
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(clean, str(dst), metadata={"format": "pt"})

    # Verify: every tensor must come back bit-identical.
    back = load_file(str(dst))
    if set(back) != set(clean):
        sys.exit(f"[error] key mismatch after converting {src_pt}")
    for k, original in clean.items():
        got = back[k]
        if got.dtype != original.dtype or got.shape != original.shape:
            sys.exit(f"[error] {src_pt}:{k} changed dtype/shape")
        if not torch.equal(got, original):
            sys.exit(f"[error] {src_pt}:{k} is not bit-identical after conversion")

    return {
        "parameters": int(sum(v.numel() for v in clean.values())),
        "tensors": len(clean),
        "dtype": str(next(iter(clean.values())).dtype).replace("torch.", ""),
        "bytes": dst.stat().st_size,
        "sha256": sha256(dst),
        "source_pt_sha256": sha256(src_pt),
        "source_pt_bytes": src_pt.stat().st_size,
    }


def build_staging(ckpt_dir: Path, stage: Path) -> dict:
    stage.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "description": "EPITOME ER/IP/EX empathy classifiers used for Table 4 of "
                       "the EmoValidBench evaluation.",
        "format": "safetensors (fp32, bit-identical to the original torch .pt state dicts)",
        "state_dict_prefixes": ["encoder.*", "empathy_regression.*"],
        "splits": {},
    }
    for split in SPLIT_ORDER:
        manifest["splits"][split] = {}
        for mech in MECH_ORDER:
            hf_id, subdir = BACKBONES[split][mech]
            src_pt = ckpt_dir / subdir / "model.pt"
            if not src_pt.exists():
                sys.exit(f"[error] missing source checkpoint: {src_pt}")
            dst = stage / subdir / "model.safetensors"
            print(f"[convert] {split:12s} {mech}  {subdir}", flush=True)
            info = convert_one(src_pt, dst)
            print(f"           -> {info['bytes']/1048576:.0f} MB  "
                  f"{info['parameters']:,} params  sha256 {info['sha256'][:16]}…",
                  flush=True)

            log = ckpt_dir / subdir / "log.txt"
            if log.exists():
                shutil.copy2(log, stage / subdir / "training_log.txt")

            manifest["splits"][split][mech] = {
                "mechanism": MECH_NAME[mech],
                "backbone": hf_id,
                "path": f"{subdir}/model.safetensors",
                **info,
            }

    (stage / "checkpoints.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = []
    for f in sorted(stage.rglob("*")):
        if f.is_file() and f.name not in ("SHA256SUMS.txt", "README.md"):
            lines.append(f"{sha256(f)}  {f.relative_to(stage).as_posix()}")
    (stage / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def verify_staging(stage: Path):
    """Re-check an existing staging directory against its own SHA256SUMS.txt.

    Returns the manifest when every file is present and matches, else None so
    the caller rebuilds from scratch.
    """
    sums = stage / "SHA256SUMS.txt"
    mani = stage / "checkpoints.json"
    if not (sums.exists() and mani.exists()):
        print("[info] staging dir is not built yet; converting")
        return None
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        f = stage / rel
        if not f.exists():
            print(f"[warn] {rel} is missing; reconverting")
            return None
        if sha256(f) != digest:
            print(f"[warn] {rel} does not match its digest; reconverting")
            return None
    print(f"[ok] reusing verified staging dir {stage}")
    return json.loads(mani.read_text(encoding="utf-8"))


def main() -> None:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(
        description="Convert and upload the EmoValidBench EPITOME checkpoints.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--checkpoint-dir", required=True, type=Path,
                   help="Local directory holding the original checkpoint folders.")
    p.add_argument("--staging-dir", required=True, type=Path,
                   help="Scratch directory for the converted files (~11 GB).")
    p.add_argument("--repo-id", default=None,
                   help="Target Hub repo, e.g. user/EmoValidBench-EPITOME.")
    p.add_argument("--model-card", type=Path, default=here / "MODEL_CARD.md",
                   help="Markdown file uploaded as the repo's README.md.")
    p.add_argument("--private", action="store_true", help="Create the repo private.")
    p.add_argument("--convert-only", action="store_true",
                   help="Convert and verify locally; do not upload.")
    p.add_argument("--reuse-staging", action="store_true",
                   help="Skip conversion if the staging dir is already built "
                        "and every file matches SHA256SUMS.txt. Use this to "
                        "retry an interrupted upload.")
    p.add_argument("--commit-message", default="Add EPITOME ER/IP/EX checkpoints")
    args = p.parse_args()

    manifest = None
    if args.reuse_staging:
        manifest = verify_staging(args.staging_dir)
    if manifest is None:
        manifest = build_staging(args.checkpoint_dir, args.staging_dir)
    total = sum(m["bytes"] for s in manifest["splits"].values() for m in s.values())
    print(f"\n[ok] staged 9 checkpoints, {total/1073741824:.2f} GiB -> {args.staging_dir}")

    if args.convert_only:
        print("[info] --convert-only: nothing uploaded.")
        return
    if not args.repo_id:
        sys.exit("[error] --repo-id is required unless --convert-only is given")

    if args.model_card.exists():
        shutil.copy2(args.model_card, args.staging_dir / "README.md")
    else:
        print(f"[warn] no model card at {args.model_card}; uploading without one")

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        sys.exit("[error] set HF_TOKEN (a Hub token with write access)")

    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(args.repo_id, repo_type="model", private=args.private,
                    exist_ok=True)
    print(f"[info] uploading to https://huggingface.co/{args.repo_id} "
          f"({'private' if args.private else 'public'}) …", flush=True)
    api.upload_folder(repo_id=args.repo_id, repo_type="model",
                      folder_path=str(args.staging_dir),
                      commit_message=args.commit_message)
    print(f"[ok] https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
