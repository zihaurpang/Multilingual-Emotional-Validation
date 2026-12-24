#!/usr/bin/env python3
"""EmoValidBench — ER / IP / EX empathy-signal scorer.

Produces the ER, IP and EX columns of Table 4. These are EPITOME communication
mechanisms (Sharma et al., 2020): Emotional Reaction, Interpretation, Exploration.

What the score means
--------------------
Three binary classifiers label the *generated* response and the *reference*
response independently. The reported figure is the weighted F1 between the two
label sequences — i.e. how well the generation reproduces the empathy signals of
the human reference. It is agreement with the reference, NOT accuracy against a
gold empathy annotation, despite the `_acc` column name used in earlier runs.

Checkpoints
-----------
The nine classifiers are too large for GitHub, so they live on the Hugging Face
Hub and are fetched automatically the first time you run this script:

    https://huggingface.co/iwasetakumi/EmoValidBench-EPITOME

Only the three files your --split needs are downloaded (~4.2 GB for
multilingual, ~2.0 GB for en, ~4.2 GB for ja), and they are cached under
~/.cache/huggingface -- set HF_HOME to put the cache somewhere else.

If you already have the checkpoints locally, pass --checkpoint-dir and nothing
is downloaded. That directory must hold one folder per mechanism, named as in
BACKBONES below, each containing model.safetensors or the original model.pt:

    <checkpoint-dir>/
      emotional-reactions-reddit_3.3B_xlm-roberta-base_multi/model.safetensors
      interpretations-reddit_3.3B_xlm-roberta-large_multi/model.safetensors
      explorations-reddit_3.3B_xlm-roberta-base_multi/model.safetensors

Usage
-----
    # Checkpoints downloaded on demand:
    python epitome_empathy.py --predictions my_model.csv \
        --test-csv ../M-EDESConv/test.csv --split multilingual \
        --out my_model_epitome.csv

    # Or point at a local copy:
    python epitome_empathy.py --predictions my_model.csv \
        --test-csv ../M-EDESConv/test.csv --split multilingual \
        --checkpoint-dir /path/to/pretrained --out my_model_epitome.csv

The output CSV (seed,ER,IP,EX) is what emovalidbench_eval.py reads via
--empathy-scores.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

# Encoder backbone and checkpoint folder for each split / mechanism.
# (hf_model_id, checkpoint_subdirectory)
BACKBONES = {
    "multilingual": {
        "ER": ("FacebookAI/xlm-roberta-base",
               "emotional-reactions-reddit_3.3B_xlm-roberta-base_multi"),
        "IP": ("FacebookAI/xlm-roberta-large",
               "interpretations-reddit_3.3B_xlm-roberta-large_multi"),
        "EX": ("FacebookAI/xlm-roberta-base",
               "explorations-reddit_3.3B_xlm-roberta-base_multi"),
    },
    "en": {
        "ER": ("roberta-base", "emotion_react_roberta-base_en"),
        "IP": ("studio-ousia/luke-base", "interpretations_studio-ousia_luke-base_en"),
        "EX": ("roberta-base", "explorations_roberta-base_en"),
    },
    "ja": {
        "ER": ("studio-ousia/luke-japanese-base",
               "emotional-reactions-reddit_ja_3.3B_luke-japanese-base_ja"),
        "IP": ("studio-ousia/luke-japanese-base",
               "interpretations-reddit_ja_3.3B_luke-japanese-base_ja"),
        "EX": ("studio-ousia/luke-japanese-large",
               "explorations-reddit_ja_3.3B_luke-japanese-large_ja"),
    },
}


# Public checkpoint repository. Override with --hf-repo or by exporting
# EMOVALIDBENCH_EPITOME_REPO=<user>/<repo>.
DEFAULT_HF_REPO = os.environ.get("EMOVALIDBENCH_EPITOME_REPO",
                                 "iwasetakumi/EmoValidBench-EPITOME")


def resolve_checkpoint(subdir: str, mech: str, checkpoint_dir, hf_repo: str,
                       revision: str, allow_download: bool) -> Path:
    """Return a local path to the weights for one mechanism.

    A --checkpoint-dir, when given, wins and is used offline: either
    model.safetensors or the original model.pt is accepted. Otherwise the file
    is pulled from the Hub and cached under ~/.cache/huggingface.
    """
    if checkpoint_dir is not None:
        for name in ("model.safetensors", "model.pt"):
            cand = Path(checkpoint_dir) / subdir / name
            if cand.exists():
                return cand
        sys.exit(f"[error] {mech}: no model.safetensors or model.pt in "
                 f"{Path(checkpoint_dir) / subdir}")

    if not allow_download:
        sys.exit(f"[error] {mech}: --no-download was given, so a local "
                 f"--checkpoint-dir is required.")

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        sys.exit("[error] huggingface_hub is required to fetch checkpoints.\n"
                 "        pip install huggingface_hub   (or pass --checkpoint-dir)")

    try:
        return Path(hf_hub_download(repo_id=hf_repo, revision=revision,
                                    filename=f"{subdir}/model.safetensors"))
    except Exception as exc:
        sys.exit(f"[error] {mech}: could not download {subdir}/model.safetensors "
                 f"from {hf_repo}\n        {type(exc).__name__}: {exc}\n"
                 f"        If you already hold the checkpoints, pass "
                 f"--checkpoint-dir instead.")


def load_state_dict(path: Path):
    """Load a state dict from safetensors or from a torch .pt file."""
    if path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError:
            sys.exit("[error] safetensors is required to read "
                     f"{path.name}\n        pip install safetensors")
        return load_file(str(path))
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:          # torch < 1.13 has no weights_only argument
        return torch.load(path, map_location="cpu")


class EmpathyHead(nn.Module):
    def __init__(self, input_size: int, num_labels: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.dense = nn.Linear(input_size, input_size)
        self.out_proj = nn.Linear(input_size, num_labels)

    def forward(self, x):
        x = self.dropout(x)
        x = torch.relu(self.dense(x))
        x = self.dropout(x)
        return self.out_proj(x)


class EmpathyEncoder(nn.Module):
    """CLS-pooled encoder + 2-way head; matches the released checkpoints."""

    def __init__(self, base_model: str, hidden_dropout_prob: float = 0.1,
                 num_labels: int = 2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base_model)
        hidden = self.encoder.config.hidden_size
        self.empathy_regression = EmpathyHead(hidden, num_labels, hidden_dropout_prob)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.empathy_regression(out.last_hidden_state[:, 0, :])


class PairDataset(Dataset):
    def __init__(self, generated, reference, tokenizer, max_len: int):
        self.generated, self.reference = generated, reference
        self.tok, self.max_len = tokenizer, max_len

    def __len__(self):
        return len(self.generated)

    def _enc(self, text):
        return self.tok(text, return_tensors="pt", max_length=self.max_len,
                        truncation=True, padding="max_length")

    def __getitem__(self, i):
        g, t = self._enc(self.generated[i]), self._enc(self.reference[i])
        return {
            "ids_g": g["input_ids"].flatten(),
            "mask_g": g["attention_mask"].flatten(),
            "ids_t": t["input_ids"].flatten(),
            "mask_t": t["attention_mask"].flatten(),
        }


@torch.no_grad()
def score_mechanism(model, tokenizer, generated, reference, device,
                    batch_size: int, max_len: int) -> float:
    loader = DataLoader(PairDataset(generated, reference, tokenizer, max_len),
                        batch_size=batch_size, shuffle=False)
    pred_g, pred_t = [], []
    for batch in loader:
        lg = model(input_ids=batch["ids_g"].to(device),
                   attention_mask=batch["mask_g"].to(device))
        lt = model(input_ids=batch["ids_t"].to(device),
                   attention_mask=batch["mask_t"].to(device))
        pred_g.extend(np.argmax(lg.cpu().numpy(), axis=1).tolist())
        pred_t.extend(np.argmax(lt.cpu().numpy(), axis=1).tolist())
    return f1_score(pred_t, pred_g, average="weighted") * 100


def find_pred_cols(df: pd.DataFrame, explicit: str | None) -> list[str]:
    if explicit:
        return [c.strip() for c in explicit.split(",") if c.strip()]
    cleaned = sorted([c for c in df.columns if re.fullmatch(r"seed_\d+_cleaned", c)],
                     key=lambda c: int(c.split("_")[1]))
    if cleaned:
        return cleaned
    seeds = sorted([c for c in df.columns if re.fullmatch(r"seed_\d+", c)],
                   key=lambda c: int(c.split("_")[1]))
    if seeds:
        return seeds
    for single in ("generated", "response", "prediction", "hypothesis"):
        if single in df.columns:
            return [single]
    sys.exit(f"[error] no prediction column found in {list(df.columns)}")


def main() -> None:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(
        description="Score ER / IP / EX empathy signals for EmoValidBench.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--predictions", required=True, type=Path)
    p.add_argument("--test-csv", type=Path, default=here.parent / "M-EDESConv" / "test.csv")
    p.add_argument("--split", default="multilingual", choices=["multilingual", "en", "ja"])
    p.add_argument("--checkpoint-dir", type=Path, default=None,
                   help="Local directory holding the ER/IP/EX checkpoint "
                        "folders. Omit it to download them from the Hub.")
    p.add_argument("--hf-repo", default=DEFAULT_HF_REPO,
                   help="Hugging Face repo to fetch checkpoints from.")
    p.add_argument("--hf-revision", default="main",
                   help="Branch, tag or commit of --hf-repo to pin.")
    p.add_argument("--no-download", action="store_true",
                   help="Never touch the network; requires --checkpoint-dir.")
    p.add_argument("--pred-cols", default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    test = pd.read_csv(args.test_csv)
    items = test[test["validate_or_not"] == 1].reset_index(drop=True)
    if args.split in ("en", "ja"):
        items = items[items["language"] == args.split].reset_index(drop=True)
    refs = items["Response"].fillna("").astype(str).tolist()

    preds_df = pd.read_csv(args.predictions)
    if len(preds_df) != len(items):
        sys.exit(f"[error] predictions have {len(preds_df)} rows, benchmark has {len(items)}")

    cols = find_pred_cols(preds_df, args.pred_cols)
    device = torch.device(args.device)
    print(f"[info] split={args.split} items={len(items)} device={device} columns={cols}")

    rows = []
    for mech in ("ER", "IP", "EX"):
        hf_id, subdir = BACKBONES[args.split][mech]
        ckpt = resolve_checkpoint(subdir, mech, args.checkpoint_dir,
                                  args.hf_repo, args.hf_revision,
                                  allow_download=not args.no_download)
        print(f"[info] {mech}: {hf_id}  <-  {ckpt}")
        model = EmpathyEncoder(hf_id)
        model.load_state_dict(load_state_dict(ckpt))
        model.to(device).eval()
        tok = AutoTokenizer.from_pretrained(hf_id)

        for col in cols:
            hyps = preds_df[col].fillna("").astype(str).tolist()
            f1 = score_mechanism(model, tok, hyps, refs, device,
                                 args.batch_size, args.max_len)
            rows.append({"seed": col, "mechanism": mech, "score": f1})
            print(f"       {col:18s} {mech} = {f1:.2f}")

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    table = (pd.DataFrame(rows)
               .pivot(index="seed", columns="mechanism", values="score")
               .reindex(cols)[["ER", "IP", "EX"]]
               .reset_index())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"\n{table.to_string(index=False, float_format=lambda v: f'{v:.2f}')}")
    print(f"\n[ok] wrote {args.out} — pass it to emovalidbench_eval.py --empathy-scores")


if __name__ == "__main__":
    main()
