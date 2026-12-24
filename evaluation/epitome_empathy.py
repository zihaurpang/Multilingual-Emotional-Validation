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
Not included in this repository (~17 GB). Each is a state_dict for the
Empathy_Encoder below. Lay them out as:

    <checkpoint-dir>/
      emotional-reactions-reddit_3.3B_xlm-roberta-base_multi/model.pt
      interpretations-reddit_3.3B_xlm-roberta-large_multi/model.pt
      explorations-reddit_3.3B_xlm-roberta-base_multi/model.pt

and pass --checkpoint-dir. Per-language variants use the same names with the
_ja / _en encoders listed in BACKBONES.

Usage
-----
    python epitome_empathy.py --predictions my_model.csv \
        --test-csv ../M-EDESConv/test.csv --split multilingual \
        --checkpoint-dir /path/to/pretrained --out my_model_epitome.csv

The output CSV (seed,ER,IP,EX) is what emovalidbench_eval.py reads via
--empathy-scores.
"""
from __future__ import annotations

import argparse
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
    p.add_argument("--checkpoint-dir", required=True, type=Path,
                   help="Directory holding the ER/IP/EX checkpoint folders.")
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
        ckpt = args.checkpoint_dir / subdir / "model.pt"
        if not ckpt.exists():
            sys.exit(f"[error] missing checkpoint: {ckpt}")
        print(f"[info] {mech}: {hf_id}  <-  {ckpt}")
        model = EmpathyEncoder(hf_id)
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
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
