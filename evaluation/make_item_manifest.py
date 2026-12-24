#!/usr/bin/env python3
"""EmoValidBench — emit the benchmark item manifest with stable IDs.

M-EDESConv/test.csv has no ID column: item identity is the row order of the
released file. This script writes that identity out explicitly so results can be
cited and compared item by item.

    python make_item_manifest.py --out generation_test_items.csv

Columns
-------
    gen_item_id          GEN-0000 .. GEN-4635, position in the multilingual set
    lang_item_id         GEN-EN-0000.. / GEN-JA-0000.., position within a language
    test_row_index       0-based row in M-EDESConv/test.csv, header excluded
    language             en | ja
    in_judge_subset_500  item falls in the first 500, the published judge slice
    Utterance            model input
    reference_response   the gold Response

Also prints the SHA-256 of the test split; quote it when reporting results so
readers know which file the IDs refer to.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

EXPECTED = {"multilingual": 4636, "en": 2456, "ja": 2180}


def main() -> None:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Write the EmoValidBench item manifest.")
    p.add_argument("--test-csv", type=Path, default=here.parent / "M-EDESConv" / "test.csv")
    p.add_argument("--out", type=Path, default=Path("generation_test_items.csv"))
    args = p.parse_args()

    if not args.test_csv.exists():
        sys.exit(f"[error] not found: {args.test_csv}")

    digest = hashlib.sha256(args.test_csv.read_bytes()).hexdigest()
    df = pd.read_csv(args.test_csv)
    df["test_row_index"] = range(len(df))

    gen = df[df["validate_or_not"] == 1].reset_index(drop=True)
    gen["gen_item_id"] = [f"GEN-{i:04d}" for i in range(len(gen))]
    for lang in ("en", "ja"):
        mask = gen["language"] == lang
        gen.loc[mask, "lang_item_id"] = [
            f"GEN-{lang.upper()}-{i:04d}" for i in range(int(mask.sum()))
        ]
    gen["in_judge_subset_500"] = gen.index < 500

    out = (gen[["gen_item_id", "lang_item_id", "test_row_index", "language",
                "in_judge_subset_500", "Utterance", "Response"]]
           .rename(columns={"Response": "reference_response"}))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    counts = out["language"].value_counts().to_dict()
    print(f"test split      : {args.test_csv}")
    print(f"sha256          : {digest}")
    print(f"all test rows   : {len(df)}")
    print(f"benchmark items : {len(out)}  ({counts})")
    for split, n in EXPECTED.items():
        got = len(out) if split == "multilingual" else counts.get(split, 0)
        flag = "ok" if got == n else f"MISMATCH, expected {n}"
        print(f"  {split:13s} {got:5d}  {flag}")
    print(f"\n[ok] wrote {args.out}")


if __name__ == "__main__":
    main()
