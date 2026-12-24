#!/usr/bin/env python3
"""EmoValidBench — reference evaluation script for the validating-response
generation task of M-EDESConv.

Paper: Pang, Fu, Inoue and Kawahara, "I Understand How You Feel: Enhancing Deeper
Emotional Support Through Multilingual Emotional Validation in Dialogue System",
SIGDIAL 2026, pages 219-236. https://aclanthology.org/2026.sigdial-1.16/

Scores a file of generated responses against the M-EDESConv test split and
reports the "traditional" block of Table 4: BERT, BLEU, D1, D2, and AVG.
ER / IP / EX come from the separate EPITOME scorer (see epitome_empathy.py) and
can be merged in with --empathy-scores so that AVG is complete.

Benchmark items
---------------
EmoValidBench uses every test-split turn whose gold validation label is 1:

    df = pd.read_csv("M-EDESConv/test.csv")
    df = df[df["validate_or_not"] == 1]      # 4,636 items (2,456 en / 2,180 ja)

Row order in the shipped test.csv defines item identity; see make_item_manifest.py.

Usage
-----
    python emovalidbench_eval.py --predictions my_model.csv
    python emovalidbench_eval.py --predictions my_model.csv --split ja
    python emovalidbench_eval.py --predictions my_model.csv \
        --empathy-scores my_model_epitome.csv --out results/my_model.csv

The predictions file must have one row per benchmark item, in benchmark order.
Prediction columns are auto-detected: seed_1_cleaned.. if present, else seed_1..,
else a single column named generated / response / prediction / hypothesis.
If the file carries an "Utterance" column it is checked against the benchmark
and a mismatch is a hard error.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Tokenisation.  English: Moses.  Japanese: MeCab -Owakati.  This mirrors the
# paper ("English via mosestokenizer; Japanese via MeCab + UniDic ... to ensure
# comparability across BLEU and Distinct-n implementations").
# ----------------------------------------------------------------------------
_JA_CHAR_RE = re.compile(r"[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uFF66-\uFF9F]")

_MT_EN = None
_MT_JA = None


_FALLBACK_EN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_warned: set[str] = set()


def _warn_once(key: str, msg: str) -> None:
    if key not in _warned:
        _warned.add(key)
        print(f"[warn] {msg}", file=sys.stderr)


def _moses():
    """Moses tokeniser for English, as used for the published numbers."""
    global _MT_EN
    if _MT_EN is None:
        try:
            from sacremoses import MosesTokenizer

            _MT_EN = MosesTokenizer(lang="en")
        except ImportError:
            _warn_once(
                "moses",
                "sacremoses is not installed; falling back to a regex tokeniser for "
                "English. BLEU and D1/D2 will differ slightly from the published "
                "numbers. Install it with: pip install sacremoses",
            )
            _MT_EN = False
    return _MT_EN


def _mecab():
    """MeCab -Owakati for Japanese, as used for the published numbers."""
    global _MT_JA
    if _MT_JA is None:
        try:
            import MeCab

            _MT_JA = ("mecab", MeCab.Tagger("-Owakati"))
        except ImportError:
            try:
                import fugashi

                _warn_once(
                    "fugashi",
                    "mecab-python3 is not installed; falling back to fugashi. Results "
                    "match only if the same dictionary is used. Install with: "
                    "pip install mecab-python3 unidic-lite",
                )
                _MT_JA = ("fugashi", fugashi.Tagger("-Owakati"))
            except ImportError:
                sys.exit(
                    "[error] no Japanese tokeniser. Install one with:\n"
                    "    pip install mecab-python3 unidic-lite"
                )
    return _MT_JA


def tokenize(text: str, lang: str) -> list[str]:
    """Tokenise `text` as language `lang` ('en' or 'ja')."""
    s = "" if text is None else str(text).strip()
    if not s:
        return []
    if lang == "ja":
        kind, tagger = _mecab()
        if kind == "mecab":
            return tagger.parse(s).strip().split()
        return [w.surface for w in tagger(s)]
    mt = _moses()
    if mt is False:
        return _FALLBACK_EN_RE.findall(s)
    return mt.tokenize(s, return_str=False)


def tokenizer_backends() -> str:
    """Which tokenisers are actually in use, so a run can be reported honestly."""
    en = "Moses (sacremoses)" if _moses() is not False else "regex fallback"
    ja = {"mecab": "MeCab -Owakati", "fugashi": "fugashi fallback"}[_mecab()[0]]
    return f"English: {en} | Japanese: {ja}"


def detect_lang(text: str) -> str:
    """Per-string language guess, used only with --lang-source langdetect."""
    import langdetect
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0  # langdetect is otherwise non-deterministic
    try:
        return "ja" if langdetect.detect(str(text)) == "ja" else "en"
    except Exception:
        return "ja" if _JA_CHAR_RE.search(str(text)) else "en"


# ----------------------------------------------------------------------------
# Benchmark items
# ----------------------------------------------------------------------------
def load_benchmark(test_csv: Path, split: str) -> pd.DataFrame:
    df = pd.read_csv(test_csv)
    required = {"Utterance", "Response", "validate_or_not", "language"}
    missing = required - set(df.columns)
    if missing:
        sys.exit(f"[error] {test_csv} is missing column(s): {sorted(missing)}")

    items = df[df["validate_or_not"] == 1].reset_index(drop=True)
    if split in ("en", "ja"):
        items = items[items["language"] == split].reset_index(drop=True)
    elif split != "multilingual":
        sys.exit(f"[error] --split must be multilingual, en or ja (got {split!r})")

    expected = {"multilingual": 4636, "en": 2456, "ja": 2180}[split]
    if len(items) != expected:
        print(
            f"[warn] {split} split has {len(items)} items, expected {expected}. "
            f"Is {test_csv} the released M-EDESConv/test.csv?",
            file=sys.stderr,
        )
    return items


def find_pred_cols(df: pd.DataFrame, explicit: str | None) -> list[str]:
    if explicit:
        cols = [c.strip() for c in explicit.split(",") if c.strip()]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            sys.exit(f"[error] --pred-cols not found in predictions file: {missing}")
        return cols

    # Chain-of-thought style runs ship raw text plus an extracted answer; the
    # extracted column is the one that should be scored.
    cleaned = sorted(
        [c for c in df.columns if re.fullmatch(r"seed_\d+_cleaned", c)],
        key=lambda c: int(c.split("_")[1]),
    )
    if cleaned:
        return cleaned

    seeds = sorted(
        [c for c in df.columns if re.fullmatch(r"seed_\d+", c)],
        key=lambda c: int(c.split("_")[1]),
    )
    if seeds:
        return seeds

    for single in ("generated", "response", "prediction", "hypothesis"):
        if single in df.columns:
            return [single]

    sys.exit(
        "[error] no prediction column found. Expected seed_1.., seed_1_cleaned.., "
        f"or one of generated/response/prediction/hypothesis. Got: {list(df.columns)}"
    )


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def distinct_n(token_lists: list[list[str]], n: int) -> float:
    from nltk import ngrams

    total, seen = 0, set()
    for toks in token_lists:
        grams = list(ngrams(toks, n)) if n > 1 else [(t,) for t in toks]
        total += len(grams)
        seen.update(grams)
    return len(seen) / max(total, 1)


def bleu_scores(pred_tokens, ref_tokens) -> list[float]:
    """Sentence BLEU-1..4 against one reference, smoothing method1, averaged
    over items — the configuration behind the paper's BLEU column."""
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

    smooth = SmoothingFunction().method1
    weights = [
        (1, 0, 0, 0),
        (0.5, 0.5, 0, 0),
        (1 / 3, 1 / 3, 1 / 3, 0),
        (0.25, 0.25, 0.25, 0.25),
    ]
    per_item = []
    for pt, rt in zip(pred_tokens, ref_tokens):
        if not rt:
            continue
        per_item.append(
            [sentence_bleu([rt], pt, smoothing_function=smooth, weights=w) for w in weights]
        )
    if not per_item:
        return [float("nan")] * 4
    return list(np.mean(per_item, axis=0))


def bertscore_f1(preds, refs, model_type: str, batch_size: int, device: str):
    import evaluate

    scorer = evaluate.load("bertscore")
    out = scorer.compute(
        predictions=list(preds),
        references=[[r] for r in refs],
        model_type=model_type,
        batch_size=batch_size,
        device=device,
    )
    return (
        float(np.mean(out["precision"])),
        float(np.mean(out["recall"])),
        float(np.mean(out["f1"])),
    )


# ----------------------------------------------------------------------------
def main() -> None:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(
        description="Evaluate generated validating responses on EmoValidBench.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--predictions", type=Path,
                   help="CSV of generated responses, one row per benchmark item.")
    p.add_argument("--self-test", nargs="?", type=int, const=200, default=None,
                   metavar="N",
                   help="Check the installation without a predictions file: score the "
                        "reference responses against themselves on the first N items "
                        "(default 200). A correct install gives BLEU=100 and BERT=100.")
    p.add_argument("--test-csv", type=Path, default=here.parent / "M-EDESConv" / "test.csv",
                   help="The released M-EDESConv test split.")
    p.add_argument("--split", default="multilingual", choices=["multilingual", "en", "ja"])
    p.add_argument("--pred-cols", default=None,
                   help="Comma-separated prediction columns. Default: auto-detect.")
    p.add_argument("--empathy-scores", type=Path, default=None,
                   help="CSV from epitome_empathy.py with columns seed,ER,IP,EX. "
                        "Required for the AVG column.")
    p.add_argument("--lang-source", default="dataset", choices=["dataset", "langdetect"],
                   help="Tokeniser language per item: the split's `language` column, "
                        "or per-string langdetect as in the original run.")
    p.add_argument("--bertscore-model", default="xlm-roberta-large")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default=None,
                   help="Torch device for BERTScore, e.g. cuda:0 or cpu. "
                        "Default: cuda when available, else cpu.")
    p.add_argument("--skip-bertscore", action="store_true",
                   help="Compute BLEU/D1/D2 only. BERT and AVG are left blank.")
    p.add_argument("--out", type=Path, default=None, help="Write the per-seed table here.")
    args = p.parse_args()

    if args.device is None:
        try:
            import torch

            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            args.device = "cpu"

    items = load_benchmark(args.test_csv, args.split)

    if args.self_test is not None:
        items = items.head(args.self_test).reset_index(drop=True)
        preds_df = pd.DataFrame({"Utterance": items["Utterance"],
                                 "self_test": items["Response"]})
        args.pred_cols = "self_test"
        print(f"[self-test] scoring {len(items)} reference responses against "
              f"themselves; BLEU and BERT should both be 100.00")
    elif args.predictions is None:
        sys.exit("[error] give --predictions FILE, or --self-test to check the install.")
    else:
        preds_df = pd.read_csv(args.predictions)

    refs = items["Response"].fillna("").astype(str).tolist()
    if len(preds_df) != len(items):
        sys.exit(
            f"[error] {args.predictions} has {len(preds_df)} rows but the {args.split} "
            f"benchmark has {len(items)}. Predictions must be one row per item, in "
            f"benchmark order."
        )
    if "Utterance" in preds_df.columns:
        mismatch = (
            preds_df["Utterance"].astype(str).values != items["Utterance"].astype(str).values
        ).sum()
        if mismatch:
            sys.exit(
                f"[error] {mismatch} of {len(items)} Utterance values do not match the "
                f"benchmark. The predictions are out of order or from a different split."
            )
        print(f"[ok] Utterance column matches all {len(items)} benchmark items.")

    pred_cols = find_pred_cols(preds_df, args.pred_cols)
    print(f"[info] split={args.split}  items={len(items)}  scoring columns: {pred_cols}")
    print(f"[info] tokenisers -> {tokenizer_backends()}")
    print(f"[info] lang-source={args.lang_source}"
          + ("" if args.skip_bertscore else f"  bertscore={args.bertscore_model} "
                                            f"device={args.device}"))

    # "dataset": every string of an item is tokenised as that item's language.
    # "langdetect": each string is detected on its own, as the original scorer did,
    # so a reply written in the other language is tokenised as that language.
    if args.lang_source == "dataset":
        langs = items["language"].tolist()
        ref_tokens = [tokenize(r, l) for r, l in zip(refs, langs)]
    else:
        langs = None
        ref_tokens = [tokenize(r, detect_lang(r)) for r in refs]

    empathy = None
    if args.empathy_scores:
        empathy = pd.read_csv(args.empathy_scores)
        need = {"seed", "ER", "IP", "EX"}
        if not need.issubset(empathy.columns):
            sys.exit(f"[error] --empathy-scores needs columns {sorted(need)}; "
                     f"got {list(empathy.columns)}")
        empathy = empathy.set_index("seed")

    rows = []
    for col in pred_cols:
        hyps = preds_df[col].fillna("").astype(str).tolist()
        if langs is None:
            hyp_tokens = [tokenize(h, detect_lang(h)) for h in hyps]
        else:
            hyp_tokens = [tokenize(h, l) for h, l in zip(hyps, langs)]

        b1, b2, b3, b4 = bleu_scores(hyp_tokens, ref_tokens)
        d1 = distinct_n(hyp_tokens, 1)
        d2 = distinct_n(hyp_tokens, 2)
        print(f"  {col:18s} BLEU={b1 * 100:.2f}  D1={d1 * 100:.2f}  D2={d2 * 100:.2f}"
              + ("" if args.skip_bertscore else "  (BERTScore running...)"), flush=True)

        if args.skip_bertscore:
            bp = br = bf = math.nan
        else:
            try:
                bp, br, bf = bertscore_f1(hyps, refs, args.bertscore_model,
                                          args.batch_size, args.device)
            except Exception as exc:
                name = type(exc).__name__
                if args.device != "cpu" and (
                        "CUDA" in str(exc) or "cuda" in str(exc) or "Accelerator" in name
                        or "out of memory" in str(exc).lower()):
                    sys.exit(
                        f"\n[error] BERTScore failed on device {args.device!r}: "
                        f"{name}: {str(exc).splitlines()[0]}\n"
                        f"        Retry on the CPU with --device cpu, pick another card "
                        f"with --device cuda:N,\n"
                        f"        or lower --batch-size if the card ran out of memory."
                    )
                raise

        row = {
            "seed": col,
            "BERT": bf * 100,
            "BLEU": b1 * 100,            # the paper's BLEU column is BLEU-1
            "D1": d1 * 100,
            "D2": d2 * 100,
            "BLEU-2": b2 * 100,
            "BLEU-3": b3 * 100,
            "BLEU-4": b4 * 100,
            "BERT_precision": bp * 100,
            "BERT_recall": br * 100,
        }

        if empathy is not None and col in empathy.index and not args.skip_bertscore:
            e = empathy.loc[col]
            row["ER"], row["IP"], row["EX"] = float(e["ER"]), float(e["IP"]), float(e["EX"])
            row["AVG"] = float(
                np.mean([row["BERT"], row["BLEU"], row["D1"], row["D2"],
                         row["ER"], row["IP"], row["EX"]])
            )
        else:
            row["ER"] = row["IP"] = row["EX"] = row["AVG"] = math.nan

        rows.append(row)
        if not args.skip_bertscore:
            print(f"  {col:18s} BERT={row['BERT']:.2f}", flush=True)

    table = pd.DataFrame(rows)
    paper_cols = ["seed", "BERT", "BLEU", "D1", "D2", "ER", "IP", "EX", "AVG"]
    extra = [c for c in table.columns if c not in paper_cols]

    print("\n=== Table 4 columns, per seed ===")
    print(table[paper_cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    num = table.drop(columns=["seed"])
    print(f"\n=== Mean ± std over {len(table)} seed(s) ===")
    for c in [c for c in paper_cols if c != "seed"] + extra:
        m, s = num[c].mean(), num[c].std(ddof=1) if len(num) > 1 else 0.0
        if math.isnan(m):
            why = ("--skip-bertscore" if c.startswith("BERT") and args.skip_bertscore
                   else "supply --empathy-scores")
            print(f"  {c:16s}      n/a  ({why})")
        else:
            print(f"  {c:16s} {m:7.2f} ± {s:.2f}")

    if empathy is None:
        print("\n[note] ER/IP/EX and AVG are blank. Run epitome_empathy.py and pass its "
              "output to --empathy-scores for the complete Table 4 row.")

    if args.self_test is not None:
        bleu, bert = table["BLEU"].iloc[0], table["BERT"].iloc[0]
        ok_bleu = abs(bleu - 100.0) < 0.01
        ok_bert = args.skip_bertscore or abs(bert - 100.0) < 0.05
        if ok_bleu and ok_bert:
            print("\n[self-test] PASS — the scorer is installed correctly.")
        else:
            print(f"\n[self-test] FAIL — expected BLEU=100 and BERT=100, got "
                  f"BLEU={bleu:.2f}, BERT={bert:.2f}. Check the install.")
            sys.exit(1)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table[paper_cols + extra].to_csv(args.out, index=False)
        print(f"\n[ok] wrote {args.out}")


if __name__ == "__main__":
    main()
