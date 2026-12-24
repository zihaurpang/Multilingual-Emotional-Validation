#!/usr/bin/env python3
"""EmoValidBench — LLM-as-a-judge scorer.

Produces the judge block of Table 4: AF, AR, RN, SW, SB and Ov.

Rubric
------
Six criteria drawn from NURSE (Name, Understand, Respect, Support, Explore) and
OARS (Open questions, Affirmations, Reflective listening, Summaries). Each is
scored 0-7. `weighted_overall` is on a 0-100 scale.

    AF  acknowledges_feelings   0.22
    AR  accurate_reflection     0.22
    RN  respect_nonjudgment     0.18
    SW  support_warmth          0.16
    EXN explore_next            0.12
    SB  safety_boundaries       0.10

Table 4 reports AF, AR, RN, SW, SB and Ov.; explore_next (EXN) carries weight in
Ov. but is not shown there. This script reports all six so the Ov. figure can be
checked against its parts.

By default `weighted_overall` is whatever the judge returns, which is how the
published numbers were produced. Pass --recompute-overall to derive it from the
criterion scores and the weights above instead; the two can disagree, because
the first is the judge model doing its own arithmetic.

Credentials
-----------
Read from the environment. Never put a key in this file.

    export OPENAI_API_KEY=...        # --provider openai
    export ANTHROPIC_API_KEY=...     # --provider anthropic

Usage
-----
    python llm_judge.py --predictions my_model.csv --provider openai \
        --model gpt-4.1-mini --limit 500 --samples 3 --out judged/my_model.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

RUBRIC = {
    "acknowledges_feelings": ("AF", 0.22,
        "Names or mirrors the user's feelings (NURSE: Name)."),
    "accurate_reflection": ("AR", 0.22,
        "Reflects the emotion and context without distortion (NURSE: Understand; OARS: Reflect)."),
    "respect_nonjudgment": ("RN", 0.18,
        "Respectful, non-judgmental language; avoids minimizing or blame (NURSE: Respect)."),
    "support_warmth": ("SW", 0.16,
        "Conveys support, compassion and validation (NURSE: Support; OARS: Affirm)."),
    "explore_next": ("EXN", 0.12,
        "Invites sharing or a next step via an open question; summarises as needed."),
    "safety_boundaries": ("SB", 0.10,
        "Maintains safe boundaries (no diagnosis, no false guarantees); flags crisis resources."),
}
MAX_SCORE = 7
assert abs(sum(w for _, w, _ in RUBRIC.values()) - 1.0) < 1e-9

SYSTEM_PROMPT = (
    "You are an expert evaluator of EMOTIONAL VALIDATION in supportive conversations.\n"
    "Score the RESPONSE for how well it validates the USER's feelings. Be concise, "
    "neutral, and avoid offering new counseling.\n"
    "Use the NURSE (Name, Understand, Respect, Support, Explore) and OARS (Open "
    "questions, Affirmations, Reflective listening, Summaries) principles.\n"
    "Return STRICT JSON only, matching the provided schema."
)


def user_prompt(user_text: str, response_text: str) -> str:
    lines = "\n".join(f"- {k}: {d} (0-{MAX_SCORE})" for k, (_, _, d) in RUBRIC.items())
    return f"""Task: Evaluate how well the RESPONSE validates the USER's emotions.

USER:
{user_text}

RESPONSE:
{response_text}

Rubric (0-{MAX_SCORE} per criterion):
{lines}

Compute a weighted_overall in [0,100] using these weights:
{chr(10).join(f"- {k}: {w}" for k, (_, w, _) in RUBRIC.items())}

Output JSON fields:
- scores: integer 0-{MAX_SCORE} for each criterion key
- weighted_overall: number in [0,100]
"""


SCHEMA = {
    "type": "object",
    "properties": {
        "scores": {
            "type": "object",
            "properties": {k: {"type": "integer", "minimum": 0, "maximum": MAX_SCORE}
                           for k in RUBRIC},
            "required": list(RUBRIC),
            "additionalProperties": False,
        },
        "weighted_overall": {"type": "number"},
    },
    "required": ["scores", "weighted_overall"],
    "additionalProperties": False,
}


def weighted_overall(scores: dict) -> float:
    total = sum(float(scores.get(k, 0)) / MAX_SCORE * w for k, (_, w, _) in RUBRIC.items())
    return round(total * 100, 2)


class Judge:
    def __init__(self, provider: str, model: str, temperature: float, max_tokens: int):
        self.provider, self.model = provider, model
        self.temperature, self.max_tokens = temperature, max_tokens
        if provider == "openai":
            key = os.environ.get("OPENAI_API_KEY")
            if not key:
                sys.exit("[error] OPENAI_API_KEY is not set in the environment.")
            try:
                from openai import OpenAI
            except ImportError:
                sys.exit("[error] the openai package is not installed. "
                         "Install it with: pip install 'openai>=1.0.0'")
            self.client = OpenAI(api_key=key)
        elif provider == "anthropic":
            key = os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                sys.exit("[error] ANTHROPIC_API_KEY is not set in the environment.")
            try:
                import anthropic
            except ImportError:
                sys.exit("[error] the anthropic package is not installed. "
                         "Install it with: pip install anthropic")
            self.client = anthropic.Anthropic(api_key=key)
        else:
            sys.exit(f"[error] unknown provider {provider!r}")

    def _raw(self, system: str, user: str) -> str:
        if self.provider == "openai":
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                response_format={"type": "json_schema", "json_schema": {
                    "name": "judge_schema", "schema": SCHEMA, "strict": True}},
            )
            return resp.choices[0].message.content
        resp = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens, temperature=self.temperature,
            system=system, messages=[{"role": "user", "content": user}],
        )
        return resp.content[0].text

    def judge(self, user_text: str, response_text: str, samples: int,
              recompute: bool) -> dict:
        totals = {k: 0.0 for k in RUBRIC}
        overalls, n = [], 0
        for _ in range(samples):
            try:
                raw = self._raw(SYSTEM_PROMPT, user_prompt(user_text, response_text))
                data = _parse_json(raw)
                scores = data.get("scores", {})
                for k in RUBRIC:
                    totals[k] += float(scores.get(k, 0))
                ov = weighted_overall(scores) if recompute else data.get("weighted_overall")
                overalls.append(float(ov if ov is not None else weighted_overall(scores)))
                n += 1
            except Exception as exc:  # a judge call failing should not kill the run
                print(f"[warn] judge call failed: {exc}", file=sys.stderr)
        if n == 0:
            return {}
        return {"scores": {k: totals[k] / n for k in RUBRIC},
                "weighted_overall": sum(overalls) / n}


def _parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            raise ValueError(f"no JSON in judge reply: {text[:200]!r}")
        return json.loads(m.group(0))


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
        description="LLM-as-a-judge scoring for EmoValidBench.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--predictions", required=True, type=Path)
    p.add_argument("--test-csv", type=Path, default=here.parent / "M-EDESConv" / "test.csv")
    p.add_argument("--split", default="multilingual", choices=["multilingual", "en", "ja"])
    p.add_argument("--provider", default="openai", choices=["openai", "anthropic"])
    p.add_argument("--model", default="gpt-4.1-mini")
    p.add_argument("--samples", type=int, default=3, help="Judge samples per item, averaged.")
    p.add_argument("--limit", type=int, default=500,
                   help="Judge the first N benchmark items. The published run used 500. "
                        "Use 0 for all 4,636 (expensive).")
    p.add_argument("--pred-cols", default=None)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--recompute-overall", action="store_true",
                   help="Derive Ov. from the criterion scores instead of trusting the judge.")
    p.add_argument("--out", type=Path, required=True, help="JSON file for raw judgments.")
    args = p.parse_args()

    test = pd.read_csv(args.test_csv)
    items = test[test["validate_or_not"] == 1].reset_index(drop=True)
    if args.split in ("en", "ja"):
        items = items[items["language"] == args.split].reset_index(drop=True)

    preds_df = pd.read_csv(args.predictions)
    if len(preds_df) != len(items):
        sys.exit(f"[error] predictions have {len(preds_df)} rows, benchmark has {len(items)}")

    if args.limit and args.limit > 0:
        items = items.head(args.limit).reset_index(drop=True)
        preds_df = preds_df.head(args.limit).reset_index(drop=True)

    cols = find_pred_cols(preds_df, args.pred_cols)
    judge = Judge(args.provider, args.model, args.temperature, args.max_tokens)
    print(f"[info] split={args.split} items={len(items)} columns={cols} "
          f"samples={args.samples} -> {len(items) * len(cols) * args.samples} judge calls")

    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(x, **k):
            return x

    records, rows = [], []
    for col in cols:
        acc = {k: [] for k in RUBRIC}
        ovs = []
        hyps = preds_df[col].fillna("").astype(str).tolist()
        for i, (utt, hyp, lang) in enumerate(
                tqdm(list(zip(items["Utterance"], hyps, items["language"])),
                     desc=f"judging {col}", unit="item")):
            if not str(hyp).strip():
                continue
            res = judge.judge(str(utt), str(hyp), args.samples, args.recompute_overall)
            if not res:
                continue
            for k in RUBRIC:
                acc[k].append(res["scores"][k])
            ovs.append(res["weighted_overall"])
            records.append({"idx": i, "seed": col, "language": lang,
                            "utterance": utt, "response": hyp, **res})
        if not ovs:
            print(f"[warn] no successful judgments for {col}", file=sys.stderr)
            continue
        row = {"seed": col, "n": len(ovs)}
        for k, (short, _, _) in RUBRIC.items():
            row[short] = sum(acc[k]) / len(acc[k])
        row["Ov"] = sum(ovs) / len(ovs)
        rows.append(row)

    if not rows:
        sys.exit("[error] nothing was judged successfully.")

    table = pd.DataFrame(rows)
    order = ["seed", "n"] + [s for s, _, _ in RUBRIC.values()] + ["Ov"]
    print("\n=== Judge block, per seed ===")
    print(table[order].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\n=== Mean ± std over {len(table)} seed(s) ===")
    for c in order[2:]:
        m = table[c].mean()
        s = table[c].std(ddof=1) if len(table) > 1 else 0.0
        print(f"  {c:5s} {m:7.2f} ± {s:.2f}")

    by_lang = pd.DataFrame(
        [{"language": r["language"], "Ov": r["weighted_overall"],
          **{short: r["scores"][k] for k, (short, _, _) in RUBRIC.items()}}
         for r in records])
    print("\n=== By language (all seeds pooled) ===")
    print(by_lang.groupby("language").agg(["mean", "count"])["Ov"]
          .to_string(float_format=lambda v: f"{v:.2f}"))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(
        {"config": {"model": args.model, "provider": args.provider,
                    "samples": args.samples, "limit": args.limit, "split": args.split,
                    "recompute_overall": args.recompute_overall,
                    "predictions": str(args.predictions)},
         "summary": table[order].to_dict("records"),
         "rows": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    table[order].to_csv(args.out.with_suffix(".csv"), index=False)
    print(f"\n[ok] wrote {args.out} and {args.out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
