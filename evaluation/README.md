# EmoValidBench — evaluation

Reference scripts for the validating-response **generation** benchmark of
M-EDESConv, as reported in Table 4 of
[Pang et al., SIGDIAL 2026](https://aclanthology.org/2026.sigdial-1.16/).

```bash
pip install -r requirements.txt

# 1. check the install — no predictions file needed
python emovalidbench_eval.py --self-test

# 2. score your own generations
python emovalidbench_eval.py --predictions my_model.csv
```

`--self-test` scores the reference responses against themselves and should print
`BLEU=100.00`, `BERT=100.00` and `[self-test] PASS`. It also reports which
tokenisers it found, which is what determines whether your figures line up with
the published ones.

On a machine without a working GPU, add `--device cpu`.

## Benchmark items

EmoValidBench is every turn of the M-EDESConv test split whose gold validation
label is 1:

```python
df = pd.read_csv("M-EDESConv/test.csv")
items = df[df["validate_or_not"] == 1].reset_index(drop=True)
```

| split | items |
|---|---|
| `multilingual` | 4,636 |
| `en` | 2,456 |
| `ja` | 2,180 |

The full test split is 12,780 rows (4,636 validating + 8,144 non-validating). The
other 8,144 belong to the identification and timing tasks — **generation uses only
the 4,636**.

`test.csv` has no ID column: item identity is the row order of the released file.
Run `make_item_manifest.py` to write that out explicitly as `GEN-0000 … GEN-4635`
with per-language IDs and the row index into `test.csv`. Please quote the file's
SHA-256 (the script prints it) when reporting per-item results.

## Input format

One row per benchmark item, in benchmark order. Prediction columns are detected
automatically, in this order:

1. `seed_1_cleaned`, `seed_2_cleaned`, … — use these for chain-of-thought style
   systems, where the raw output holds reasoning and the cleaned column holds the
   extracted reply;
2. `seed_1`, `seed_2`, … — one column per decoding seed;
3. a single `generated` / `response` / `prediction` / `hypothesis` column.

Override with `--pred-cols`. If the file carries an `Utterance` column it is
checked against the benchmark and any mismatch is a hard error, so a misaligned
submission fails loudly instead of producing a plausible wrong number.

Submit the reply text only. The scorer does not strip prompt echo, so if your
decoder emits something like `Speaker: ...\nResponse: ...`, cut everything up to
and including the final `Response:` first — otherwise the echoed prompt is scored
as part of the hypothesis.

Metrics are computed per column and reported as mean ± std across columns. The
paper uses five seeds.

## Metrics

### Traditional block — `emovalidbench_eval.py`

| Column | What it is |
|---|---|
| `BERT` | BERTScore **F1** × 100, `xlm-roberta-large`, no rescaling |
| `BLEU` | sentence **BLEU-1** × 100, NLTK, smoothing `method1`, averaged over items |
| `D1`, `D2` | Distinct-1 / Distinct-2 × 100, corpus-level unique n-grams ÷ total |
| `AVG` | arithmetic mean of `BERT, BLEU, D1, D2, ER, IP, EX` |

`BLEU-2`, `BLEU-3`, `BLEU-4`, `BERT_precision` and `BERT_recall` are also written
to the output CSV; the paper's single BLEU column is BLEU-1.

Tokenisation is Moses for English and MeCab `-Owakati` for Japanese.

`AVG` needs all seven components, so it is blank unless `--empathy-scores` is
supplied. The script says so rather than quietly averaging four numbers.

### Empathy signals — `epitome_empathy.py`

`ER`, `IP`, `EX` are the EPITOME mechanisms (Sharma et al., 2020): Emotional
Reaction, Interpretation, Exploration. Three binary classifiers label the
generated response and the reference response independently, and the reported
figure is the **weighted F1 between the two label sequences** — agreement with
the reference, not accuracy against a gold empathy annotation. (Earlier runs
named these columns `ER_acc` / `IP_acc` / `EX_acc`, which is misleading.)

The nine classifiers (10.3 GB in total) are hosted at
[`iwasetakumi/EmoValidBench-EPITOME`](https://huggingface.co/iwasetakumi/EmoValidBench-EPITOME)
and are fetched on demand — only the three your `--split` needs, cached under
`~/.cache/huggingface`. No account or token is required.

```bash
python epitome_empathy.py --predictions my_model.csv \
    --split multilingual --out my_model_epitome.csv
python emovalidbench_eval.py --predictions my_model.csv \
    --empathy-scores my_model_epitome.csv --out results/my_model.csv
```

| flag | effect |
|---|---|
| `--checkpoint-dir DIR` | use a local copy instead; nothing is downloaded. Accepts `model.safetensors` or the original `model.pt`. Layout is in the script's docstring. |
| `--no-download` | fail rather than reach the network; requires `--checkpoint-dir`. |
| `--hf-revision REV` | pin a branch, tag or commit of the checkpoint repo. |
| `--hf-repo ID` | fetch from a mirror. Also settable with `EMOVALIDBENCH_EPITOME_REPO`. |

Which backbone pairs with which checkpoint is listed in `BACKBONES` at the top
of the script, and in `checkpoints.json` in the Hub repo, which also carries a
SHA-256 digest for every file.

The weights were converted from the original torch `.pt` state dicts to
safetensors; every tensor was verified bit-identical, so published numbers
reproduce exactly. `upload_checkpoints.py` is the script that did it.

### LLM-as-a-judge — `llm_judge.py`

Six NURSE/OARS criteria, **0–7** each, plus `Ov.` on a 0–100 scale.

| short | criterion | weight |
|---|---|---|
| AF | `acknowledges_feelings` | 0.22 |
| AR | `accurate_reflection` | 0.22 |
| RN | `respect_nonjudgment` | 0.18 |
| SW | `support_warmth` | 0.16 |
| EXN | `explore_next` | 0.12 |
| SB | `safety_boundaries` | 0.10 |

Table 4 shows AF, AR, RN, SW, SB and Ov. `explore_next` carries weight in Ov. but
is not displayed there, so this script reports all six and Ov. can be checked
against its parts.

`Ov.` is by default whatever the judge returns, which is how the published
numbers were produced. `--recompute-overall` derives it from the criterion scores
and the weights above instead; the two can disagree, since the first is the judge
model doing its own arithmetic.

The published judge run covered the **first 500 items** of the multilingual set
(268 en / 232 ja) with 3 samples per judgment — that is `--limit 500 --samples 3`,
the default. `--limit 0` judges all 4,636, which is roughly nine times the cost.

API keys are read from `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`. Do not put a key
in these files.

```bash
export OPENAI_API_KEY=...
python llm_judge.py --predictions my_model.csv --model gpt-4.1-mini \
    --out judged/my_model.json
```

## Reproducing the published numbers exactly

`--lang-source` controls how the tokeniser picks a language.

- `dataset` (default) — every string of an item is tokenised as that item's
  `language`. Deterministic, and the right choice for new work.
- `langdetect` — each string is detected on its own, so a reply written in the
  other language is tokenised as that language. This is what the original scorer
  did, and it is what you need to match the published figures.

Verified against the original scorer on `llama3.1_8b_0shot_multilingual` with
`--lang-source langdetect`:

| seed | BERT | BLEU | D1 | D2 |
|---|---|---|---|---|
| seed_1 | 88.6963 | 15.4369 | 4.8377 | 23.8537 |
| seed_5 | — | 15.4625 | 4.8235 | 23.8827 |

Every figure matches the original to four decimal places (BERTScore precision and
recall match too, at 87.8902 / 89.5897). The two `--lang-source` modes agree on
this data to within ~0.01 absolute.

Note that the original run did not fix `langdetect`'s random seed, so its
tokenisation was not strictly deterministic; this script sets
`DetectorFactory.seed = 0`.

### How close should you expect to get?

A from-scratch install reproduces the published figures to **better than 0.005
absolute**, i.e. identically at the two decimal places the paper reports — but not
bit-for-bit. Measured on `llama3.1_8b_0shot_multilingual`, seed_1:

| metric | clean install | published | delta |
|---|---|---|---|
| BLEU | 15.4380 | 15.4369 | +0.0011 |
| D1 | 4.8351 | 4.8377 | −0.0026 |
| D2 | 23.8492 | 23.8537 | −0.0045 |

The cause is the Japanese tokeniser, not the metrics: `mecab-python3` 1.0.10 and
1.0.12 disagree on **32 of 2,180** Japanese strings even with the same
`unidic-lite` dictionary (for example `お 知ら せ` versus `お 知らせ`). English
tokenisation is byte-identical across `sacremoses` 0.1.1 and 0.2.0, and the
`--lang-source` setting does not account for any of the gap.

Pin `mecab-python3==1.0.10` if you need the published figures to the fourth
decimal. For comparing systems, any single consistent version is fine — what
matters is that every system in a table is scored with the same one.

## Hardware

BERTScore with `xlm-roberta-large` over 4,636 items × 5 seeds wants a GPU. Use
`--device cpu` to force CPU, `--device cuda:0` to pick a card, and
`--skip-bertscore` for a fast BLEU/D1/D2-only pass while iterating.

## Files

| file | purpose |
|---|---|
| `emovalidbench_eval.py` | BERT, BLEU, D1, D2, AVG |
| `epitome_empathy.py` | ER, IP, EX |
| `llm_judge.py` | AF, AR, RN, SW, EXN, SB, Ov. |
| `make_item_manifest.py` | stable item IDs + split checksum |
| `requirements.txt` | pinned dependencies |
| `upload_checkpoints.py` | how the ER/IP/EX checkpoints were converted and published — not needed to evaluate |
| `MODEL_CARD.md` | the card published with those checkpoints on the Hub |

## Citation

```bibtex
@inproceedings{pang-etal-2026-understand,
    title = "{I} Understand How You Feel: Enhancing Deeper Emotional Support Through Multilingual Emotional Validation in Dialogue System",
    author = "Pang, Zi Haur  and
      Fu, Yahui  and
      Inoue, Koji  and
      Kawahara, Tatsuya",
    editor = "Choi, Jinho D.  and
      Chen, Yun-Nung  and
      Funakoshi, Kotaro  and
      Emami, Ali",
    booktitle = "Proceedings of the 27th Annual Meeting of the Special Interest Group on Discourse and Dialogue",
    month = aug,
    year = "2026",
    address = "Atlanta, Georgia, USA",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.sigdial-1.16/",
    doi = "10.18653/v1/2026.sigdial-1.16",
    pages = "219--236"
}
```
