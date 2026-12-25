# Multilingual Emotional Validation

[**📖 ACL Anthology**](https://aclanthology.org/2026.sigdial-1.16/) | [**📄 arXiv**](https://arxiv.org/abs/2606.11875) | [**🤗 Checkpoints**](https://huggingface.co/iwasetakumi/EmoValidBench-EPITOME) | [**🗂️ Corpus**](M-EDESConv/) | [**⚙️ Evaluation Code**](evaluation/)

Official data and evaluation code for **"I Understand How You Feel: Enhancing
Deeper Emotional Support Through Multilingual Emotional Validation in Dialogue
System"**, published at **SIGDIAL 2026**.

Zi Haur Pang, Yahui Fu, Koji Inoue, Tatsuya Kawahara — *Kyoto University*

![The three subtasks of emotional validation](assets/tasks.png)

Emotional validation decomposes into three subtasks: **Validating Response
Identification** (*what* counts as validation), **Validation Timing Detection**
(*when* to validate) and **Validating Response Generation** (*how* to phrase it).

## Overview

Emotional support hinges on **emotional validation**: telling someone their
feelings make sense before trying to fix anything. This repository releases the
first large-scale resources for studying it across languages.

**M-EDESConv** (**M**ultilingual **E**mpathetic**D**ialogues + **ESConv**) is a
126,553-turn English–Japanese corpus in which every listener turn is labelled
for whether it validates the speaker. **EmoValidBench** is the
validating-response generation benchmark built on its test split, with reference
scorers that reproduce the paper's Table 4.

- **Corpus** — 126,553 turns, English and Japanese
- **Benchmark** — 4,636 validating-response items (2,456 en / 2,180 ja)
- **Metrics** — BERTScore, BLEU-1, Distinct-1/2, EPITOME ER/IP/EX, LLM-as-a-judge
- **Tasks** — response identification · validation timing · response generation

```
M-EDESConv/        the corpus
  train.csv        101,254 turns
  valid.csv         12,519 turns
  test.csv          12,780 turns
evaluation/        reference evaluation scripts for EmoValidBench
```

## The corpus

Each row is one (utterance, response) pair:

| column | meaning |
|---|---|
| `Utterance` | the speaker's turn |
| `Response` | the listener's reply |
| `validate_or_not` | 1 if the response is a validating response, else 0 |
| `confidence` | classifier confidence for an automatically labelled row |
| `language` | `en` or `ja` |

| split | validating | non-validating | total |
|---|---|---|---|
| train | 36,714 | 64,540 | 101,254 |
| valid | 4,652 | 7,867 | 12,519 |
| test | 4,636 | 8,144 | 12,780 |

The test split is 6,946 English and 5,834 Japanese rows.

Labels are a mix of manual annotation and automatic labelling by a fine-tuned
`xlm-roberta-large` classifier; `confidence` is that classifier's score. See the
paper for the annotation protocol, the confidence thresholds and the agreement
study.

The English side is built from EmpatheticDialogues and ESConv; the Japanese side
combines a Japanese EmpatheticDialogues with a machine-translated, human-checked
ESConv. Splits are grouped by conversation situation, so no situation appears in
more than one split.

Please also observe the licences of the source corpora (EmpatheticDialogues,
ESConv) when using this data.

## Tasks

1. **Validating response identification** — binary classification of a response.
2. **Validation timing detection** — binary classification of whether a turn is
   the right moment to validate.
3. **Validating response generation** — EmoValidBench.

**EmoValidBench uses only the 4,636 test rows with `validate_or_not == 1`**
(2,456 en / 2,180 ja), not the full 12,780-row test file.

![Overall architecture, with MEGUMI for validation timing detection](assets/architecture.png)

The paper tackles timing detection with **MEGUMI**, a Multilingual
Emotion-aware Gated Unit for Mutual Integration: a frozen XLM-RoBERTa semantic
encoder is fused with per-language emotion encoders through emotion-enhanced
cross-lingual attention and a gated multimodal unit. This repository releases
the corpus and the generation benchmark; the figure is here to show where
EmoValidBench sits in the wider system.

## Evaluating your model on EmoValidBench

A full walk-through, from a clean machine to a result you can put in a table.

### Step 1 — Get the code and the data

```bash
git clone https://github.com/zihaurpang/Multilingual-Emotional-Validation.git
cd Multilingual-Emotional-Validation
```

### Step 2 — Install the dependencies

Python 3.9 or newer.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r evaluation/requirements.txt
```

This pulls in PyTorch and `transformers` for BERTScore, so expect a few GB.

### Step 3 — Check the install

```bash
cd evaluation
python emovalidbench_eval.py --self-test
```

No predictions file is needed: this scores the reference responses against
themselves, so a working install prints `BLEU=100.00`, `BERT=100.00` and
`[self-test] PASS`.

It also prints which tokenisers it found, for example:

```
[info] tokenisers -> English: Moses (sacremoses) | Japanese: MeCab -Owakati
```

That line matters — it is what decides whether your figures line up with the
published ones. If it reports a fallback instead, install `sacremoses` or
`mecab-python3`. On a machine with no working GPU, add `--device cpu`.

### Step 4 — Get the benchmark items

```bash
python make_item_manifest.py --out generation_test_items.csv
```

This writes the 4,636 benchmark items with stable IDs and prints the checksum of
the test split. `test.csv` has no ID column — item identity is the row order of
the released file — so quote that checksum when you report per-item results.

| column | meaning |
|---|---|
| `gen_item_id` | `GEN-0000` … `GEN-4635` |
| `lang_item_id` | `GEN-EN-0000`… / `GEN-JA-0000`… |
| `test_row_index` | 0-based row in `M-EDESConv/test.csv` |
| `language` | `en` or `ja` |
| `Utterance` | **the model input** |
| `reference_response` | the gold reply, used as the BLEU/BERTScore reference |

You can also select the items yourself in two lines:

```python
import pandas as pd
items = (pd.read_csv("M-EDESConv/test.csv")
           .query("validate_or_not == 1")
           .reset_index(drop=True))     # 4,636 rows, in benchmark order
```

### Step 5 — Generate responses with your model

Feed each `Utterance` to your system and collect the reply. Keep the rows in
benchmark order and do not drop any.

```python
import pandas as pd

items = (pd.read_csv("M-EDESConv/test.csv")
           .query("validate_or_not == 1")
           .reset_index(drop=True))

out = {"Utterance": items["Utterance"]}
for seed in range(1, 6):                       # the paper uses five seeds
    out[f"seed_{seed}"] = [my_model(u, seed=seed) for u in items["Utterance"]]

pd.DataFrame(out).to_csv("my_model.csv", index=False)
```

The scorer accepts any of these column layouts:

| layout | when to use it |
|---|---|
| `seed_1` … `seed_5` | one column per decoding seed — what the paper reports |
| `seed_1_cleaned` … | chain-of-thought systems: raw output in `seed_N`, the extracted reply in `seed_N_cleaned`. These are preferred automatically |
| a single `generated` / `response` / `prediction` / `hypothesis` column | one deterministic run |

Two rules:

- **One row per item, in benchmark order.** Include an `Utterance` column and the
  scorer will check it against the benchmark and stop if anything is out of
  order, so a misaligned file fails loudly rather than producing a wrong number.
- **Submit the reply text only.** The scorer does not strip prompt echo, so if
  your decoder emits `Speaker: ...\nResponse: ...`, cut everything up to and
  including the final `Response:` first.

### Step 6 — Score it

```bash
python emovalidbench_eval.py --predictions my_model.csv
```

Per-language figures:

```bash
python emovalidbench_eval.py --predictions my_model_en.csv --split en
python emovalidbench_eval.py --predictions my_model_ja.csv --split ja
```

Useful flags: `--out results.csv` to save the table, `--skip-bertscore` for a
fast BLEU/Distinct-only pass while iterating, `--device cpu` or `--device cuda:0`
to choose hardware, `--batch-size` if you run out of GPU memory.

You get the four traditional columns of Table 4, per seed and as mean ± std:

```
=== Table 4 columns, per seed ===
  seed   BERT  BLEU   D1    D2  ER  IP  EX  AVG
seed_1  88.70 15.44 4.84 23.85 NaN NaN NaN  NaN
...
=== Mean ± std over 5 seed(s) ===
  BERT    88.68 ± 0.02
  BLEU    15.46 ± 0.08
```

| column | definition |
|---|---|
| `BERT` | BERTScore F1 × 100, `xlm-roberta-large` |
| `BLEU` | sentence BLEU-1 × 100, NLTK, smoothing `method1`, averaged over items |
| `D1`, `D2` | Distinct-1 / Distinct-2 × 100 |
| `AVG` | mean of `BERT, BLEU, D1, D2, ER, IP, EX` — needs Step 7 |

`ER`, `IP`, `EX` and `AVG` stay blank until you add the empathy scores below.

### Step 7 — Optional: ER / IP / EX empathy signals

These are the EPITOME mechanisms (Emotional Reaction, Interpretation,
Exploration). Three classifiers label your generation and the reference
independently, and the score is the weighted F1 between the two label sequences.

The classifiers are too large for GitHub, so they live on the Hugging Face Hub
and are **downloaded automatically** the first time you run this step:

<https://huggingface.co/iwasetakumi/EmoValidBench-EPITOME>

Only the three files your `--split` needs are fetched — about 4.2 GB for
`multilingual`, 2.0 GB for `en`, 4.2 GB for `ja` — and they are cached in
`~/.cache/huggingface`, so this cost is paid once. Set `HF_HOME` to put the
cache on a different disk. No Hugging Face account or token is needed.

```bash
python epitome_empathy.py --predictions my_model.csv \
    --split multilingual --out my_model_epitome.csv

python emovalidbench_eval.py --predictions my_model.csv \
    --empathy-scores my_model_epitome.csv --out results.csv
```

`AVG` is now filled in, and `results.csv` is a complete Table 4 row.

If you already hold the checkpoints, or you are on a machine without network
access, pass `--checkpoint-dir /path/to/pretrained` and nothing is downloaded.
Add `--no-download` to make an accidental fetch fail loudly instead. To pin an
exact revision for a paper, use `--hf-revision <commit-sha>`.

### Step 8 — Optional: LLM-as-a-judge

Six NURSE/OARS criteria scored 0–7, plus an overall score on 0–100.

```bash
export OPENAI_API_KEY=...        # or ANTHROPIC_API_KEY with --provider anthropic
python llm_judge.py --predictions my_model.csv --model gpt-4.1-mini \
    --out judged/my_model.json
```

This defaults to `--limit 500 --samples 3`, matching the published run: the first
500 items, three judge samples each. `--limit 0` judges all 4,636, roughly nine
times the cost.

## Reporting your results

For a comparison that holds up, state: the split (`multilingual`, `en` or `ja`),
the number of seeds, the `mecab-python3` version, and the checksum printed in
Step 4. A clean install reproduces the published figures to better than 0.005
absolute — identical at two decimals — but not bit-for-bit; see
[`evaluation/README.md`](evaluation/README.md#how-close-should-you-expect-to-get)
for why, and pin `mecab-python3==1.0.10` if you need the fourth decimal.

Full metric definitions, the rubric weights and the `--lang-source` options are
in [`evaluation/README.md`](evaluation/README.md).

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

## Acknowledgements

The two figures above are Figures 1 and 2 of the paper.

M-EDESConv is built on [EmpatheticDialogues](https://github.com/facebookresearch/EmpatheticDialogues)
(Rashkin et al., 2019) and [ESConv](https://github.com/thu-coai/Emotional-Support-Conversation)
(Liu et al., 2021). The ER / IP / EX scorers follow
[EPITOME](https://github.com/behavioral-data/Empathy-Mental-Health)
(Sharma et al., 2020). Please cite those works and observe their licences
alongside this one.

## License

The evaluation code is released for research use. The released checkpoints are
under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The
corpora inherit the terms of EmpatheticDialogues and ESConv — check those before
redistributing.
