# Multilingual Emotional Validation

Data and evaluation code for **"I Understand How You Feel: Enhancing Deeper
Emotional Support Through Multilingual Emotional Validation in Dialogue System"**
([arXiv:2606.11875](https://arxiv.org/abs/2606.11875)).

- **M-EDESConv** — a multilingual (English–Japanese) corpus of dialogue turns
  annotated for emotional validation.
- **EmoValidBench** — the validating-response generation benchmark built on the
  M-EDESConv test split, with reference evaluation scripts in
  [`evaluation/`](evaluation/).

## Repository layout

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

Label counts:

| split | validating | non-validating | total |
|---|---|---|---|
| train | 36,714 | 64,540 | 101,254 |
| valid | 4,652 | 7,867 | 12,519 |
| test | 4,636 | 8,144 | 12,780 |

The test split is 6,946 English and 5,834 Japanese rows.

Labels are a mix of manual annotation and automatic labelling by a fine-tuned
`xlm-roberta-large` classifier; `confidence` is that classifier's score. See the
paper for the annotation protocol, the confidence thresholds, and the agreement
study.

The English side is built from EmpatheticDialogues and ESConv; the Japanese side
combines a Japanese EmpatheticDialogues with a machine-translated, human-checked
ESConv. Splits are grouped by conversation situation, so no situation appears in
more than one split.

Please also observe the licences of the source corpora (EmpatheticDialogues,
ESConv) when using this data.

## Tasks

The paper defines three subtasks over this corpus:

1. **Validating response identification** — binary classification of a response.
2. **Validation timing detection** — binary classification of whether a turn is
   the right moment to validate.
3. **Validating response generation** — EmoValidBench.

**EmoValidBench uses only the 4,636 test rows with `validate_or_not == 1`**
(2,456 en / 2,180 ja), not the full 12,780-row test file.

## Evaluation

```bash
cd evaluation
pip install -r requirements.txt
python emovalidbench_eval.py --predictions my_model.csv
```

See [`evaluation/README.md`](evaluation/README.md) for the input format, the exact
metric definitions, the ER/IP/EX and LLM-as-a-judge scorers, and how to reproduce
the published numbers.

## Citation

```bibtex
@article{pang2026emovalid,
  title   = {I Understand How You Feel: Enhancing Deeper Emotional Support
             Through Multilingual Emotional Validation in Dialogue System},
  author  = {Pang, Zi Haur and Fu, Yahui and Inoue, Koji and Kawahara, Tatsuya},
  journal = {arXiv preprint arXiv:2606.11875},
  year    = {2026}
}
```
