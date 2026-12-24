---
license: cc-by-nc-4.0
language:
  - en
  - ja
  - multilingual
library_name: pytorch
pipeline_tag: text-classification
tags:
  - empathy
  - emotional-validation
  - emotional-support
  - dialogue
  - epitome
  - evaluation
base_model:
  - FacebookAI/xlm-roberta-base
  - FacebookAI/xlm-roberta-large
  - FacebookAI/roberta-base
  - studio-ousia/luke-base
  - studio-ousia/luke-japanese-base
  - studio-ousia/luke-japanese-large
---

# EmoValidBench — EPITOME ER / IP / EX classifiers

Nine binary classifiers that detect the three EPITOME empathy communication
mechanisms (Sharma et al., 2020) in English, Japanese and multilingual
settings:

| Code | Mechanism          | What it detects                                              |
|------|--------------------|--------------------------------------------------------------|
| ER   | Emotional Reaction | Expressing warmth, compassion or concern for the speaker      |
| IP   | Interpretation     | Communicating an understanding of the speaker's feelings      |
| EX   | Exploration        | Probing gently into what the speaker has not yet said         |

They produce the **ER, IP and EX columns of Table 4** in:

> Zi Haur Pang, Yahui Fu, Koji Inoue, Tatsuya Kawahara. *I Understand How You
> Feel: Enhancing Deeper Emotional Support Through Multilingual Emotional
> Validation in Dialogue System.* SIGDIAL 2026, pages 219–236.

These weights exist so that others can reproduce and compare against that
table. The evaluation code that uses them lives at
**https://github.com/zihaurpang/Multilingual-Emotional-Validation**.

## Quick start

You do not need to download anything by hand. `epitome_empathy.py` in the
GitHub repository fetches the three files your split needs on first use:

```bash
git clone https://github.com/zihaurpang/Multilingual-Emotional-Validation.git
cd Multilingual-Emotional-Validation/evaluation
pip install -r requirements.txt

python epitome_empathy.py \
    --predictions my_model.csv \
    --test-csv ../M-EDESConv/test.csv \
    --split multilingual \
    --out my_model_epitome.csv
```

Downloads are cached under `~/.cache/huggingface`; set `HF_HOME` to move the
cache. To pin a revision, pass `--hf-revision <commit>`.

### Loading a single classifier yourself

Each file is a plain `state_dict` for a CLS-pooled encoder with a two-layer
classification head. The architecture is ~25 lines:

```python
import torch, torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

class EmpathyHead(nn.Module):
    def __init__(self, size, num_labels=2, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.dense = nn.Linear(size, size)
        self.out_proj = nn.Linear(size, num_labels)
    def forward(self, x):
        x = torch.relu(self.dense(self.dropout(x)))
        return self.out_proj(self.dropout(x))

class EmpathyEncoder(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base)
        self.empathy_regression = EmpathyHead(self.encoder.config.hidden_size)
    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.empathy_regression(out.last_hidden_state[:, 0, :])

BACKBONE = "FacebookAI/xlm-roberta-base"
SUBDIR = "emotional-reactions-reddit_3.3B_xlm-roberta-base_multi"

path = hf_hub_download("iwasetakumi/EmoValidBench-EPITOME",
                       f"{SUBDIR}/model.safetensors")
model = EmpathyEncoder(BACKBONE)
model.load_state_dict(load_file(path))
model.eval()

tok = AutoTokenizer.from_pretrained(BACKBONE)
batch = tok(["That sounds really exhausting, and it makes sense you feel that way."],
            return_tensors="pt", truncation=True, max_length=64,
            padding="max_length")
print(model(**batch).argmax(-1))   # tensor([1]) -> mechanism present
```

Label space is `{0: absent, 1: present}`. The benchmark scores with
`max_length=64`; longer inputs are fine but will not match published numbers.

## The nine checkpoints

Pick the row matching your `--split`. File paths are relative to the repo root.

### `--split multilingual` (≈4.2 GB)

| Mech | Backbone | Folder |
|------|----------|--------|
| ER | `FacebookAI/xlm-roberta-base`  | `emotional-reactions-reddit_3.3B_xlm-roberta-base_multi` |
| IP | `FacebookAI/xlm-roberta-large` | `interpretations-reddit_3.3B_xlm-roberta-large_multi` |
| EX | `FacebookAI/xlm-roberta-base`  | `explorations-reddit_3.3B_xlm-roberta-base_multi` |

### `--split en` (≈2.0 GB)

| Mech | Backbone | Folder |
|------|----------|--------|
| ER | `roberta-base`             | `emotion_react_roberta-base_en` |
| IP | `studio-ousia/luke-base`   | `interpretations_studio-ousia_luke-base_en` |
| EX | `roberta-base`             | `explorations_roberta-base_en` |

### `--split ja` (≈4.2 GB)

| Mech | Backbone | Folder |
|------|----------|--------|
| ER | `studio-ousia/luke-japanese-base`  | `emotional-reactions-reddit_ja_3.3B_luke-japanese-base_ja` |
| IP | `studio-ousia/luke-japanese-base`  | `interpretations-reddit_ja_3.3B_luke-japanese-base_ja` |
| EX | `studio-ousia/luke-japanese-large` | `explorations-reddit_ja_3.3B_luke-japanese-large_ja` |

`checkpoints.json` holds the same mapping in machine-readable form, with a
SHA-256 digest, byte size and parameter count for every file. `SHA256SUMS.txt`
lets you verify a download with `sha256sum -c`.

## What the reported score actually means

This is the single most common misreading, so it is worth stating plainly.

Each classifier labels the **generated** response and the **human reference**
response independently. The number reported in Table 4 is the **weighted F1
between those two label sequences** — how well a system reproduces the empathy
signals of the reference.

It is **agreement with a reference, not accuracy against a gold empathy
annotation.** A system that is more empathetic than the reference scores lower,
not higher. (An earlier internal column name, `_acc`, suggested otherwise; it
was never accuracy.)

## Training

Each classifier was fine-tuned from its backbone with a 2-way head on EPITOME
mechanism labels. The English models use the original EPITOME annotations; the
Japanese and multilingual models use labels distilled onto translated and
Japanese-native data. Settings were identical across all nine runs:

| Setting | Value |
|---|---|
| Learning rate | 2e-5 |
| Batch size | 32 |
| Dropout | 0.1 |
| Max sequence length (training) | 512 |
| Warmup steps | 0 |
| Early stopping patience | 3 |
| Seed | 12 |
| Epochs | 7 (multilingual, ja) · 4–5 (en) |
| Train / valid / test | 2,313 / 154 / 617 (multilingual IP: 4,626 / 308 / 1,234) |

The verbatim training log for each run is shipped alongside its weights as
`training_log.txt`, including the per-epoch loss and validation curves.

## Format

`model.safetensors`, fp32, converted from the original `torch` `.pt` state
dicts. Every tensor was checked to be **bit-identical** after conversion, so
numbers reproduce exactly; the conversion and its check are in
[`upload_checkpoints.py`](https://github.com/zihaurpang/Multilingual-Emotional-Validation/blob/main/evaluation/upload_checkpoints.py).
State dict keys are `encoder.*` (the backbone) and `empathy_regression.*` (the
head).

## Limitations and intended use

- **Research evaluation only.** These are benchmark instruments, not clinical,
  diagnostic or safety tools, and they must not be used to assess the empathy of
  real people or to screen real conversations.
- **Trained on small data** — roughly 2.3k examples per mechanism. They are
  noisy per-utterance; they are meaningful in aggregate over a test set.
- **Domain.** EPITOME labels originate in Reddit mental-health support threads.
  Behaviour on other registers (clinical, task-oriented, spoken) is untested.
- **Japanese and multilingual labels are model-distilled**, not human-annotated,
  and inherit whatever biases the labelling model had.
- The scores are only comparable to published numbers under the benchmark's own
  settings: `max_length=64`, the M-EDESConv test split, and reference responses
  from that split.

## License and attribution

Released under **CC BY-NC 4.0** (attribution, non-commercial).

These weights are derived from the EPITOME framework and its annotation scheme:

> Ashish Sharma, Adam S. Miner, David C. Atkins, Tim Althoff. *A Computational
> Approach to Understanding Empathy Expressed in Text-Based Mental Health
> Support.* EMNLP 2020.

Backbone models keep their own licenses (XLM-R and RoBERTa: MIT; LUKE:
Apache 2.0). If you use the EPITOME data or method, please cite Sharma et al.
as well as the paper below.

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
