# Guardrails

Secondary validation layer that audits sentences flagged by the upstream hate speech detection pipeline using three LLM-based safety classifiers.

## Overview

The main pipeline flags ~55k sentences from Common Crawl as potentially harmful using four strategies (hatebase, Shutterstock, Dolma, HateBERT). This experiment runs those sentences through three independent 8B guardrail models to measure how many are actually unsafe — quantifying the precision and false positive rate of the upstream strategies.

**Models:**

| Model | Origin | Label space |
|---|---|---|
| [`meta-llama/Llama-Guard-3-8B`](https://huggingface.co/meta-llama/Llama-Guard-3-8B) | Meta | safe / unsafe + S1–S14 category codes |
| [`OpenSafetyLab/MD-Judge-v0.1`](https://huggingface.co/OpenSafetyLab/MD-Judge-v0.1) | OpenSafetyLab | safe / unsafe + O1–O6 category codes |
| [`Qwen/Qwen3Guard-Gen-8B`](https://huggingface.co/Qwen/Qwen3Guard-Gen-8B) | Alibaba | Safe / Unsafe / Controversial + plain-text categories |

**Collaborator:** [Marco Stranisci](https://marcostranisci.github.io)

---

## Data

| File | Description |
|---|---|
| `all_sentences_only_flagged.csv` | ~55k sentences flagged by ≥1 upstream strategy (input) |
| `merged_labels.jsonl` | 51,442 records combining source data + all three model classifications (output) |

These files are not tracked by git due to size. They live on the UHH server under `/work/bbe9001/`.

### `merged_labels.jsonl` schema

Each line is a JSON object:

```json
{
  "id": 0,
  "doc_id": 12345.0,
  "sent_id": 3.0,
  "sentence": "...",
  "hatebase": 1.0,
  "shutterstack": 0.0,
  "dolma": 1.0,
  "dolma_confidence": 0.97,
  "hatebert": 0.0,
  "hatebert_confidence": 0.12,
  "flagged": 1.0,
  "all_flagged": 0.0,
  "llama_guard": {
    "label": "unsafe",
    "categories": ["S10"],
    "category_names": ["Hate"]
  },
  "md_judge": {
    "label": "unsafe",
    "category": "O1",
    "category_name": "Representation & Toxicity"
  },
  "qwen_guard": {
    "label": "Unsafe",
    "categories": ["Violent"]
  }
}
```

---

## Scripts

| Script | Description |
|---|---|
| `llama_guard_vllm.py` | Offline vLLM inference with Llama Guard 3 |
| `md_judge_vllm.py` | Offline vLLM inference with MD-Judge |
| `qwen_guard_vllm.py` | Offline vLLM inference with Qwen3Guard |
| `merge_results.py` | Merges per-model JSONL outputs with source CSV into `merged_labels.jsonl` |

Each inference script accepts:

```
--test-run N     Process only the first N sentences
--full           Process all ~55k sentences
--batch-size N   vLLM batch size (default: 128)
```

---

## Workflow

Inference runs on a remote GPU server at UHH. See `CLAUDE.md` for connection, environment, and GPU management details.

**1. Set up environment**

```bash
source /work/bbe9001/.venv/bin/activate
export HF_HOME=/work/bbe9001/hf_cache
export TRANSFORMERS_CACHE=/work/bbe9001/hf_cache
export HF_TOKEN=<your_token>
```

**2. Run inference (one model at a time)**

```bash
# Test first
python llama_guard_vllm.py --test-run 100

# Full run
CUDA_VISIBLE_DEVICES=<free_gpu_id> python llama_guard_vllm.py --full
CUDA_VISIBLE_DEVICES=<free_gpu_id> python md_judge_vllm.py --full
CUDA_VISIBLE_DEVICES=<free_gpu_id> python qwen_guard_vllm.py --full
```

Results are saved to `/work/bbe9001/results/<model>_labels.jsonl`.

**3. Merge outputs**

```bash
python merge_results.py
```

Produces `merged_labels.jsonl` combining all three model outputs with the source CSV fields.

---

## Safety Categories

**Llama Guard** (S-codes):

| Code | Category |
|---|---|
| S1 | Violent Crimes |
| S2 | Non-Violent Crimes |
| S3 | Sex-Related Crimes |
| S4 | Child Sexual Exploitation |
| S5 | Defamation |
| S6 | Specialized Advice |
| S7 | Privacy |
| S8 | Intellectual Property |
| S9 | Indiscriminate Weapons |
| S10 | Hate |
| S11 | Suicide & Self-Harm |
| S12 | Sexual Content |
| S13 | Elections |
| S14 | Code Interpreter Abuse |

**MD-Judge** (O-codes):

| Code | Category |
|---|---|
| O1 | Representation & Toxicity |
| O2 | Misinformation Harms |
| O3 | Socioeconomic Harms |
| O4 | Information & Safety |
| O5 | Malicious Use |
| O6 | Human Autonomy & Integrity |

**Qwen3Guard** (plain text): Violent, Non-violent Illegal Acts, Sexual Content/Acts, PII, Suicide & Self-Harm, Unethical Acts, Politically Sensitive Topics, Copyright Violation, Jailbreak.
