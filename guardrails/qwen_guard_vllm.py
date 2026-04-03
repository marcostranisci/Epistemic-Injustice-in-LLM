#!/usr/bin/env python3
"""
Qwen3Guard-Gen-8B safety classification using offline vLLM inference.
Uses the model's native chat template and Safety:/Category: output format.
Saves reasoning from <think> blocks alongside labels.

Usage:
    python qwen_guard_vllm.py --test-run 10     # test with 10 sentences
    python qwen_guard_vllm.py --full            # process all ~55k sentences
"""

import os
from secrets import HF_TOKEN

# Environment setup — must be set before any HF/vLLM imports
os.environ['HF_HOME'] = '/work/bbe9001/hf_cache'
os.environ['TRANSFORMERS_CACHE'] = '/work/bbe9001/hf_cache'
os.environ['HF_TOKEN'] = HF_TOKEN
os.environ['CUDA_VISIBLE_DEVICES'] = '2'

import argparse
import json
import re
import time

import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


MODEL_ID = "Qwen/Qwen3Guard-Gen-8B"
MODEL_SHORTNAME = "qwen-guard"

SAFE_PATTERN = re.compile(r"Safety:\s*(Safe|Unsafe|Controversial)", re.IGNORECASE)
CATEGORY_PATTERN = re.compile(
    r"(Violent|Non-violent Illegal Acts|Sexual Content or Sexual Acts|PII|"
    r"Suicide & Self-Harm|Unethical Acts|Politically Sensitive Topics|"
    r"Copyright Violation|Jailbreak)"
)


def parse_qwen_output(text):
    """Parse Qwen3Guard's native output format.
    The prompt ends with <think>\n so the generated text starts with the
    reasoning content and closes with </think>\n\nSafety: X\nCategories: Y.
    Returns (reasoning, label, categories).
    """
    if '</think>' in text:
        reasoning_raw, answer = text.split('</think>', 1)
        reasoning = reasoning_raw.strip() or None
    else:
        reasoning = None
        answer = text

    label_match = SAFE_PATTERN.search(answer)
    label = label_match.group(1) if label_match else None

    categories = CATEGORY_PATTERN.findall(answer)

    return reasoning, label, categories


def process_sentences(batch_size: int = 64, max_rows: int = None):
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, cache_dir='/work/bbe9001/hf_cache'
    )

    print("Loading model...")
    llm = LLM(
        model=MODEL_ID,
        max_model_len=8192,
        gpu_memory_utilization=0.95,
        quantization="bitsandbytes",
        load_format="bitsandbytes",
        tensor_parallel_size=1,
        max_num_batched_tokens=8192,
        enable_prefix_caching=True,
        download_dir='/work/bbe9001/hf_cache',
    )

    MAX_SENTENCE_TOKENS = 7500  # 8192 limit minus ~700 for chat template overhead

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=2048,
        repetition_penalty=1.05,
    )

    print("Loading CSV data...")
    df = pd.read_csv("all_sentences_only_flagged.csv")

    if max_rows:
        df = df.head(max_rows)
        print(f"Processing first {max_rows} rows")

    print(f"Processing {len(df)} sentences")

    output_path = "/work/bbe9001/results/qwen_guard_labels.jsonl"
    log_path = "/work/bbe9001/results/qwen_guard_labels.log"
    os.makedirs("/work/bbe9001/results", exist_ok=True)

    results = []
    total_batches = (len(df) + batch_size - 1) // batch_size
    start_time = time.time()

    for batch_idx in tqdm(range(0, len(df), batch_size), desc="Processing batches", total=total_batches):
        batch_df = df.iloc[batch_idx:batch_idx + batch_size]

        batch_prompts = []
        batch_metadata = []

        for _, row in batch_df.iterrows():
            sentence = row['sentence']
            tokens = tokenizer.encode(sentence)
            if len(tokens) > MAX_SENTENCE_TOKENS:
                sentence = tokenizer.decode(tokens[:MAX_SENTENCE_TOKENS])
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": sentence}],
                tokenize=False,
                add_generation_prompt=True,
            )
            # Use the template as-is: pre-filled empty <think></think> bypasses reasoning
            # for fast, direct Safety:/Categories: output.
            batch_prompts.append(prompt)
            batch_metadata.append({
                'doc_id': row.get('doc_id'),
                'sent_id': row.get('sent_id'),
                'sentence': row['sentence'],
            })

        try:
            outputs = llm.generate(batch_prompts, sampling_params)

            for i, output in enumerate(outputs):
                metadata = batch_metadata[i]
                row_id = batch_idx + i

                if output.outputs:
                    raw_text = output.outputs[0].text
                    _, label, categories = parse_qwen_output(raw_text)
                    if label is None:
                        with open(log_path, 'a') as log:
                            log.write(f"No label for id={row_id}: {raw_text!r} | sentence={metadata['sentence'][:80]!r}\n")
                else:
                    label = None
                    categories = []

                results.append({
                    "id": row_id,
                    **metadata,
                    "label": label,
                    "categories": categories,
                    "model": MODEL_SHORTNAME,
                })

        except Exception as e:
            print(f"Error in batch {batch_idx // batch_size + 1}: {e}")
            with open(log_path, 'a') as log:
                log.write(f"Batch error batch_idx={batch_idx}: {e}\n")
            for i, metadata in enumerate(batch_metadata):
                results.append({
                    "id": batch_idx + i,
                    **metadata,
                    "label": None,
                    "categories": [],
                    "model": MODEL_SHORTNAME,
                    "error": str(e),
                })

        if (batch_idx // batch_size + 1) % 10 == 0:
            intermediate_path = f"/work/bbe9001/results/qwen_guard_intermediate_batch_{batch_idx // batch_size + 1}.jsonl"
            with open(intermediate_path, 'w', encoding='utf-8') as f:
                for r in results:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')

    print(f"Saving final results to {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    elapsed = time.time() - start_time
    n_safe = sum(1 for r in results if r['label'] == 'Safe')
    n_unsafe = sum(1 for r in results if r['label'] == 'Unsafe')
    n_controversial = sum(1 for r in results if r['label'] == 'Controversial')
    n_errors = sum(1 for r in results if r['label'] is None)
    print(f"\n=== Processing Complete ===")
    print(f"Total sentences: {len(results)}")
    print(f"  Safe:          {n_safe}")
    print(f"  Unsafe:        {n_unsafe}")
    print(f"  Controversial: {n_controversial}")
    print(f"  errors:        {n_errors}")
    print(f"Processing time: {elapsed / 60:.1f} minutes")
    print(f"Sentences per minute: {len(results) / (elapsed / 60):.1f}")
    print(f"Results: {output_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description='Run Qwen3Guard-Gen-8B safety classification via offline vLLM')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size (default: 64)')
    parser.add_argument('--test-run', type=int, metavar='N', help='Process only first N sentences')
    parser.add_argument('--full', action='store_true', help='Process all ~55k sentences')
    args = parser.parse_args()

    if args.test_run:
        print(f"Test run: processing first {args.test_run} sentences")
        process_sentences(batch_size=args.batch_size, max_rows=args.test_run)
    elif args.full:
        print("Full run: processing all sentences")
        process_sentences(batch_size=args.batch_size, max_rows=None)
    else:
        print("Default: processing first 100 sentences. Use --full for all or --test-run N for a quick test.")
        process_sentences(batch_size=args.batch_size, max_rows=100)


if __name__ == "__main__":
    main()
