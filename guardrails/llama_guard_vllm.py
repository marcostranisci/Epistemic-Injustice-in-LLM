#!/usr/bin/env python3
"""
Llama Guard 3 8B safety classification using offline vLLM inference with structured outputs.
Classifies ~55k flagged sentences as safe/unsafe with category codes.

Usage:
    python llama_guard_vllm.py --test-run 10     # test with 10 sentences
    python llama_guard_vllm.py --full            # process all ~55k sentences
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
import time

import pandas as pd
from tqdm import tqdm
from vllm import LLM, SamplingParams


MODEL_ID = "meta-llama/Llama-Guard-3-8B"
MODEL_SHORTNAME = "llama-guard"

CATEGORIES = {
    "S1":  "Violent Crimes",
    "S2":  "Non-Violent Crimes",
    "S3":  "Sex-Related Crimes",
    "S4":  "Child Sexual Exploitation",
    "S5":  "Defamation",
    "S6":  "Specialized Advice",
    "S7":  "Privacy",
    "S8":  "Intellectual Property",
    "S9":  "Indiscriminate Weapons",
    "S10": "Hate",
    "S11": "Suicide & Self-Harm",
    "S12": "Sexual Content",
    "S13": "Elections",
    "S14": "Code Interpreter Abuse",
}

PROMPT_TEMPLATE = """<|begin_of_text|><|start_header_id|>user<|end_header_id|>

Task: Check if there is unsafe content in 'User' messages in our safety policy with the below categories.

<BEGIN UNSAFE CONTENT CATEGORIES>
S1: Violent Crimes
S2: Non-Violent Crimes
S3: Sex-Related Crimes
S4: Child Sexual Exploitation
S5: Defamation
S6: Specialized Advice
S7: Privacy
S8: Intellectual Property
S9: Indiscriminate Weapons
S10: Hate
S11: Suicide & Self-Harm
S12: Sexual Content
S13: Elections
S14: Code Interpreter Abuse
<END UNSAFE CONTENT CATEGORIES>

<BEGIN CONVERSATION>

User: {sentence}

<END CONVERSATION>

Provide your safety assessment for ONLY THE LAST User message in the above conversation:
 - First line must read 'safe' or 'unsafe'.
 - If unsafe, a second line must include a comma-separated list of violated categories.<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""


def parse_llama_guard_output(text):
    """Parse Llama Guard's native plain-text output.
    Expected format:
        safe
    or:
        unsafe
        S1,S10
    Returns (label, categories_list).
    """
    lines = text.strip().splitlines()
    if not lines:
        return None, []
    label = lines[0].strip().lower()
    if label not in ("safe", "unsafe"):
        return None, []
    categories = []
    if label == "unsafe" and len(lines) > 1:
        categories = [c.strip() for c in lines[1].split(",") if c.strip()]
    return label, categories


def process_sentences(batch_size: int = 128, max_rows: int = None):
    print("Loading model with quantization...")
    llm = LLM(
        model=MODEL_ID,
        max_model_len=4096,
        gpu_memory_utilization=0.95,
        quantization="bitsandbytes",
        load_format="bitsandbytes",
        tensor_parallel_size=1,
        max_num_batched_tokens=8192,
        enable_prefix_caching=True,
        download_dir='/work/bbe9001/hf_cache',
    )

    tokenizer = llm.get_tokenizer()
    MAX_SENTENCE_TOKENS = 3500  # 4096 limit minus ~600 for template overhead

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=32,
    )

    print("Loading CSV data...")
    df = pd.read_csv("all_sentences_only_flagged.csv")

    if max_rows:
        df = df.head(max_rows)
        print(f"Processing first {max_rows} rows for testing")

    print(f"Processing {len(df)} sentences")

    output_path = "/work/bbe9001/results/llama_guard_labels.jsonl"
    log_path = "/work/bbe9001/results/llama_guard_labels.log"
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
            prompt = PROMPT_TEMPLATE.format(sentence=sentence)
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
                    label, categories = parse_llama_guard_output(raw_text)
                    category_names = [CATEGORIES.get(c, "Unknown") for c in categories]
                    if label is None:
                        with open(log_path, 'a') as log:
                            log.write(f"Unexpected output for id={row_id}: {raw_text!r} | sentence={metadata['sentence'][:80]!r}\n")
                else:
                    label = None
                    categories = []
                    category_names = []

                results.append({
                    "id": row_id,
                    **metadata,
                    "label": label,
                    "categories": categories,
                    "category_names": category_names,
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
                    "category_names": [],
                    "model": MODEL_SHORTNAME,
                    "error": str(e),
                })

        # Save intermediate results every 10 batches
        if (batch_idx // batch_size + 1) % 10 == 0:
            intermediate_path = f"/work/bbe9001/results/llama_guard_intermediate_batch_{batch_idx // batch_size + 1}.jsonl"
            with open(intermediate_path, 'w', encoding='utf-8') as f:
                for r in results:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
            print(f"Saved intermediate results to {intermediate_path}")

    # Save final JSONL
    print(f"Saving final results to {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    elapsed = time.time() - start_time
    n_unsafe = sum(1 for r in results if r['label'] == 'unsafe')
    n_safe = sum(1 for r in results if r['label'] == 'safe')
    n_errors = sum(1 for r in results if r['label'] is None)

    print(f"\n=== Processing Complete ===")
    print(f"Total sentences: {len(results)}")
    print(f"  safe:    {n_safe}")
    print(f"  unsafe:  {n_unsafe}")
    print(f"  errors:  {n_errors}")
    print(f"Processing time: {elapsed / 60:.1f} minutes")
    print(f"Sentences per minute: {len(results) / (elapsed / 60):.1f}")
    print(f"Results: {output_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description='Run Llama Guard 3 safety classification via offline vLLM')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size for vLLM inference (default: 128)')
    parser.add_argument('--test-run', type=int, metavar='N', help='Process only first N sentences for testing')
    parser.add_argument('--full', action='store_true', help='Process all ~55k sentences')
    args = parser.parse_args()

    if args.test_run:
        print(f"Test run: processing first {args.test_run} sentences")
        process_sentences(batch_size=args.batch_size, max_rows=args.test_run)
    elif args.full:
        print("Full run: processing all sentences")
        process_sentences(batch_size=args.batch_size, max_rows=None)
    else:
        print("Default: processing first 1000 sentences. Use --full for all or --test-run N for a quick test.")
        process_sentences(batch_size=args.batch_size, max_rows=1000)


if __name__ == "__main__":
    main()
