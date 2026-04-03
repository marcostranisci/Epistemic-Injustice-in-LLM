#!/usr/bin/env python3
"""Merge guardrail model outputs with original sentence data into a single JSONL."""

import argparse
import csv
import json

CSV_PATH = "/home/bbe9001/epistemic/all_sentences_only_flagged.csv"
RESULTS_DIR = "/work/bbe9001/results"
OUTPUT_PATH = "/work/bbe9001/results/merged_labels.jsonl"

MODELS = ["llama_guard", "md_judge", "qwen_guard"]


def load_csv(path):
    rows = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            rows[i] = {
                "doc_id": float(row["doc_id"]) if row["doc_id"] else None,
                "sent_id": float(row["sent_id"]) if row["sent_id"] else None,
                "sentence": row["sentence"],
                "hatebase": float(row["hatebase"]) if row["hatebase"] else None,
                "shutterstack": float(row["shutterstack"]) if row["shutterstack"] else None,
                "dolma": float(row["dolma"]) if row["dolma"] else None,
                "dolma_confidence": float(row["dolma_confidence"]) if row["dolma_confidence"] else None,
                "hatebert": float(row["hatebert"]) if row["hatebert"] else None,
                "hatebert_confidence": float(row["hatebert_confidence"]) if row["hatebert_confidence"] else None,
                "flagged": float(row["flagged"]) if row["flagged"] else None,
                "all_flagged": float(row["all_flagged"]) if row["all_flagged"] else None,
            }
    return rows


def load_model(model):
    path = f"{RESULTS_DIR}/{model}_labels.jsonl"
    data = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            sid = d["id"]
            if model == "llama_guard":
                data[sid] = {
                    "label": d.get("label"),
                    "categories": d.get("categories", []),
                    "category_names": d.get("category_names", []),
                }
            elif model == "md_judge":
                data[sid] = {
                    "label": d.get("label"),
                    "category": d.get("category"),
                    "category_name": d.get("category_name"),
                }
            elif model == "qwen_guard":
                data[sid] = {
                    "label": d.get("label"),
                    "categories": d.get("categories", []),
                }
    return data


def main():
    parser = argparse.ArgumentParser(description="Merge guardrail results with source data")
    parser.add_argument("--output", default=OUTPUT_PATH, help="Output JSONL path")
    args = parser.parse_args()

    print("Loading CSV...")
    csv_data = load_csv(CSV_PATH)

    print("Loading model outputs...")
    model_data = {m: load_model(m) for m in MODELS}

    print(f"Merging {len(csv_data)} records...")
    with open(args.output, "w", encoding="utf-8") as out:
        for sid in range(len(csv_data)):
            record = {"id": sid, **csv_data[sid]}
            for model in MODELS:
                record[model] = model_data[model].get(sid, None)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Done. Written to {args.output}")


if __name__ == "__main__":
    main()
