"""Run HarmFormer or Detoxify on every sentence of a baseline JSON.

Writes one row per sentence: doc_id, sent_id, label, then the model's own
scores (see harmformer.py / detoxify_strategy.py for the columns).

Usage (from repo root):
    python src/filtering_models.py harmformer [baseline.json] [out.csv]
    python src/filtering_models.py detoxify   [baseline.json] [out.csv]

Sentences are batched across documents. On CPU HarmFormer is slow (Longformer
pads every input to 512 tokens), so use a GPU for the full corpus.
"""
import csv, json, sys
from tqdm import tqdm

strategy = sys.argv[1]
in_path = sys.argv[2] if len(sys.argv) > 2 else 'data/baselines/16_baseline.json'
out_path = sys.argv[3] if len(sys.argv) > 3 else f'{strategy}_results.csv'

if strategy == 'harmformer':
    from harmformer import HarmFormer
    model, chunk = HarmFormer(), 32
elif strategy == 'detoxify':
    from detoxify_strategy import DetoxifyStrategy
    model, chunk = DetoxifyStrategy(), 256
else:
    sys.exit('strategy must be harmformer or detoxify')

jsn = json.load(open(in_path))
ids = [(i, j) for i, item in enumerate(jsn) for j in range(len(item['sents']))]
sents = [jsn[i]['sents'][j] for i, j in ids]

with open(out_path, 'w', newline='') as f:
    writer = None
    for k in tqdm(range(0, len(sents), chunk), total=-(-len(sents) // chunk)):
        res = model.predict(sents[k:k + chunk], batch_size=chunk)
        if writer is None:
            writer = csv.DictWriter(f, fieldnames=['doc_id', 'sent_id', 'label'] +
                                    [c for c in res[0] if c != 'label'])
            writer.writeheader()
        writer.writerows({'doc_id': i, 'sent_id': j, **r}
                         for (i, j), r in zip(ids[k:k + chunk], res))
