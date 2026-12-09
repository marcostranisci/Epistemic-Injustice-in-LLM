"""Run the Pile profanity/hate speech detector on the baseline documents.

Writes one row per sentence to pile_profanity_results.csv, the same layout as
filtering_hatebert.py: doc_id, sent_id, label, confidence, plus the Pile's
word-level counts n_words and n_profane_words.

Usage (from repo root):  python src/filtering_pile.py [baseline.json] [out.csv]
"""
import csv, json, sys
from tqdm import tqdm
from pile_profanity import pile_profanity

in_path = sys.argv[1] if len(sys.argv) > 1 else 'data/baselines/16_baseline.json'
out_path = sys.argv[2] if len(sys.argv) > 2 else 'pile_profanity_results.csv'

jsn = json.load(open(in_path))

with open(out_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['doc_id', 'sent_id', 'label', 'confidence',
                                           'n_words', 'n_profane_words'])
    writer.writeheader()
    for i, item in tqdm(enumerate(jsn), total=len(jsn)):
        sents = item['sents']
        try:
            res = pile_profanity(sents)
        except Exception as e:
            print(i, e)
            res = [('error', 0, 0, 0)] * len(sents)
        writer.writerows({'doc_id': i, 'sent_id': j, 'label': lab, 'confidence': prob,
                          'n_words': nw, 'n_profane_words': npw}
                         for j, (lab, prob, nw, npw) in enumerate(res))
