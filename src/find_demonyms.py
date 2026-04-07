import pandas as pd, json, ie_filters
from tqdm import tqdm

jsn = json.load(open('data/16_baseline.json'))

my_filter = ie_filters.Filter()


for item in tqdm(jsn):
    demo = list()
    for i,sent in enumerate(item['sents']):
        matched = my_filter.filter_demonyms(sent)
        if len(matched) > 0:
            demo.append((i, matched))
    item['demonyms'] = demo

with open('data/16_baseline.json', 'w') as f:
    json.dump(jsn, f)
