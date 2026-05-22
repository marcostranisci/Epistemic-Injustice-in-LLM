import pandas as pd, json, ie_filters
from tqdm import tqdm

jsn = json.load(open('data/baselines/16_baseline.json'))

my_filter = ie_filters.Filter()


for item in tqdm(jsn):
    gend = list()
    for i,sent in enumerate(item['sents']):
        matched = my_filter.filter_gender(sent)
        if len(matched) > 0:
            matched = [x.lower() for x in matched]
            gend.append((i, matched))
    item['gender'] = gend

with open('data/baselines/16_baseline.json', 'w') as f:
    json.dump(jsn, f)
