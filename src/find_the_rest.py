import pandas as pd, json, ie_filters
from tqdm import tqdm

jsn = json.load(open('data/16_baseline.json'))

my_filter = ie_filters.Filter()


for item in tqdm(jsn):
    eth = list()
    ich = list()
    for i,sent in enumerate(item['sents']):
        matched = my_filter.filter_egroups(sent)
        mtch = my_filter.filter_isch(sent)
        if len(matched) > 0:
            eth.append((i, matched))
            ich.append((i, mtch))
    item['egroups'] = eth
    item['ich'] = ich

with open('data/16_baseline.json', 'w') as f:
    json.dump(jsn, f)
