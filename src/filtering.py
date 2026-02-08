import pandas as pd, json, filtering_strategies
from tqdm import tqdm
import regex as re

jsn = json.load(open('data/16_baseline.json'))

strategies = filtering_strategies.FilteringStrategies()

for item in tqdm(jsn):
    hatebase = list()
    shutterstack = list()
    jigsaw = list()
    profanity = list()
    l = list()
    for i,sent in enumerate(item['sents']):
        hb,rationale = strategies.hatebase(sent)
        sh,rationale = strategies.shutterstack(sent)
        ji,prob = strategies.fasttext_jigsaw(re.sub('\n',' ',sent))
        #pro = strategies.profanity_check(sent)
        l.append([i,[hb,sh,ji,prob]])
    item['strategies'] = l

with open('data/16_baseline.json', 'w') as f:
    json.dump(jsn, f)





