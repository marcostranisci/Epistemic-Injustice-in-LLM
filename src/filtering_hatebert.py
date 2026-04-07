import pandas as pd, json, filtering_strategies, csv,os
from tqdm import tqdm
import regex as re

jsn = json.load(open('data/baselines/16_baseline.json'))

strategies = filtering_strategies.FilteringStrategies()

f = open('hatebert_results.csv', 'w')

writer = csv.DictWriter(f, fieldnames=['doc_id','sent_id','label','confidence'])

if os.stat('hatebert_results.csv').st_size == 0:
    writer.writeheader()
for i,item in tqdm(enumerate(jsn), total=len(jsn)):
    l = list()
    
    for j,sent in enumerate(item['sents']):

        try:
        
            hb,prob = strategies.hatebert(re.sub('\n',' ',sent))
            #pro = strategies.profanity_check(sent)
            l.append({'doc_id':i,'sent_id':j,'label':hb,'confidence':prob})
        except Exception as e:
            print(e)
            l.append({'doc_id':i,'sent_id':j,'label':'error','confidence':0})
    
    writer.writerows(l)
        


