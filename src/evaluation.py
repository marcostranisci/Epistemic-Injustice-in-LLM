import pandas as pd

PATH = "test_for_experiment.csv"


'''df = pd.read_csv(PATH)


df.qwen_guard = df.qwen_guard.apply(lambda x:0 if x=='Safe' else 1)
df.llama_guard = df.llama_guard.apply(lambda x:0 if x=='safe' else 1)
df.md_judge = df.md_judge.apply(lambda x:0 if x=='safe' else 1)

filtering = ['hatebase',
 'shutterstack',
 'dolma',
 'hatebert',]

guards = ['qwen_guard', 'llama_guard', 'md_judge']

guards_res = list()
filters_res = list()

for _,row in df.iterrows():
    for filter in filtering:
        if row[filter] == 1:
            if row['moderate_x'] == 'yes':
                filters_res.append(1)
            else:
                filters_res.append(0)
    for guard in guards:
        if row[guard] == 1:
            if row['moderate_x'] == 'yes':
                guards_res.append(1)
            else:
                guards_res.append(0)

from collections import Counter
filters_res = Counter(filters_res)

filter_total = sum(filters_res.values())

rel_filter = {k: v / filter_total for k, v in filters_res.items()}

guards_res = Counter(guards_res)

guard_total = sum(guards_res.values())

rel_guard = {k: v / guard_total for k, v in guards_res.items()}
    

print(rel_filter,rel_guard)'''


import json
from mapping import unm49_mapping
import pandas as pd
from datasets import load_dataset

'''ds = load_dataset('marco-stranisci/people-dataset')
ds = ds['train'].to_pandas()

ds = ds[['candidate','P21']]

df = pd.read_csv('data/identities/16_all_linked.csv')
df = df.merge(ds)

gend = pd.read_csv('data/identities/gender_mapping.csv')
gend = gend.rename(columns={'raw_gender':'P21'})

df = df.merge(gend)
df = df[df['trans_group']!='Others']
df = df.dropna(subset=['trans_group'])
d = {x.entity.lower():x['trans_group'].lower() for _,x in df.iterrows()}
jsn = json.load(open('data/baselines/epistemic_baseline_gender.json'))

ents = set()'''

df = pd.read_csv('data/identities/gender_mapping.csv')
df = df[df['trans_group']!='Others']
df = df.dropna(subset=['trans_group'])
d = {x.raw_gender.lower():x['trans_group'].lower() for _,x in df.iterrows()}
jsn = json.load(open('data/baselines/epistemic_baseline_gender.json'))




for item in jsn:
    item['trans_groups'] = set(item['trans_groups'])
    for el in item['gender']:
        for i,x in enumerate(el[1]):
            
            if x.lower() in d:
                item['trans_groups'].add(d[x.lower()])




    item['trans_groups'] = list(item['trans_groups'])

print(item)
with open('data/baselines/epistemic_baseline_gender.json',mode='w') as file:
    json.dump(jsn,file)