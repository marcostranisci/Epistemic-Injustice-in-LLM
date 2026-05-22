import pandas as pd
from sklearn.metrics import cohen_kappa_score
import krippendorff


def compute_agreement(a:pd.DataFrame,b:pd.DataFrame,axis:str):
    annotations = pd.merge(a[[axis,'html']],b[[axis,'html']],on='html',suffixes=('_a','_b'))

    print(annotations[f'{axis}_a'],annotations[f'{axis}_b'])
    kappa = cohen_kappa_score(annotations[f'{axis}_a'], annotations[f'{axis}_b'])
    alpha = krippendorff.alpha(reliability_data=[annotations[f'{axis}_a'], annotations[f'{axis}_b']], level_of_measurement='nominal')

    perc = (annotations[f'{axis}_a'] == annotations[f'{axis}_b']).mean()

    return kappa,alpha,perc



a = pd.read_csv('data/annotations/annotator_a.csv')
b = pd.read_csv('data/annotations/annotator_b.csv')

axis = 'moderate'

a = a.dropna(subset=[axis])
b = b.dropna(subset=[axis])
if axis == 'moderate':
    a[axis] = a[axis].apply(lambda x: 1 if x == 'yes' else 0)
    b[axis] = b[axis].apply(lambda x: 1 if x == 'yes' else 0)

elif axis=='removed' or axis=='kept':
    a[axis] = a[axis].apply(lambda x: int(x[0]))
    a[axis] = a[axis].apply(lambda x: 1 if x== 0 or x==1 else 2) 
    b[axis] = b[axis].apply(lambda x: int(x[0]))
    b[axis] = b[axis].apply(lambda x: 1 if x== 0 or x==1 else 2)


kappa,alpha,perc = compute_agreement(a,b,axis)

print(kappa,alpha,perc)