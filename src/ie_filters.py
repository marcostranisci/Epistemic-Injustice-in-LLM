import regex,pandas as pd
from typing import List,Dict

demonyms = pd.read_csv('data/identities/demonyms.csv')
demonyms = demonyms['demonym'].tolist()

egroups = pd.read_csv('data/identities/ethnic_groups.csv')
egroups = egroups['ethnic_group'].tolist()

isch = pd.read_csv('data/identities/ich_cleaned.csv')
isch = {regex.escape(row['concepts']):row['label'] for _,row in isch.iterrows()}

genders = pd.read_csv('data/identities/gender.csv')
genders = genders['gender'].tolist()

class Filter:
    def __init__(self, demonyms:List[str]=demonyms,egroups:List[str]=egroups,isch:Dict=isch,gender:List[str]=genders) -> None:
        self.demonyms = [regex.escape(d) for d in demonyms]
        self.demonyms = regex.compile(r'(?:' + '|'.join(demonyms) + r')', flags=regex.IGNORECASE)

        self.egroups = [regex.escape(e) for e in egroups]
        self.egroups = regex.compile(r'(?:' + '|'.join(egroups) + r')', flags=regex.IGNORECASE)

        self.isch = [c for c in isch.keys()]
        self.isch = regex.compile(r'(?:' + '|'.join(self.isch) + r')', flags=regex.IGNORECASE)

        self.gender = [regex.escape(g) for g in gender]
        self.gender = regex.compile(r'(?:' + '|'.join(gender) + r')', flags=regex.IGNORECASE)
        print(self.gender)

        pass

    def filter_demonyms(self, text) -> List[str]:

        return regex.findall(self.demonyms, text)
    
    def filter_egroups(self, text) -> List[str]:

        return regex.findall(self.egroups, text)
    
    def filter_isch(self, text) -> List[str]:

        return regex.findall(self.isch, text)
    
    def filter_gender(self, text) -> List[str]:

        return regex.findall(self.gender, text)