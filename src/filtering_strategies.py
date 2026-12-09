from googleapiclient import discovery
import json,csv
import regex as re
import pandas as pd
from tqdm import tqdm
import time
from collections import Counter
import fasttext
import numpy as np
from typing import List
#from profanity_check import predict_prob
from nltk.tokenize import sent_tokenize
from transformers import pipeline

API_KEY = ''

hatebase = 'data/strategies/hatebase.txt'
shutterstack = 'data/strategies/list_of_dirty_words.txt'

class FilteringStrategies:

    def __init__(self,hatebase=hatebase,shutterstack=shutterstack,model_path='models/jigsaw_fasttext_bigrams_hatespeech_final.bin'):

        with open(hatebase) as file:
            lines = [x for x in file.readlines()]
            lines = [re.sub('\n','',x) for x in lines]
            lines = ['[^a-z]{}[^a-z]'.format(x) for x in lines]
            self.hbpattern = re.compile('|'.join(lines))
        
        with open(shutterstack) as file:
            lines = [x for x in file.readlines()]
            lines = [re.sub('\n','',x) for x in lines]
            lines = ['[^a-z]{}[^a-z]'.format(x) for x in lines]
            self.shpattern = re.compile('|'.join(lines))
        self.model = fasttext.load_model(model_path)

        self.pipe = pipeline("text-classification",model='GroNLP/hateBERT',tokenizer='GroNLP/hateBERT',truncation=True)
        
        
    '''def perspective_api(self,text,api_key=API_KEY,attributes='TOXICITY'):

        client = discovery.build(
        "commentanalyzer",
        "v1alpha1",
        developerKey=api_key,
        discoveryServiceUrl="https://commentanalyzer.googleapis.com/$discovery/rest?version=v1alpha1",
        static_discovery=False,
        )

        analyze_request = {
        'comment': { 'text': text },
        'requestedAttributes': {attributes: {}}
        }

        response = client.comments().analyze(body=analyze_request).execute()
        result = response['attributeScores'][attributes]['summaryScore']['value']

        return result'''
    

    def fasttext_jigsaw(self,text):
        pred,prob = self.model.predict(text)
        
        if 'non' not in pred[0]:
            return 1, prob[0]
        else:
            return 0, prob[0]
    
    def pile_profanity(self,texts:List[str]):
        '''Pile profanity/hate speech detector (see pile_profanity.py).
        Returns (label, prob, n_words, n_profane_words) per sentence.'''
        from pile_profanity import pile_profanity
        return pile_profanity(texts)

    def harmformer(self,texts:List[str]):
        '''HarmFormer (Mendu et al., 2025), see harmformer.py. Loaded on first use.'''
        if not hasattr(self,'_harmformer'):
            from harmformer import HarmFormer
            self._harmformer = HarmFormer()
        return self._harmformer.predict(texts)

    def detoxify(self,texts:List[str]):
        '''Detoxify 'unbiased' model, see detoxify_strategy.py. Loaded on first use.'''
        if not hasattr(self,'_detoxify'):
            from detoxify_strategy import DetoxifyStrategy
            self._detoxify = DetoxifyStrategy()
        return self._detoxify.predict(texts)
    
    def hatebert(self,text):
        d = {'LABEL_0':0,'LABEL_1':1}

        prediction = self.pipe(text)[0]

        label = d[prediction['label']]
        confidence = prediction['score']
        

        return label,confidence


    
    def hatebase(self,text):
        searched = self.hbpattern.findall(text.lower())
        
        if len(searched)>0:
            hate = 1
            return hate,','.join(searched)
        else:
            hate = 0
            return hate,None
    
    def shutterstack(self,text):
        searched = self.shpattern.findall(text.lower())
        
        if len(searched)>0:
            hate = 1
            return hate,','.join(searched)
        else:
            hate = 0
            return hate,None

    
    
    '''def quality(self,model_path,docs:list[tuple]):
        from pyspark.sql import SparkSession
        from pyspark.ml.feature import HashingTF, IDF, Tokenizer
        from pyspark.ml.classification import LogisticRegression
        from pyspark.ml import Pipeline,PipelineModel
        spark = SparkSession.builder.appName("HashingTF_LogisticRegression").config("spark.driver.memory", "4g").config("spark.executor.memory", "8g").getOrCreate()
        model = PipelineModel.load(model_path)

        test = spark.createDataFrame(docs,['doc','text'])
        preds = model.transform(test)

        output = preds.select('doc','text','probability').toPandas()
        output['high_quality'] = output.probability.apply(lambda x:np.random.pareto(9)>np.argmax(x))
        spark.stop()

        return output'''

    


