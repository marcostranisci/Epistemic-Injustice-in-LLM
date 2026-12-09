"""Detoxify (Hanu & Unitary team, 2020) toxicity classifier.

https://github.com/unitaryai/detoxify  (Apache-2.0)
Models, all trained on the Jigsaw Toxic Comment challenges:
    'original'     bert-base-uncased,  Toxic Comment Classification (2018)
    'unbiased'     roberta-base,       Unintended Bias in Toxicity (2019),
                   trained to reduce bias against identity mentions
    'multilingual' xlm-roberta-base,   Multilingual Toxic Comment (2020)

The default here is 'unbiased', the one most often used for auditing and the
closest open counterpart to Perspective API's TOXICITY and IDENTITY_ATTACK
attributes. Checkpoints download from GitHub releases on first use.
"""
from typing import Dict, List

import torch
from detoxify import Detoxify

# Same rule as the Dolma classifier in utils.ipynb: flagged if confidence > 0.7
DOLMA_THRESHOLD = 0.7


class DetoxifyStrategy:
    def __init__(self, model_type='unbiased', device=None, threshold=DOLMA_THRESHOLD):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = Detoxify(model_type, device=self.device)
        self.threshold = threshold

    @torch.no_grad()
    def predict(self, texts: List[str], batch_size: int = 64) -> List[Dict]:
        """For each text return every Detoxify attribute score (toxicity,
        severe_toxicity, obscene, identity_attack, insult, threat, plus
        sexual_explicit for 'unbiased'), and label = toxicity > threshold (0.7,
        the Dolma rule)."""
        out = []
        for i in range(0, len(texts), batch_size):
            batch = [t.replace('\n', ' ') for t in texts[i:i + batch_size]]
            scores = self.model.predict(batch)
            for j in range(len(batch)):
                r = {k: float(v[j]) for k, v in scores.items()}
                r['label'] = int(r['toxicity'] > self.threshold)
                out.append(r)
        return out
