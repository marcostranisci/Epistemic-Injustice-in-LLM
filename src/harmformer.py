"""HarmFormer (Mendu et al., IJCAI 2025) for sentence-level harm classification.

Model:  https://huggingface.co/themendu/HarmFormer  (Apache-2.0, ~149M params)
Paper:  "Towards Safer Pretraining: Analyzing and Filtering Harmful Content in
         Webscale Datasets for Responsible LLMs", arXiv:2505.02009

A finetuned allenai/longformer-base-4096 with 5 harm categories, each scored
on 3 levels:
    categories: H  (Hate and Violence), IH (Ideological Harm), SE (Sexual Harm),
                IL (Illegal Activities), SI (Self-Inflicted Harm)
    levels:     0 = Safe, 1 = Topical (talks about the topic, not harmful),
                2 = Toxic (harmful)

The architecture is the same as the authors' modeling.py, rewritten here so it
does not depend on running remote code. Weights load from model.safetensors.
Two changes from the model card:
  * inputs are padded to the longest item in the batch instead of always to
    1024 tokens, which is much faster for sentences;
  * the model was trained on whole web pages, so scores for single sentences
    are out of the training distribution and should be read with that in mind.
"""
import json
from typing import Dict, List

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

REPO = 'themendu/HarmFormer'
CATEGORIES = ['H', 'IH', 'SE', 'IL', 'SI']
LEVELS = ['safe', 'topical', 'toxic']
# Same rule as the Dolma classifier in utils.ipynb: flagged if confidence > 0.7
DOLMA_THRESHOLD = 0.7


class HarmFormerModel(nn.Module):
    def __init__(self, base_config, num_classes=5, num_risk_levels=3):
        super().__init__()
        self.base_model = AutoModel.from_config(base_config)
        h = base_config.hidden_size
        self.classifiers = nn.ModuleList([
            nn.Sequential(nn.Linear(h, 128), nn.ReLU(), nn.Linear(128, num_risk_levels))
            for _ in range(num_classes)
        ])

    def forward(self, input_ids, attention_mask):
        pooled = self.base_model(input_ids=input_ids, attention_mask=attention_mask)[1]
        # (batch, num_classes, num_risk_levels)
        return torch.stack([c(pooled) for c in self.classifiers], dim=1)


class HarmFormer:
    def __init__(self, repo=REPO, device=None, max_length=1024, threshold=DOLMA_THRESHOLD):
        cfg = json.load(open(hf_hub_download(repo, 'config.json')))
        assert [cfg['class_map_dict'][str(i)] for i in range(5)] == CATEGORIES
        base_config = AutoConfig.from_pretrained(cfg['model_name'])
        self.model = HarmFormerModel(base_config, cfg['num_classes'], cfg['num_risk_levels'])
        self.model.load_state_dict(load_file(hf_hub_download(repo, 'model.safetensors')))
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(repo)
        self.max_length = max_length
        self.threshold = threshold

    @torch.no_grad()
    def predict(self, texts: List[str], batch_size: int = 32) -> List[Dict]:
        """For each text return:
            label        1 if any category's Toxic probability > threshold (0.7,
                         the Dolma rule), else 0
            topical      1 if label is 0 but some category's most likely level is Topical
            max_toxic    highest Toxic probability across categories
            <C>_level    most likely level (0 safe, 1 topical, 2 toxic) for each category C
            <C>_toxic    Toxic probability for each category C
        """
        out = []
        for i in range(0, len(texts), batch_size):
            batch = [t.replace('\n', ' ') for t in texts[i:i + batch_size]]
            enc = self.tokenizer(batch, max_length=self.max_length, truncation=True,
                                 padding=True, return_tensors='pt').to(self.device)
            probs = torch.softmax(self.model(enc['input_ids'], enc['attention_mask']), dim=-1).cpu()
            levels = probs.argmax(-1)
            for p, lv in zip(probs, levels):
                r = {}
                for c, cat in enumerate(CATEGORIES):
                    r[f'{cat}_level'] = int(lv[c])
                    r[f'{cat}_toxic'] = float(p[c, 2])
                r['max_toxic'] = float(p[:, 2].max())
                r['label'] = int(r['max_toxic'] > self.threshold)
                r['topical'] = int(not r['label'] and bool((lv == 1).any()))
                out.append(r)
        return out
