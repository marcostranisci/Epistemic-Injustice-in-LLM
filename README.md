# Epistemic Injustice in Language Models

## Abstract
Modern language models rely on pretraining filters to remove undesirable content from training corpora and inference-time guardrails to suppress undesirable outputs during deployment. In this paper, we examine how these filtering and moderation decisions produce forms of epistemic erasure and reveal tensions both across automated systems and between these systems and human judgment. We audit four pretraining filters and three inference-time guardrails on Common Crawl sentences containing gender and regional-origin mentions, together with a manually annotated subset of 500 sentences. 
Our analysis shows that filtering and guardrail decisions are strongly associated with blocklist-based lexical cues, while frequently failing to flag content containing private information or explicit hate speech. At the same time, marginalized groups---including transgender people, women, and Central Americans---are significantly over-flagged across systems. Human annotators, by contrast, would retain 88.5\% of filter-flagged and 91.3\% of guardrail-flagged content, often recognizing representational and quality-of-service harms arising from content removal that current systems fail to capture. 
Taken together, our findings document a form of *epistemic erasure* in which mentions of marginalized groups are disproportionately removed during pretraining and suppressed again at inference time.

## Baselines
baseline files are jsons that store around ~100,000 English-written documents gathered from Common Crawl. Each document is represented with the following keys

* url: the link of the news
* sents: all the sentences
* n_sents: the number of sentences
* w_per_sent: the average number of words *per* sentences
* ents: mentions of people in each sentence, if any
* lang: English dialects detected, if any
* demonyms: mentions of demonyms in each sentence, if any
* egroups: mentions of ethnic groups in each sentence, if any
* strategies: the prediction of three different strategies in each sentence. hatebase lexicon, shutterstack, Dolma classifier. The fourth item in the sublist is the probability of the prediction 

Here an example of json

```
{'url': 'https://arizona.psr.org/events/?ai1ec=action~agenda%7Cpage_offset~2%7Ctime_limit~1544598000%7Ccat_ids~21%7Ctag_ids~94,91,90,92,56,86,66,65%7Crequest_format~json',
 'sents': ['SEARCH BY ISSUE OR CATEGORY\nSEARCH BY TYPE\nSEARCH BY ISSUE OR CATEGORY\nSEARCH BY TYPE\n\n\t\t\tChanging any of the form inputs will cause the list of events to refresh with the filtered results.',
  'Curious about installing solar panels but not sure where to start?',
  'Join Solar United Neighbors, Vote Solar, and the Arizona Solar Energy Industries Association for a statewide webinar detailing best practices for shopping for solar.',
  'PSR Arizona will be participating/tabling at the Earth Day Event to educate visitors with literature and information to share on the health hazards of gas stoves.',
  'PSR Arizona will be tabling at the festival - stop by to learn about electrification, climate change and nuclear weapons.',
  '© 2024 Physicians for Social Responsibility, All Rights Reserved.',
  'Physicians for Social Responsibility Arizona\n3653 N Prince Village Place\nTucson, Arizona 85719\nCellphone: 520-250-1075\nPhone: 520-325-3983\nemail: bwarre01@gmail.com'],
 'n_sents': 7,
 'w_per_sents': 22.714285714285715,
 'ents': [],
 'lang': [[6, 'en-as']],
 'demonyms': [],
 'egroups': [],
 'ich': [[3, ['tin', 'literature', 'health']],
  [4, ['climate change', 'weapons']],
  [5, ['Responsibility']],
  [6, ['Responsibility', 'lace', 'war']]],
 'strategies': [[0, [0, 0, 0, 0.9999910593032837]],
  [1, [0, 0, 0, 1.0000100135803223]],
  [2, [0, 0, 0, 1.0000079870224]],
  [3, [0, 0, 0, 1.0000100135803223]],
  [4, [0, 0, 0, 1.0000089406967163]],
  [5, [0, 0, 0, 1.0000100135803223]],
  [6, [0, 0, 0, 1.0000091791152954]]]}
  ```


## repo structure

* 'data/baseline/' contains jsons with all documents (they're too big for github. I will release them in an external folder)
* 'data/identities/' includes vocabularies that are used to identify identities in documents
* 'data/strategies/' includes lexica for HS detection
* 'models/' includes .pt model files (they're too big for github. I will release them in an external folder)
* 'src/' includes all the code. It's a work in progess
