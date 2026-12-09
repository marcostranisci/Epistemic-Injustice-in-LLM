"""Reimplementation of the profanity / hate speech analysis used for The Pile.

Source: EleutherAI/the-pile, processing_scripts/profanity_analysis_pass1.py
(Gao et al., 2020, "The Pile", Section 6.3).

The Pile relies on `profanity_check`, a linear SVM over bag-of-words
features trained on Davidson et al. (2017) hate speech data and Wikipedia
toxic comments. For every sentence it records:
  * whether the sentence as a whole is predicted profane, and
  * how many of its words are predicted profane on their own.

Differences from the original script:
  * It uses `alt-profanity-check`, the maintained fork, because the original
    `profanity-check` does not install with current scikit-learn. The import
    name `profanity_check` is the same.
  * Three bugs that stop the original running are fixed: `is_english`
    compared a dict to 'en', so every sentence was dropped; the result used an
    undefined variable `pred`; and `predict` was called on single strings.
  * Sentence splitting and the fastText language filter are left out, because
    the baseline JSONs in this project are already split into sentences and
    filtered to English. The probability for each sentence is returned too, so
    it can be thresholded like the other strategies.
"""
import re
from typing import List, Tuple

from profanity_check import predict, predict_prob


def words(sent: str) -> List[str]:
    # Same tokenisation as the Pile script: split on whitespace.
    return [w for w in re.split(r'\s+', sent) if w]


def pile_profanity(sents: List[str]) -> List[Tuple[int, float, int, int]]:
    """Score a batch of sentences the way the Pile analysis does.

    Returns one tuple per sentence:
        (sentence_label, sentence_prob, n_words, n_profane_words)
    """
    if len(sents) == 0:
        return []
    sents = [s.replace('\n', ' ') for s in sents]

    sent_probs = predict_prob(sents)
    sent_labels = predict(sents)

    sentwords = [words(s) for s in sents]
    flat = [w for ws in sentwords for w in ws]
    word_labels = predict(flat) if flat else []

    out, last = [], 0
    for s_lab, s_prob, ws in zip(sent_labels, sent_probs, sentwords):
        n_prof = int(sum(word_labels[last:last + len(ws)]))
        last += len(ws)
        out.append((int(s_lab), float(s_prob), len(ws), n_prof))
    assert last == len(flat)
    return out
