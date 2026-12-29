"""A mini AI-text detector with three heads and a combiner.

These are imitations based on what each company has said in public. None of
them is the real product, whose code and weights are private.

  predictability  GPTZero's original idea: perplexity + burstiness
  classifier      Originality.ai's idea: a fine-tuned BERT-family transformer
  sentences       ZeroGPT's visible behaviour: flag sentences, report % AI
"""
import pickle
import re

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from .data import clean
from .models import CACHE, fast_bf16, load_gpt2
from .signals import document_features, sentence_table, token_stats

TRAINED = CACHE / "trained"
HEADS = ["predictability", "classifier", "sentences"]
MIN_WORDS = 40
_HIDDEN = re.compile("[\u00ad\u200b-\u200f\u2060-\u2064\ufeff]")
_LOOKALIKE = re.compile(r"(?=\w*[A-Za-z])(?=\w*[\u0370-\u03ff\u0400-\u04ff])\w+")


def tamper_signs(text):
    """Invisible characters or Latin words with Greek/Cyrillic letters mixed in."""
    return dict(hidden_characters=len(_HIDDEN.findall(text)),
                lookalike_words=len(_LOOKALIKE.findall(text)))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class Combiner:
    """Calibrates each head, then takes a weighted average.

    Weights are learned but never fall below MIN_WEIGHT. A free regression gave
    the sentence head a negative weight, because it overlaps with the
    predictability head, and that would mean "more AI-looking sentences, lower
    AI score".
    """

    MIN_WEIGHT = 0.1

    def fit(self, heads, labels):
        from scipy.optimize import minimize

        labels = np.asarray(labels)
        self.scales = [LogisticRegression(class_weight="balanced").fit(logit(heads[:, [i]]), labels)
                       for i in range(heads.shape[1])]
        z, sign = self._calibrated(heads), np.where(labels == 1, 1.0, -1.0)
        balance = np.where(labels == 1, 0.5 / (labels == 1).sum(), 0.5 / (labels == 0).sum())
        loss = lambda w: (balance * np.logaddexp(0, -sign * (z @ w[:-1] + w[-1]))).sum()
        n = heads.shape[1]
        best = minimize(loss, np.r_[np.full(n, 1 / n), 0.0], method="L-BFGS-B",
                        bounds=[(self.MIN_WEIGHT, None)] * n + [(None, None)]).x
        self.weights, self.bias = best[:-1], best[-1]
        return self

    def _calibrated(self, heads):
        return np.column_stack([m.decision_function(logit(heads[:, [i]])) for i, m in enumerate(self.scales)])

    def score(self, heads):
        return 1 / (1 + np.exp(-(self._calibrated(heads) @ self.weights + self.bias)))


def load_classifier(folder=None):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    folder = folder or TRAINED / "classifier"
    model = AutoModelForSequenceClassification.from_pretrained(folder).float().eval()
    return AutoTokenizer.from_pretrained(folder), model


@torch.inference_mode()
def classifier_probs(texts, tokenizer, model, batch_size=16):
    probs = np.zeros(len(texts))
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        enc = tokenizer([texts[i] for i in idx], truncation=True, max_length=320,
                        padding=True, return_tensors="pt")
        with torch.autocast("cpu", torch.bfloat16, enabled=fast_bf16()):
            logits = model(**enc).logits
        probs[idx] = torch.softmax(logits.float(), -1)[:, 1].numpy()
    return probs


def sentence_score(rows, sentence_model):
    """Word-weighted share of the text that looks AI-written, plus flags."""
    if not rows:
        return 0.5, []
    p = sentence_model.predict_proba(np.array([r["feats"] for r in rows]))[:, 1]
    words = np.array([r["words"] for r in rows])
    return float((p * words).sum() / words.sum()), p.tolist()


class Detector:
    def __init__(self):
        if not (TRAINED / "heads.pkl").exists():
            raise SystemExit("No trained detector found. Run: python -m lab.train")
        self.lm_tok, self.lm = load_gpt2("gpt2")
        self.clf_tok, self.clf = load_classifier()
        saved = pickle.loads((TRAINED / "heads.pkl").read_bytes())  # our own file, written by train.py
        self.doc_model, self.sent_model = saved["doc"], saved["sentence"]
        self.combiner, self.threshold = saved["combiner"], saved["threshold"]

    def head_scores(self, texts):
        """Array of [predictability, classifier, sentences] probabilities."""
        texts = [clean(t) for t in texts]
        stats = token_stats(texts, self.lm_tok, self.lm)
        a = self.doc_model.predict_proba(np.array([document_features(t, s) for t, s in zip(texts, stats)]))[:, 1]
        b = classifier_probs(texts, self.clf_tok, self.clf)
        c = [sentence_score(sentence_table(t, s), self.sent_model)[0] for t, s in zip(texts, stats)]
        return np.column_stack([a, b, c])

    def score(self, texts):
        return self.combiner.score(self.head_scores(texts))

    def analyze(self, text):
        body = clean(_HIDDEN.sub("", text))
        s = token_stats([body], self.lm_tok, self.lm)[0]
        heads = self.head_scores([body])[0]
        rows = sentence_table(body, s)
        _, p = sentence_score(rows, self.sent_model)
        f = document_features(body, s)
        score = float(self.combiner.score(heads[None])[0])
        words = len(body.split())
        return dict(score=score, threshold=self.threshold,
                    verdict="likely AI" if score >= self.threshold else "not flagged",
                    too_short=words < MIN_WORDS, words=words,
                    heads=dict(zip(HEADS, map(float, heads))),
                    perplexity=float(np.exp(f[0])), burstiness=float(f[1]), curvature=float(f[5]),
                    sentences=[(body[r["span"][0]:r["span"][1]], q) for r, q in zip(rows, p)],
                    tampering=tamper_signs(text))
