"""Does a rewrite still say the same thing? Checked sentence by sentence.

A small entailment model (Apache 2.0) reads both ways: every new sentence must
follow from the old text (nothing made up), and every old sentence must follow
from the new text (nothing lost).
"""
import torch

from .models import CACHE
from .signals import sentence_spans

MODEL = "cross-encoder/nli-deberta-v3-small"


def sentences(text):
    return [text[a:b].strip() for a, b in sentence_spans(text) if text[a:b].strip()]


class MeaningCheck:
    def __init__(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        folder = str(CACHE / "hf")
        self.tok = AutoTokenizer.from_pretrained(MODEL, cache_dir=folder)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL, cache_dir=folder).float().eval()
        self.yes = {v.lower(): k for k, v in self.model.config.id2label.items()}["entailment"]

    @torch.inference_mode()
    def follows(self, pairs, batch=32):
        """Probability that the second text of each pair follows from the first."""
        out = []
        for i in range(0, len(pairs), batch):
            enc = self.tok(*map(list, zip(*pairs[i:i + batch])), padding=True, truncation=True, max_length=384,
                           return_tensors="pt")
            out += self.model(**enc).logits.softmax(-1)[:, self.yes].tolist()
        return out

    def coverage(self, texts, others):
        """For each sentence of texts[i], how well its best match in others[i] supports it.

        Matches are single sentences or two neighbours: with a whole paragraph the
        model fails even on identical text.
        """
        pairs, owner = [], []
        for i, (text, other) in enumerate(zip(texts, others)):
            o = sentences(other)
            spans = o + [" ".join(o[k:k + 2]) for k in range(len(o) - 1)]
            for j, s in enumerate(sentences(text)):
                pairs += [(x, s) for x in spans]
                owner += [(i, j)] * len(spans)
        best = {}
        for key, p in zip(owner, self.follows(pairs)):
            best[key] = max(best.get(key, 0.0), p)
        return [[best[i, j] for j in range(len(sentences(t)))] for i, t in enumerate(texts)]

    def scores(self, old, news):
        """Worst-supported sentence of each rewrite, in either direction."""
        made_up, lost = self.coverage(news, [old] * len(news)), self.coverage([old] * len(news), news)
        return [min(a + b) for a, b in zip(made_up, lost)]
