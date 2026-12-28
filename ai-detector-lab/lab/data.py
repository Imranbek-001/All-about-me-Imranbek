"""Labelled human / AI text from the Fast-DetectGPT paper (MIT licence).

Two traps in this data are handled here:
* Every AI text starts with words copied from its human twin (the prompt), so
  the shared opening is removed from both.
* The same human texts are reused for each AI model, so the split is by human
  source. Otherwise test texts would also be in the training set.
"""
import hashlib
import json
import re
import urllib.request

from .models import CACHE

COMMIT_URL = "https://raw.githubusercontent.com/baoguangsheng/fast-detect-gpt/main/exp_gpt3to4/data"
DOMAINS = ["xsum", "writing", "pubmed"]
GENERATORS = ["davinci", "gpt-3.5-turbo", "gpt-4"]
MIN_WORDS = 20


def clean(text):
    """Flatten formatting quirks so a model can't use them as a shortcut."""
    for a, b in {"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
                 "\u2014": " - ", "\u2013": "-", "``": '"', "''": '"'}.items():
        text = text.replace(a, b)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    return text.strip()


def _strip_shared_opening(human, ai):
    h, a = human.split(), ai.split()
    k = 0
    while k < min(len(h), len(a)) and h[k] == a[k]:
        k += 1
    return " ".join(h[k:]), " ".join(a[k:])


def _split_of(key):
    bucket = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 100
    return "train" if bucket < 60 else "calib" if bucket < 80 else "test"


def load():
    """Rows of {text, label (1 = AI), domain, generator, split}."""
    folder = CACHE / "data"
    folder.mkdir(parents=True, exist_ok=True)
    rows, seen = [], set()
    for domain in DOMAINS:
        for gen in GENERATORS:
            path = folder / f"{domain}_{gen}.raw_data.json"
            if not path.exists():
                urllib.request.urlretrieve(f"{COMMIT_URL}/{path.name}", path)
            raw = json.loads(path.read_text())
            for original, sampled in zip(raw["original"], raw["sampled"]):
                human, ai = _strip_shared_opening(clean(original), clean(sampled))
                key = domain + clean(original)[:40]
                split = _split_of(key)
                if len(ai.split()) >= MIN_WORDS:
                    rows.append(dict(text=ai, label=1, domain=domain, generator=gen, split=split))
                if key not in seen and len(human.split()) >= MIN_WORDS:
                    seen.add(key)
                    rows.append(dict(text=human, label=0, domain=domain, generator="human", split=split))
    return rows
