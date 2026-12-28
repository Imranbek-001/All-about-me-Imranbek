"""GPT-2 signals per text, saved to disk so no text is ever scored twice."""
import hashlib
import os
import pickle

from .models import CACHE
from .signals import document_features, sentence_table, token_stats

SAVE_EVERY = 64


def compute(texts, tokenizer, model):
    return [(document_features(t, s), sentence_table(t, s))
            for t, s in zip(texts, token_stats(texts, tokenizer, model))]


def cached(texts, tokenizer=None, model=None, verbose=False):
    path = CACHE / "signals.pkl"
    store = pickle.loads(path.read_bytes()) if path.exists() else {}  # our own file
    key = lambda t: hashlib.sha256(t.encode()).hexdigest()
    todo = [t for t in dict.fromkeys(texts) if key(t) not in store]
    if todo and model is None:
        from .models import load_gpt2
        tokenizer, model = load_gpt2()
    for i in range(0, len(todo), SAVE_EVERY):
        part = todo[i:i + SAVE_EVERY]
        store.update(zip(map(key, part), compute(part, tokenizer, model)))
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(store))
        os.replace(tmp, path)
        if verbose:
            print(f"signals {min(i + SAVE_EVERY, len(todo))}/{len(todo)}", flush=True)
    return [store[key(t)] for t in texts]
