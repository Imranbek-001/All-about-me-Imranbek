"""Messy and tidied versions of short texts, so the detector does not judge tidiness.

Before this round, adding one "lol" to a 60-90 word AI text hid it 4 times in 10,
and light tidying could turn a person's own short story into "AI".

  python -m lab.casual      tidy short texts with a small language model (resumable)

Both versions are made for human *and* AI texts and keep their label, so neither
messiness nor tidiness says who wrote something. Light tidying of a person's text
still counts as human here.
"""
import difflib
import json
import random
import re

import torch

from .data import clean, load
from .models import CACHE
from .signals import sentence_spans

TIDIED = CACHE / "tidied.jsonl"  # other people's texts, so not stored in the repo
COUNTS = {("train", 0): 130, ("train", 1): 65, ("calib", 0): 32, ("calib", 1): 16, ("test", 0): 70, ("test", 1): 35}
BATCH = 16
TIDY = ("Lightly tidy the text below: fix grammar, spelling and punctuation, and smooth clumsy sentences. "
        "Keep the writer's own words, order and facts wherever you can, and add nothing. "
        "Reply with the tidied text only.\n\nText:\n")
FILLERS = {"train": ["lol", "tbh", "haha", "ngl", "honestly"], "test": ["lmao", "idk", "btw", "fr"]}


def crop(text, rng):
    """Whole sentences, 45 to 200 words."""
    s = [text[a:b].strip() for a, b in sentence_spans(text)]
    want, i, out = rng.randint(50, 180), 0, []
    while i < len(s) and len(" ".join(out).split()) < want:
        out.append(s[i])
        i += 1
    out = " ".join(out)
    return out if 45 <= len(out.split()) <= 200 else None


def messy(text, rng, fillers):
    """Type it like a chat message: fillers, small i, lost apostrophes and capitals, run-ons."""
    s = [text[a:b].strip() for a, b in sentence_spans(text)]
    if rng.random() < 0.8:
        for k in rng.sample(range(len(s)), min(len(s), rng.choice([1, 1, 2]))):
            s[k] = re.sub(r"([.!?]*)$", lambda m: f" {rng.choice(fillers)}{m[1]}", s[k], count=1)
    if rng.random() < 0.4:
        s = [x[:1].lower() + x[1:] for x in s]
    if rng.random() < 0.3:
        s = [re.sub(r"\.$", ",", x) if rng.random() < 0.4 else x for x in s[:-1]] + s[-1:]
    text = " ".join(s)
    if rng.random() < 0.5:
        text = re.sub(r"\bI\b", "i", text)
    if rng.random() < 0.5:
        text = re.sub(r"(?<=[a-z])'(?=(?:t|s|re|ve|ll|d|m)\b)", "", text)
    return text


def light(old, new):
    """Tidied, not rewritten: about the same length and mostly the same words in the same order."""
    a, b = old.lower().split(), new.lower().split()
    return 0.75 <= len(b) / len(a) <= 1.25 and difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.65


def short_texts(rows):
    """Short crops per split and label. No 2023 texts: those are old models."""
    rng, out = random.Random(0), []
    for (split, label), count in COUNTS.items():
        texts = [r for r in rows if r["split"] == split and r["label"] == label
                 and r["era"] in {2026, "supplemental"}]
        rng.shuffle(texts)
        crops = [dict(r, text=c) for r in texts if (c := crop(r["text"], rng))][:count]
        out += crops
    return out


def casual_rows(rows, split):
    """Each short text as it is, messy, and tidied (when the tidying stayed light)."""
    tidied = {r["old"]: r["new"] for r in map(json.loads, TIDIED.read_text().splitlines())}
    rng, out = random.Random(1), []
    for r in short_texts(rows):
        if r["split"] == split:
            new = tidied.get(r["text"], "")
            versions = dict(plain=r["text"], messy=messy(r["text"], rng, FILLERS["test" if split == "test" else "train"]))
            if new and light(r["text"], new):
                versions["tidied"] = new
            out += [dict(r, text=t, era="casual", version=v) for v, t in versions.items()]
    return out


@torch.inference_mode()
def main():
    from .paraphraser import load_writer

    tok, lm = load_writer()
    done = {json.loads(l)["old"] for l in TIDIED.read_text().splitlines()} if TIDIED.exists() else set()
    todo = sorted((r["text"] for r in short_texts(load()) if r["text"] not in done), key=len)
    todo = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    random.Random(0).shuffle(todo)
    with TIDIED.open("a") as f:
        for n, part in enumerate(todo, 1):
            chats = [tok.apply_chat_template([{"role": "user", "content": TIDY + t}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False) for t in part]
            enc = tok(chats, return_tensors="pt", padding=True, add_special_tokens=False)
            longest = max(len(tok(t)["input_ids"]) for t in part)
            out = lm.generate(**enc, do_sample=True, temperature=0.7, top_p=0.95, max_new_tokens=int(longest * 1.25) + 10)
            for old, new in zip(part, tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
                f.write(json.dumps(dict(old=old, new=clean(new))) + "\n")
            f.flush()
            print(f"tidied {n}/{len(todo)} batches", flush=True)


if __name__ == "__main__":
    main()
