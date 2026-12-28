"""Full rewrites from a small open language model, with fact checks.

Qwen2.5-1.5B-Instruct (Apache 2.0) writes several versions. A version is thrown
out if it changes numbers, drops names, drifts in meaning, or changes length a
lot. The checks catch many mistakes, not all: still read the result.
"""
import os
import re

import torch

from .data import clean
from .models import CACHE, fast_bf16

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain HTTPS downloads work behind more firewalls

WRITER = "Qwen/Qwen2.5-1.5B-Instruct"
MEANING = "sentence-transformers/all-MiniLM-L6-v2"
MIN_SIMILARITY = 0.80
PROMPT = ("Rewrite the text below in your own words, the way a person would casually but clearly write it. "
          "Mix short and long sentences and use plain, specific words. Keep every fact, name and number, "
          "keep the same point of view, and add nothing new. The text may start or stop mid-sentence; "
          "that is fine. Reply with the rewritten text only.\n\nText:\n")


def numbers(text):
    return sorted(n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text))


def names(text):
    """Capitalised words that are not simply starting a sentence."""
    return set(re.findall(r"(?<=[a-z,;] )[A-Z][A-Za-z]+", text)) - {"I"}


def keeps_facts(old, new):
    kept = names(old)
    ratio = len(new.split()) / max(len(old.split()), 1)
    return (numbers(old) == numbers(new) and 0.7 <= ratio <= 1.35
            and all(n.lower() in new.lower() for n in kept)
            and all(n.lower() in old.lower() for n in names(new)))


class Paraphraser:
    def __init__(self, writer=WRITER):
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

        folder = str(CACHE / "hf")
        self.tok = AutoTokenizer.from_pretrained(writer, cache_dir=folder, padding_side="left")
        self.lm = AutoModelForCausalLM.from_pretrained(
            writer, cache_dir=folder, dtype=torch.bfloat16 if fast_bf16() else torch.float32).eval()
        self.sim_tok = AutoTokenizer.from_pretrained(MEANING, cache_dir=folder)
        self.sim = AutoModel.from_pretrained(MEANING, cache_dir=folder).eval()

    @torch.inference_mode()
    def similarity(self, text, others):
        enc = self.sim_tok([text] + others, padding=True, truncation=True, max_length=256, return_tensors="pt")
        hidden = self.sim(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1)
        v = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1)
        return (v[1:] @ v[0]).tolist()

    @torch.inference_mode()
    def candidates(self, text, n=6, seed=0):
        """Up to n rewrites that pass every check, as (text, similarity)."""
        torch.manual_seed(seed)
        chat = self.tok.apply_chat_template([{"role": "user", "content": PROMPT + text}],
                                            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        enc = self.tok(chat, return_tensors="pt", add_special_tokens=False)
        length = len(self.tok(text)["input_ids"])
        out = self.lm.generate(**enc, do_sample=True, temperature=1.0, top_p=0.95, num_return_sequences=n,
                               max_new_tokens=int(length * 1.5) + 20)
        new = [clean(t) for t in self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
        new = [t for t in dict.fromkeys(new) if t and keeps_facts(text, t)]
        if not new:
            return []
        return [(t, s) for t, s in zip(new, self.similarity(text, new)) if s >= MIN_SIMILARITY]
