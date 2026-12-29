"""Full rewrites from a small open language model, with meaning checks.

The model writes several versions of a few sentences. A version is thrown out if
it changes numbers, drops names, changes length a lot, reads much less naturally
than the original, or has a sentence the original does not support (and the other
way round). The checks catch many mistakes, not all: still read the result.
"""
import os
import re

import torch

from .data import clean
from .meaning import MeaningCheck
from .models import CACHE, fast_bf16

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain HTTPS downloads work behind more firewalls

WRITER = "Qwen/Qwen3.5-2B"  # Apache 2.0; LFM3-1.7B wrote odder sentences in the same trial
MEANING = "sentence-transformers/all-MiniLM-L6-v2"
MIN_SIMILARITY = 0.75
MIN_SUPPORT = 0.80  # worst sentence, see meaning.py
MAX_ODDNESS = 1.0   # how much less likely (nats per token) than the original the writer finds it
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


def load_writer(writer=WRITER):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    folder = str(CACHE / "hf")
    tok = AutoTokenizer.from_pretrained(writer, cache_dir=folder, padding_side="left")
    return tok, AutoModelForCausalLM.from_pretrained(
        writer, cache_dir=folder, dtype=torch.bfloat16 if fast_bf16() else torch.float32).eval()


class Paraphraser:
    def __init__(self, writer=WRITER):
        from transformers import AutoModel, AutoTokenizer

        folder = str(CACHE / "hf")
        self.tok, self.lm = load_writer(writer)
        self.sim_tok = AutoTokenizer.from_pretrained(MEANING, cache_dir=folder)
        self.sim = AutoModel.from_pretrained(MEANING, cache_dir=folder).eval()
        self.meaning = MeaningCheck()

    @torch.inference_mode()
    def similarity(self, text, others):
        enc = self.sim_tok([text] + others, padding=True, truncation=True, max_length=256, return_tensors="pt")
        hidden = self.sim(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1)
        v = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1)
        return (v[1:] @ v[0]).tolist()

    @torch.inference_mode()
    def surprise(self, texts):
        """Average nats per token under the writing model: clumsy text scores high."""
        enc = self.tok(texts, padding=True, return_tensors="pt")
        logp = self.lm(**enc).logits[:, :-1].float().log_softmax(-1)
        got = logp.gather(-1, enc["input_ids"][:, 1:, None])[..., 0]
        mask = enc["attention_mask"][:, 1:] * enc["attention_mask"][:, :-1]
        return (-(got * mask).sum(1) / mask.sum(1)).tolist()

    @torch.inference_mode()
    def candidates(self, text, n=8, seed=0):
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
        kept = [(t, s) for t, s in zip(new, self.similarity(text, new)) if s >= MIN_SIMILARITY]
        support = self.meaning.scores(text, [t for t, _ in kept]) if kept else []
        kept = [k for k, m in zip(kept, support) if m >= MIN_SUPPORT]
        if not kept:
            return []
        odd = self.surprise([text] + [t for t, _ in kept])
        return [k for k, o in zip(kept, odd[1:]) if o <= odd[0] + MAX_ODDNESS]
