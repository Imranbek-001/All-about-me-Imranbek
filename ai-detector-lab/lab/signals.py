"""Language-model signals: how predictable is this text to GPT-2?"""
import re

import numpy as np
import torch

MAX_TOKENS = 512
_ABBREV = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|St|Prof|vs|etc|e\.g|i\.e)\.$")


def sentence_spans(text):
    """Character spans of sentences. Simple on purpose, no downloads needed."""
    spans, start = [], 0
    for m in re.finditer(r"[.!?]+[\"')\]]*(?=\s)", text):
        if _ABBREV.search(text[start:m.end()]):
            continue
        if len(text[start:m.end()].split()) < 3:
            continue
        spans.append((start, m.end()))
        start = m.end() + 1
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


@torch.inference_mode()
def token_stats(texts, tokenizer, model, batch_size=8):
    """Per token: surprisal, expected surprisal, its variance, rank, char span."""
    out = [None] * len(texts)
    head = model.lm_head.weight.float().T
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        encs = [tokenizer(texts[i], truncation=True, max_length=MAX_TOKENS,
                          return_offsets_mapping=True) for i in idx]
        width = max(len(e["input_ids"]) for e in encs) + 1
        ids = torch.full((len(idx), width), 50256)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for r, e in enumerate(encs):
            n = len(e["input_ids"])
            ids[r, 1:n + 1] = torch.tensor(e["input_ids"], dtype=torch.long)  # position 0 = <|endoftext|>
            mask[r, :n + 1] = 1
        hidden = model.transformer(ids, attention_mask=mask).last_hidden_state.float()
        for r, (i, e) in enumerate(zip(idx, encs)):
            n = len(e["input_ids"])
            # The vocabulary step stays in float32 (bfloat16 is too coarse for
            # these logits) and runs one text at a time, which is much faster
            # than filling gigabytes of memory per batch.
            logp = torch.log_softmax(hidden[r, :n] @ head, -1)
            ll = logp.gather(-1, ids[r, 1:n + 1].unsqueeze(-1))
            rank = (logp > ll).sum(-1)
            p = logp.exp()
            mean = torch.einsum("tv,tv->t", p, logp)
            var = torch.einsum("tv,tv,tv->t", p, logp, logp) - mean.square()
            out[i] = dict(nll=-ll[:, 0].numpy(), exp_nll=-mean.numpy(), var=var.numpy(), rank=rank.numpy(),
                          spans=np.array(e["offset_mapping"]).reshape(-1, 2))
    return out


def curvature(s, sel=slice(None)):
    """Fast-DetectGPT's analytic score. Higher = more machine-like."""
    v = s["var"][sel].sum()
    return float((s["exp_nll"][sel].sum() - s["nll"][sel].sum()) / np.sqrt(v)) if v > 0 else 0.0


def sentence_table(text, s, min_tokens=4):
    rows = []
    for a, b in sentence_spans(text):
        sel = (s["spans"][:, 0] >= max(a - 1, 0)) & (s["spans"][:, 1] <= b)
        if sel.sum() >= min_tokens:
            rows.append(dict(span=(a, b), words=len(text[a:b].split()),
                             feats=[s["nll"][sel].mean(), s["nll"][sel].std(),
                                    curvature(s, sel) / np.sqrt(sel.sum()),
                                    (s["rank"][sel] < 10).mean(),
                                    np.log(sel.sum())]))
    return rows


def document_features(text, s):
    """Perplexity and burstiness, the two ideas GPTZero launched with."""
    sents = sentence_table(text, s)
    per_sentence = np.array([r["feats"][0] for r in sents]) if sents else s["nll"].mean(keepdims=True)
    lengths = np.array([r["words"] for r in sents]) if sents else np.array([len(text.split())])
    return [s["nll"].mean(),                       # log-perplexity
            per_sentence.std(),                    # burstiness across sentences
            per_sentence.max(),                    # most surprising sentence
            s["nll"].std(),                        # burstiness across tokens
            lengths.std() / max(lengths.mean(), 1),  # sentence length variety
            curvature(s),                          # Fast-DetectGPT
            np.log(len(s["nll"]))]
