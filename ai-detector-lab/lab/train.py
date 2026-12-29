"""Train the detector step by step.

  python -m lab.train signals      GPT-2 signals for every text (resumable)
  python -m lab.train classifier   fine-tune DeBERTa-v3-small
  python -m lab.train essays       extra round on essays and research papers
  python -m lab.train supplementals  round on college application writing
  python -m lab.casual             tidy short texts with a small language model (about an hour)
  python -m lab.train casual       last round, so messy or tidy typing gives nothing away
  python -m lab.train fit          fit the simple heads, combiner, threshold

`signals` and `classifier` don't depend on each other, so they can run at the
same time. `python -m lab.train` runs everything, `lab.casual` included.

Heads learn from `train`. The combiner and the threshold are fitted on `calib`,
which the heads never saw. `test` is only used by evaluate.py.
"""
import argparse
import json
import pickle
import random
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .casual import casual_rows, main as tidy
from .data import load
from .detector import TRAINED, Combiner, classifier_probs, load_classifier, sentence_score
from .models import CACHE, fast_bf16
from .signal_cache import cached

BASE = "microsoft/deberta-v3-small"  # pre-trained ELECTRA-style, the method Originality.ai describes
SEED, EPOCHS, BATCH, LR, MAX_TOKENS = 0, 2, 16, 3e-5, 320
ESSAY_LR, REPLAY = 1.5e-5, 800  # older texts mixed in, so the essay round does not erase them
SIMPLE_HEAD_TEXTS = 500  # per era; these heads have only a handful of weights
MAX_FPR = 0.05


def split(rows, name):
    return [r for r in rows if r["split"] == name]


def simple_head_rows(rows):
    train = [r for r in split(rows, "train") if r["era"] != "supplemental"]
    random.Random(SEED).shuffle(train)
    return [r for era in (2023, 2026, "academic") for r in [x for x in train if x["era"] == era][:SIMPLE_HEAD_TEXTS]]


def signals(rows):
    todo = split(rows, "test") + split(rows, "calib") + simple_head_rows(rows)
    cached([r["text"] for r in todo], verbose=True)


def batches(lengths, rng):
    """Shuffled batches of similar-length texts, so little time goes on padding."""
    order = rng.permutation(len(lengths))
    out = []
    for i in range(0, len(order), BATCH * 20):
        block = sorted(order[i:i + BATCH * 20], key=lambda j: lengths[j])
        out += [block[k:k + BATCH] for k in range(0, len(block), BATCH)]
    random.Random(int(rng.integers(1 << 30))).shuffle(out)
    return out


def classifier(rows):
    fine_tune([r for r in split(rows, "train") if r["era"] != "academic"], BASE, LR, EPOCHS)


def essays(rows):
    train = [r for r in split(rows, "train") if r["era"] != "supplemental"]
    random.Random(SEED).shuffle(train)
    old = [r for r in train if r["era"] != "academic"][:REPLAY]
    fine_tune([r for r in train if r["era"] == "academic"] + old, TRAINED / "classifier", ESSAY_LR, 2)


def supplementals(rows):
    """Real college essays were missing from training, so the detector took any polished essay for AI."""
    train = split(rows, "train")
    random.Random(SEED).shuffle(train)
    new = [r for r in train if r["era"] == "supplemental"]
    papers = [r for r in train if r["era"] == "academic"][:600]
    older = [r for r in train if r["era"] in (2023, 2026)][:300]
    fine_tune(new * 2 + papers + older, TRAINED / "classifier", ESSAY_LR, 2)


def casual(rows):
    """The detector took messy typing for human and tidy short texts for AI."""
    tidy()  # skips texts that are already done
    train = split(rows, "train")
    random.Random(SEED + 1).shuffle(train)
    pick = lambda eras, n: [r for r in train if r["era"] in eras][:n]
    fine_tune(casual_rows(rows, "train") + pick({"supplemental"}, 200) + pick({"academic"}, 350) + pick({2023, 2026}, 450),
              TRAINED / "classifier", ESSAY_LR, 2)


def fine_tune(train, base, lr, epochs):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    tok = AutoTokenizer.from_pretrained(base, cache_dir=str(CACHE / "hf"))
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=2, cache_dir=str(CACHE / "hf")).float().train()
    enc = [tok(r["text"], truncation=True, max_length=MAX_TOKENS)["input_ids"] for r in train]
    y = np.array([r["label"] for r in train])
    weight = torch.tensor([len(y) / (2 * (y == c).sum()) for c in (0, 1)], dtype=torch.float)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    plan = [b for _ in range(epochs) for b in batches([len(e) for e in enc], rng)]
    total = len(plan)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / (0.1 * total), max(0.0, (total - s) / (0.9 * total))))
    start, recent = time.time(), []
    for step, idx in enumerate(plan, 1):
        batch = tok.pad({"input_ids": [enc[i] for i in idx]}, return_tensors="pt")
        with torch.autocast("cpu", torch.bfloat16, enabled=fast_bf16()):
            logits = model(**batch).logits
        loss = loss_fn(logits.float(), torch.tensor(y[idx]))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        recent.append(loss.item())
        if step % 20 == 0 or step == total:
            print(f"step {step}/{total} loss {np.mean(recent[-20:]):.3f} {time.time() - start:.0f}s", flush=True)
        if step % 100 == 0 or step == total:
            model.save_pretrained(TRAINED / "classifier")
            tok.save_pretrained(TRAINED / "classifier")


def linear():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))


def fit(rows):
    train, calib = simple_head_rows(rows), split(rows, "calib") + casual_rows(rows, "calib")
    sig, sig_cal = cached([r["text"] for r in train]), cached([r["text"] for r in calib])
    doc = linear().fit([d for d, _ in sig], [r["label"] for r in train])
    pairs = [(s["feats"], r["label"]) for r, (_, table) in zip(train, sig) for s in table]
    sentence = linear().fit([p[0] for p in pairs], [p[1] for p in pairs])

    labels = np.array([r["label"] for r in calib])
    heads = np.column_stack([
        doc.predict_proba([d for d, _ in sig_cal])[:, 1],
        classifier_probs([r["text"] for r in calib], *load_classifier()),
        [sentence_score(table, sentence)[0] for _, table in sig_cal]])
    combiner = Combiner().fit(heads, labels)
    threshold = float(np.quantile(combiner.score(heads[labels == 0]), 1 - MAX_FPR, method="higher"))
    (TRAINED / "heads.pkl").write_bytes(pickle.dumps(
        dict(doc=doc, sentence=sentence, combiner=combiner, threshold=threshold)))
    print(json.dumps(dict(weights=combiner.weights.round(3).tolist(), threshold=round(threshold, 3))))


def main():
    steps = dict(signals=signals, classifier=classifier, essays=essays, supplementals=supplementals,
                 casual=casual, fit=fit)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", nargs="?", choices=list(steps))
    ap.add_argument("--threads", type=int, help="CPU threads for this step")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    TRAINED.mkdir(parents=True, exist_ok=True)
    rows = load()
    for name in [args.step] if args.step else steps:
        steps[name](rows)


if __name__ == "__main__":
    main()
