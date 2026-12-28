"""Train the three heads, then the combiner. Roughly 10-20 minutes on a CPU.

Heads learn from `train`. The combiner and the decision threshold are fitted on
`calib`, which the heads never saw. `test` is only touched by evaluate.py.
"""
import argparse
import json
import pickle
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import load
from .detector import TRAINED, Combiner, classifier_probs, sentence_score
from .models import load_gpt2, model_dir
from .signals import document_features, sentence_table, token_stats

SEED, EPOCHS, BATCH, LR = 0, 3, 16, 3e-5
MAX_FPR = 0.05


def linear():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))


def train_classifier(rows):
    from transformers import RobertaForSequenceClassification, RobertaTokenizerFast

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    base = model_dir("distilroberta-base")
    tok = RobertaTokenizerFast.from_pretrained(base)
    model = RobertaForSequenceClassification.from_pretrained(base, num_labels=2).train()
    y = np.array([r["label"] for r in rows])
    weight = torch.tensor([len(y) / (2 * (y == c).sum()) for c in (0, 1)], dtype=torch.float)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total = EPOCHS * (len(rows) // BATCH + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / (0.1 * total), max(0.0, (total - s) / (0.9 * total))))
    step, start = 0, time.time()
    for epoch in range(EPOCHS):
        for idx in np.array_split(rng.permutation(len(rows)), len(rows) // BATCH + 1):
            enc = tok([rows[i]["text"] for i in idx], truncation=True, max_length=256,
                      padding=True, return_tensors="pt")
            loss = loss_fn(model(**enc).logits, torch.tensor(y[idx]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 20 == 0:
                print(f"epoch {epoch + 1} step {step}/{total} loss {loss.item():.3f} "
                      f"{time.time() - start:.0f}s", flush=True)
    model.eval()
    model.save_pretrained(TRAINED / "classifier")
    tok.save_pretrained(TRAINED / "classifier")
    return tok, model


def saved_classifier():
    from transformers import RobertaForSequenceClassification, RobertaTokenizerFast

    folder = TRAINED / "classifier"
    return (RobertaTokenizerFast.from_pretrained(folder),
            RobertaForSequenceClassification.from_pretrained(folder).eval())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reuse-classifier", action="store_true", help="skip the slow transformer step")
    args = ap.parse_args()
    rows = load()
    train = [r for r in rows if r["split"] == "train"]
    calib = [r for r in rows if r["split"] == "calib"]
    TRAINED.mkdir(parents=True, exist_ok=True)

    lm_tok, lm = load_gpt2("gpt2")
    stats = {k: token_stats([r["text"] for r in part], lm_tok, lm)
             for k, part in (("train", train), ("calib", calib))}

    doc = linear().fit([document_features(r["text"], s) for r, s in zip(train, stats["train"])],
                       [r["label"] for r in train])
    X, y = [], []
    for r, s in zip(train, stats["train"]):
        for row in sentence_table(r["text"], s):
            X.append(row["feats"]); y.append(r["label"])
    sentence = linear().fit(X, y)
    tok, clf = saved_classifier() if args.reuse_classifier else train_classifier(train)

    texts, labels = [r["text"] for r in calib], np.array([r["label"] for r in calib])
    heads = np.column_stack([
        doc.predict_proba([document_features(t, s) for t, s in zip(texts, stats["calib"])])[:, 1],
        classifier_probs(texts, tok, clf),
        [sentence_score(sentence_table(t, s), sentence)[0] for t, s in zip(texts, stats["calib"])]])
    combiner = Combiner().fit(heads, labels)
    human = combiner.score(heads[labels == 0])
    threshold = float(np.quantile(human, 1 - MAX_FPR, method="higher"))
    (TRAINED / "heads.pkl").write_bytes(pickle.dumps(
        dict(doc=doc, sentence=sentence, combiner=combiner, threshold=threshold)))
    print(json.dumps(dict(head_scales=[round(float(m.coef_[0, 0]), 3) for m in combiner.scales], threshold=threshold)))


if __name__ == "__main__":
    main()
