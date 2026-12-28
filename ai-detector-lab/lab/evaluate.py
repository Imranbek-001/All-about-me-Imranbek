"""Test the detector and the humanizer on held-out text.

  python -m lab.evaluate detect                     detector accuracy tables
  python -m lab.evaluate rewrite --shard 0/2        rewrite AI texts (slow, resumable)
  python -m lab.evaluate judge                      who still catches the rewrites?

The humanizer searches against the mini detector, so beating that one proves
little. `judge` also asks detectors it never saw: TMR, a public RoBERTa detector
trained on other data, and Fast-DetectGPT's score on GPT-2 Medium.
"""
import argparse
import json
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .data import HF, _fetch, clean, load
from .detector import HEADS, TRAINED, Detector, classifier_probs, load_classifier, logit, sentence_score
from .models import CACHE, load_gpt2
from .signal_cache import cached
from .signals import curvature, token_stats

REWRITES = CACHE / "rewrites"
BENCH = f"{HF}/wasitaigeneratedcom/ai-detector-benchmark-2026-09/resolve/main/data/benchmark.parquet"


def rate(hits):
    """Share and a 95% Wilson interval, as percentages."""
    n, p, z = len(hits), float(np.mean(hits)), 1.96
    mid, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    lo, hi = [100 * (v / (1 + z * z / n)) for v in (mid - half, mid + half)]
    return dict(pct=round(100 * p, 1), low=round(max(lo, 0), 1), high=round(min(hi, 100), 1), n=n)


def head_table(det, texts):
    sig = cached(texts, det.lm_tok, det.lm, verbose=True)
    return np.column_stack([det.doc_model.predict_proba([d for d, _ in sig])[:, 1],
                            classifier_probs(texts, det.clf_tok, det.clf),
                            [sentence_score(t, det.sent_model)[0] for _, t in sig]])


def detect(args):
    det, out = Detector(), {}
    rows = load()
    calib = [r for r in rows if r["split"] == "calib"]
    human_cal = head_table(det, [r["text"] for r in calib if r["label"] == 0])
    cuts = np.quantile(human_cal, 0.95, axis=0, method="higher")
    for era in (2023, 2026):
        test = [r for r in rows if r["split"] == "test" and r["era"] == era]
        y = np.array([r["label"] for r in test])
        heads = head_table(det, [r["text"] for r in test])
        score = det.combiner.score(heads)
        table = {n: (heads[:, i], cuts[i]) for i, n in enumerate(HEADS)} | {"combined": (score, det.threshold)}
        out[str(era)] = {n: dict(auroc=round(float(roc_auc_score(y, s)), 3), ai_caught=rate(s[y == 1] >= t),
                                 humans_flagged=rate(s[y == 0] >= t)) for n, (s, t) in table.items()}
        for key in ("domain", "generator"):
            for v in sorted({r[key] for r in test}):
                for label, name in ((1, "ai_caught"), (0, "humans_flagged")):
                    hit = [s >= det.threshold for s, r in zip(score, test) if r[key] == v and r["label"] == label]
                    if hit:
                        out[str(era)].setdefault(f"{key}:{v}", {})[name] = rate(hit)

    # Texts the real detectors were run on (September 2026), by another company.
    import pandas as pd

    b = pd.read_parquet(_fetch(BENCH, CACHE / "data2026" / "benchmark.parquet"))
    b = b[(b.lang == "en") & b.text.notna() & (b.words >= 40)].copy()
    first = [" ".join(clean(t).split()[:250]) for t in b.text]
    b["mini"] = det.combiner.score(head_table(det, first)) >= det.threshold
    b["kind"] = b.group.str.split("/").str[0]
    out["benchmark"] = {}
    for kind, g in b.groupby("kind"):
        res = {"mini_all_texts": rate(g.mini)}
        same = g[g.gptzero_label.notna()]
        if len(same):
            res |= {"same_texts_mini": rate(same.mini), "same_texts_gptzero": rate(same.gptzero_label == "ai"),
                    "same_texts_zerogpt": rate(same.zerogpt_label == "ai")}
        out["benchmark"][kind] = res
    raw = b[b.kind == "ai_raw"]
    out["benchmark_by_vendor"] = {v: rate(g.mini) for v, g in raw.groupby("vendor")}
    out["benchmark_newest"] = {m: rate(g.mini) for m, g in raw.groupby("generator") if len(g) >= 15}
    (TRAINED / "detect.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def pool(det, count):
    """AI test texts the detector catches, balanced across eras and models."""
    test = [r for r in load() if r["split"] == "test" and r["label"] == 1 and r["generator"] != "davinci"
            and len(r["text"].split()) >= 80]
    score = det.combiner.score(head_table(det, [r["text"] for r in test]))
    groups = defaultdict(list)
    for i in np.random.default_rng(0).permutation(len(test)):
        if score[i] >= det.threshold:
            groups[test[i]["generator"]].append(test[i])
    picked = []
    while len(picked) < count and any(groups.values()):
        for g in sorted(groups):
            if groups[g] and len(picked) < count:
                picked.append(groups[g].pop())
    return picked


def rewrite(args):
    from .humanizer import Humanizer
    from .paraphraser import Paraphraser

    part, parts = map(int, args.shard.split("/"))
    det = Detector()
    REWRITES.mkdir(exist_ok=True)
    path = REWRITES / f"{part}of{parts}.jsonl"
    done = {json.loads(l)["before"] for l in path.read_text().splitlines()} if path.exists() else set()
    hum = Humanizer(det, paraphraser=Paraphraser())
    with path.open("a") as f:
        for r in pool(det, args.count)[part::parts]:
            if r["text"] in done:
                continue
            d = hum.rewrite(r["text"])
            f.write(json.dumps(dict(before=r["text"], after=d.text, generator=r["generator"], domain=r["domain"],
                                    score=[d.before, d.after], changed=d.changed, edits=d.edits)) + "\n")
            f.flush()
            print(f"{r['generator']} {d.before:.2f} -> {d.after:.2f} {d.edits[:1]}", flush=True)


def judge(args):
    det = Detector()
    done = [json.loads(l) for p in sorted(REWRITES.glob("*.jsonl")) for l in p.read_text().splitlines()]
    humans = [r["text"] for r in load() if r["split"] == "calib" and r["label"] == 0]
    judges = {"mini_detector": (lambda ts: det.score(ts), det.threshold)}

    tmr = load_classifier(args.tmr)
    fn = lambda ts: logit(classifier_probs(ts, *tmr))
    judges["unseen_tmr"] = (fn, np.quantile(fn(humans), 0.95, method="higher"))
    tok, lm = load_gpt2("gpt2-medium")
    fn = lambda ts: np.array([curvature(s) for s in token_stats(ts, tok, lm)])
    judges["unseen_curvature_gpt2_medium"] = (fn, np.quantile(fn(humans[::3]), 0.95, method="higher"))

    out = dict(texts=len(done), paraphrased=sum("paraphrased" in d["edits"] for d in done))
    for name, (fn, cut) in judges.items():
        old, new = fn([d["before"] for d in done]) >= cut, fn([d["after"] for d in done]) >= cut
        out[name] = dict(before=rate(old), after=rate(new), slipped_past=rate(~new[old]) if old.any() else None)
    (TRAINED / "judge.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["detect", "rewrite", "judge"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--tmr", default="Oxidane/tmr-ai-text-detector", help="model id or local folder")
    ap.add_argument("--threads", type=int)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    dict(detect=detect, rewrite=rewrite, judge=judge)[args.step](args)


if __name__ == "__main__":
    main()
