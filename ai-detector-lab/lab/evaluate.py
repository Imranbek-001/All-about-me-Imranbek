"""Score the detector and the humanizer on held-out text.

The humanizer searches against the mini detector, so beating that one proves
little. Two unseen detectors are the fairer check:
  * Fast-DetectGPT's curvature score on GPT-2 Medium, a larger model
  * a TF-IDF word/character classifier, with no language model at all
"""
import argparse
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline, make_union

from .data import load
from .detector import HEADS, TRAINED, Detector
from .models import load_gpt2
from .signals import curvature, token_stats


def threshold_at(human_scores, fpr=0.05):
    return float(np.quantile(human_scores, 1 - fpr, method="higher"))


def report(scores, labels, threshold):
    flagged = scores >= threshold
    return dict(auroc=round(float(roc_auc_score(labels, scores)), 3),
                ai_caught=round(float(flagged[labels == 1].mean()), 3),
                humans_wrongly_flagged=round(float(flagged[labels == 0].mean()), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--humanize", type=int, default=40, help="how many AI test texts to rewrite")
    ap.add_argument("--paraphrase", action="store_true", help="also test full rewrites (slow)")
    ap.add_argument("--out", default=str(TRAINED / "results.json"))
    args = ap.parse_args()

    rows = load()
    part = {s: [r for r in rows if r["split"] == s] for s in ("train", "calib", "test")}
    texts = {s: [r["text"] for r in p] for s, p in part.items()}
    y = {s: np.array([r["label"] for r in p]) for s, p in part.items()}
    det = Detector()
    results = {}

    heads_cal, heads = det.head_scores(texts["calib"]), det.head_scores(texts["test"])
    for i, name in enumerate(HEADS):
        results[name] = report(heads[:, i], y["test"], threshold_at(heads_cal[y["calib"] == 0, i]))
    combined = det.score(texts["test"])
    results["combined"] = report(combined, y["test"], det.threshold)
    for key in ("domain", "generator"):
        for value in sorted({r[key] for r in part["test"]}):
            pick = np.array([r[key] == value for r in part["test"]])
            ai, human = pick & (y["test"] == 1), pick & (y["test"] == 0)
            results[f"{key}:{value}"] = {
                k: round(float((combined[m] >= det.threshold).mean()), 3)
                for k, m in (("ai_caught", ai), ("humans_wrongly_flagged", human)) if m.any()}

    med_tok, med = load_gpt2("gpt2-medium")
    curv = lambda ts: np.array([curvature(s) for s in token_stats(ts, med_tok, med, batch_size=4)])
    tfidf = make_pipeline(make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2),
                                     TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2)),
                          LogisticRegression(class_weight="balanced", C=10, max_iter=2000)).fit(texts["train"], y["train"])
    word = lambda ts: tfidf.predict_proba(ts)[:, 1]
    unseen = {}
    for name, fn in (("unseen_curvature_gpt2_medium", curv), ("unseen_tfidf", word)):
        t = threshold_at(fn(texts["calib"])[y["calib"] == 0])
        unseen[name] = (fn, t)
        results[name] = report(fn(texts["test"]), y["test"], t)
    print(json.dumps(results, indent=1), flush=True)

    if args.humanize:
        from .humanizer import Humanizer

        pool = [r for r, s in zip(part["test"], combined)
                if r["label"] == 1 and s >= det.threshold and r["generator"] != "davinci"]
        pool = [pool[i] for i in np.random.default_rng(0).permutation(len(pool))[:args.humanize]]
        old = [r["text"] for r in pool]
        methods = {"small_edits": Humanizer(det)}
        if args.paraphrase:
            from .paraphraser import Paraphraser

            methods["paraphrase"] = Humanizer(det, paraphraser=Paraphraser())
        checks = {"mini_detector": (det.score, det.threshold), **unseen}
        rate = lambda texts: {n: round(float((fn(texts) >= t).mean()), 3) for n, (fn, t) in checks.items()}
        results["humanizer_flag_rate"] = {"texts": len(old), "before": rate(old)}
        results["examples"] = {}
        for method, hum in methods.items():
            done = []
            for i, t in enumerate(old):
                done.append(hum.rewrite(t))
                print(f"{method} {i + 1}/{len(old)} {done[-1].before:.2f} -> {done[-1].after:.2f} "
                      f"changed {done[-1].changed:.0%}", flush=True)
            results["humanizer_flag_rate"][method] = dict(
                rate([d.text for d in done]),
                median_words_changed=round(float(np.median([d.changed for d in done])), 3),
                paraphrase_accepted=sum("paraphrased" in d.edits for d in done))
            results["examples"][method] = [dict(before=o, after=d.text, edits=d.edits, score=[d.before, d.after])
                                           for o, d in zip(old, done)]
        print(json.dumps(results["humanizer_flag_rate"], indent=1))
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
