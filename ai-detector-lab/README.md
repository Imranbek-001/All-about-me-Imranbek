# AI detector lab

A learning project: a mini AI-text detector modelled on GPTZero, Originality.ai and ZeroGPT, with tips on which sentences sound like AI and how to fix them. A writing coach finds generic sentences. An automatic humanizer was tried too, and mostly failed.

The three companies' code and models are private. Each part here imitates what the company has said publicly. **It is not their software, and its scores do not predict theirs.**

## The detector

| Part | Modelled on | What it does |
|---|---|---|
| Predictability | GPTZero's original method | GPT-2 measures perplexity (how surprising the words are) and burstiness (how much that varies). Also uses the open-source Fast-DetectGPT curvature score. |
| Classifier | Originality.ai | DeBERTa-v3-small, a BERT-family transformer, fine-tuned on human and AI text |
| Sentences | ZeroGPT's visible output | Scores each sentence and reports the overall AI share. ZeroGPT publishes no technical details, so this is the loosest match. |

The three scores are calibrated separately, then combined with weights that can't go negative. It also reports invisible characters and look-alike letters.

## Results on held-out text

Trained on 2023 and 2026 AI text, essays, research papers and college application writing. Full numbers with ranges are in `results/detect.json`.

| Test texts | AI caught | Humans wrongly flagged |
|---|---|---|
| Reddit stories and explanations, seven 2026 models | 98.6% of 579 | 0.7% of 579 |
| Essays, papers and reference writing | 91.7% of 180 | 2.5% of 241 |
| Older set (GPT-3 to GPT-4) | 77.1% of 223 | **16.2%** of 99 |
| Real college application essays | - | 2 of 35 |

On texts that a [September 2026 benchmark](https://huggingface.co/datasets/wasitaigeneratedcom/ai-detector-benchmark-2026-09) also ran through the real detectors:

| Share called AI | Texts | This | GPTZero | ZeroGPT |
|---|---|---|---|---|
| Plain AI | 196 | 80.1% | 60.2% | 23.5% |
| Paraphrased AI | 46 | 76.1% | 23.9% | 6.5% |
| "Humanized" AI | 286 | 27.3% | 24.1% | 1.7% |
| Human (should be 0) | 76 | 6.6% | 0% | 0% |

- **This is not a fair win.** This detector trained on other texts from the same benchmark, and it accuses more humans.
- An earlier round flagged 34 of 70 real college essays, because every college essay it had trained on was AI. Half of the real ones now go to training and the threshold, and the other half are the 35 above.
- The AI supplementals in `data/` come from only two models, so results on them say little about others.

## The humanizer (stopped)

Rewriting AI text automatically did not work well enough to continue. The results stay here for the record.

By default, a small open language model (Qwen3.5-2B) rewrites the text two or three sentences at a time. Rewrites that change numbers, drop names, or add, lose or garble a sentence are thrown out, though the checks still miss mistakes.

Share of 60 AI texts flagged before and after a full rewrite. The texts come from 48 generators and were picked because the mini detector caught them, so its "before" is 100% by design (ranges in `results/humanize.json`):

| Detector | Before | After |
|---|---|---|
| Mini detector (the one it searches against) | 100% | 83.3% |
| Unseen: [TMR](https://huggingface.co/Oxidane/tmr-ai-text-detector), an open classifier | 31.7% | 16.7% |
| Unseen: Fast-DetectGPT score on GPT-2 Medium | 11.7% | 1.7% |

**It does not beat the detector, and it damages the text.** The typical score only moved from 0.95 to 0.92.

- The two unseen detectors missed most of these texts before any rewriting, so their drops rest on 19 and 7 texts. They are not stand-ins for GPTZero or ZeroGPT, which were not run on these 60.
- In excerpts from 20 random rewrites, at least 8 had a broken sentence or a changed meaning, such as "mainstream theaters" becoming "thickets". That was one reader's count, not a formal rating.

With `--small-edits` it skips that model and searches for small edits that lower the detector's score: plainer phrases, contractions, joined or split sentences, and synonyms checked by a language model. It leaves names, numbers and quotes alone.

Share of 40 AI texts flagged before and after **small edits only** (measured with the first version of the detector):

| Detector | Before | After |
|---|---|---|
| Mini detector (the one it searches against) | 100% | 95% |
| Unseen: Fast-DetectGPT score on GPT-2 Medium | 50% | 40% |
| Unseen: TF-IDF word classifier | 90% | 92.5% |

**Small edits mostly fail.** A looser version lowered scores more, but changed facts ("millions of years" became "billions"), so those swaps are blocked. Read every rewrite before using it.

### Messy and tidy typing

The detector used to take messy typing for human and tidy short texts for AI. A last training round shows it both versions of the same texts. It helped, but did not solve it (45 to 200 words, ranges in `results/casual.json`):

| Short held-out texts | Before | After |
|---|---|---|
| AI text typed messily, caught (35) | 62.9% | 74.3% |
| Human text lightly tidied by a language model, wrongly flagged (66) | 13.6% | 9.1% |
| Untouched human text, wrongly flagged (70) | 0% | 0% |

These changes are only four and three texts. Short personal stories that were tidied can still be flagged.

## Which sentences sound like AI?

When `detect` flags a text, it lists the sentences that look most like AI, a likely reason, and a fix: formal words, announced lessons, balanced pairs, lists of three, trailing "-ing" phrases, or no real detail. In 96 mixed essays, where human and AI parts take turns, its ranking scored 0.79 inside an essay (0.5 is guessing, 1.0 is perfect). The reasons come from a hand-written list, not from the model. They are pointers, not proof.

## The coach

Instead of rewriting, `coach` points at generic sentences. It suggests cutting the ones with nothing personal in them, and asks a question about the rest ("Pick one real person here. What did they do or say?"). It never makes up a detail. With `--edit` you go through the notes one by one and type your own sentences.

**It finds generic sentences well enough to be useful.** On 40 sentences labelled before testing and not used for tuning, it found 14 of 16 generic ones and wrongly noted 2 of 24 specific ones. The labels are one reader's (Claude's).

| Held-out essays | Sentences it notes |
|---|---|
| Real college essays (35) | 21% |
| GPT-3.5 college essays (14) | 64% |
| Claude and Gemini argument essays (19) | about 65% |
| LFM3-1.7B supplementals (17) | 26% |

Argument essays are general by nature, so compare college essays with college essays.

**Its cuts do not lower the AI score.** On 25 AI essays the average mini detector score went from 0.958 to 0.957, the same as cutting random sentences (measured before the last training round). TMR did not drop either. Cuts are for better writing only.

**Human writing does lower it, but it takes a lot.** Swapping random sentences in 32 AI essays for sentences from real essays (`results/mix.json`):

| Human sentences | Flagged by the mini detector |
|---|---|
| 0% | 100% |
| 30% | 78% |
| 50% | 69% |
| 70% | 50% |

Those mixes make no sense to a reader; they only show how the score reacts. Whether answering the coach's questions helps with GPTZero or ZeroGPT has not been tested.

## Use it

```
pip install -r requirements.txt
python -m lab.train                       # downloads models and data, then trains; about an hour or more on 4 CPU cores
python cli.py detect essay.txt
python cli.py coach essay.txt                    # downloads about 5 GB the first time
python cli.py coach --edit essay.txt             # go through the notes and type your changes
python cli.py humanize essay.txt                 # downloads about 5 GB the first time
python cli.py humanize --small-edits essay.txt   # faster, much weaker
python -m lab.evaluate detect             # detector accuracy
python -m lab.evaluate rewrite            # rewrite held-out AI texts (hours; safe to stop and resume)
python -m lab.evaluate judge              # which detectors still catch the rewrites
python -m lab.evaluate coach              # does the coach pick the right sentences?
python -m lab.evaluate mix                # AI essays with some human sentences mixed in
python -m pytest
```

A detector score is not proof of who wrote something. One study found seven detectors wrongly flagged 61% of essays by non-native English writers on average ([Liang et al.](https://arxiv.org/abs/2304.02819)).

## Sources

- GPTZero: [perplexity and burstiness](https://gptzero.me/news/perplexity-and-burstiness-what-is-it/), [support note saying it moved to deep learning](https://support.gptzero.me/hc/en-us/articles/15130070230551-How-do-I-interpret-burstiness-or-perplexity), [2026 technical report](https://arxiv.org/abs/2602.13042)
- Originality.ai: [how its detection works](https://originality.ai/blog/how-does-ai-content-detection-work)
- Open-source code read for this project: [Fast-DetectGPT](https://github.com/baoguangsheng/fast-detect-gpt) (MIT, also the source of the training data), [Binoculars](https://github.com/ahans30/Binoculars) (BSD-3)
- 2026 data: [ELI5 Human vs AI](https://huggingface.co/datasets/mild-rgb/eli5-human-vs-ai) (CC-BY-4.0), [AITA Human vs AI](https://huggingface.co/datasets/mild-rgb/aita-human-vs-ai) (Apache 2.0), human stories from [Scruples](https://github.com/allenai/scruples), and the [WasItAIGenerated benchmark](https://huggingface.co/datasets/wasitaigeneratedcom/ai-detector-benchmark-2026-09) with real GPTZero, ZeroGPT and Pangram verdicts
- Essays and papers: [ChatGPT-Detector-Bias](https://github.com/Weixin-Liang/ChatGPT-Detector-Bias) (real college, school and TOEFL essays, research abstracts), [ai-text-detection](https://github.com/lukitukixx/ai-text-detection) (Claude and Gemini texts, December 2026), [TextSight benchmark](https://huggingface.co/datasets/textsightai/ai-text-detection-benchmark-2026) (CC-BY-SA-4.0). These texts are downloaded when you train and are not stored in this repo.
