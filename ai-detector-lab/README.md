# AI detector lab

A learning project: a mini AI-text detector modelled on GPTZero, Originality.ai and ZeroGPT, plus a humanizer that tries to beat it.

The three companies' code and models are private. Each part here imitates what the company has said publicly. **It is not their software, and its scores do not predict theirs.**

> **Upgrade in progress.** The code now trains on text from 2026 AI models, including essays and research papers, and uses DeBERTa-v3-small as its classifier. The new version has not been tested yet. **All results below are from the first version**, which only learned from AI up to GPT-4 and may miss newer AI.

## The detector

| Part | Modelled on | What it does |
|---|---|---|
| Predictability | GPTZero's original method | GPT-2 measures perplexity (how surprising the words are) and burstiness (how much that varies). Also uses the open-source Fast-DetectGPT curvature score. |
| Classifier | Originality.ai | DeBERTa-v3-small (first version: DistilRoBERTa), a BERT-family transformer, fine-tuned on human and AI text |
| Sentences | ZeroGPT's visible output | Scores each sentence and reports the overall AI share. ZeroGPT publishes no technical details, so this is the loosest match. |

The three scores are calibrated separately, then combined with weights that can't go negative (first version: a plain average). It also reports invisible characters and look-alike letters.

## Results on held-out text

99 human and 223 AI texts whose sources were not used in training. Thresholds were set on separate data, aiming for 5% of human texts wrongly flagged.

| Detector | AUROC | AI caught | Humans wrongly flagged |
|---|---|---|---|
| Predictability | 0.808 | 26.5% | 10.1% |
| Classifier | 0.925 | 74.0% | 7.1% |
| Sentences | 0.789 | 40.4% | 9.1% |
| **Combined** | 0.910 | 72.6% | 7.1% |

- Combining did not beat the classifier alone. It mainly shows how the three approaches differ.
- Caught by AI model: GPT-3.5 90.4%, GPT-4 78.4%, GPT-3 davinci 50.0%. Newer models were not tested.
- On short medical answers it wrongly flagged 22.2% of human texts.

## The humanizer

By default, a small open language model (Qwen3.5-2B) rewrites the text two or three sentences at a time. Rewrites that change numbers, drop names, or add, lose or garble a sentence are thrown out. **This step has not been fully tested yet**, and the checks can miss factual mistakes.

It then searches for small edits that lower the detector's score: plainer phrases, contractions, joined or split sentences, and synonyms checked by a language model. It leaves names, numbers and quotes alone.

Share of 40 AI texts flagged before and after **small edits only**:

| Detector | Before | After |
|---|---|---|
| Mini detector (the one it searches against) | 100% | 95% |
| Unseen: Fast-DetectGPT score on GPT-2 Medium | 50% | 40% |
| Unseen: TF-IDF word classifier | 90% | 92.5% |

**Small edits mostly fail.** A looser version lowered scores more, but changed facts ("millions of years" became "billions"), so those swaps are blocked. Read every rewrite before using it.

## Use it

```
pip install -r requirements.txt
python -m lab.train                       # downloads models and data, then trains; about an hour or more on 4 CPU cores
python cli.py detect essay.txt
python cli.py humanize essay.txt                 # downloads about 3 GB the first time
python cli.py humanize --small-edits essay.txt   # faster, much weaker
python -m lab.evaluate detect             # detector accuracy
python -m lab.evaluate rewrite            # rewrite held-out AI texts (hours; safe to stop and resume)
python -m lab.evaluate judge              # which detectors still catch the rewrites
python -m pytest
```

A detector score is not proof of who wrote something. One study found seven detectors wrongly flagged 61% of essays by non-native English writers on average ([Liang et al.](https://arxiv.org/abs/2304.02819)).

## Sources

- GPTZero: [perplexity and burstiness](https://gptzero.me/news/perplexity-and-burstiness-what-is-it/), [support note saying it moved to deep learning](https://support.gptzero.me/hc/en-us/articles/15130070230551-How-do-I-interpret-burstiness-or-perplexity), [2026 technical report](https://arxiv.org/abs/2602.13042)
- Originality.ai: [how its detection works](https://originality.ai/blog/how-does-ai-content-detection-work)
- Open-source code read for this project: [Fast-DetectGPT](https://github.com/baoguangsheng/fast-detect-gpt) (MIT, also the source of the training data), [Binoculars](https://github.com/ahans30/Binoculars) (BSD-3)
- 2026 data: [ELI5 Human vs AI](https://huggingface.co/datasets/mild-rgb/eli5-human-vs-ai) (CC-BY-4.0), [AITA Human vs AI](https://huggingface.co/datasets/mild-rgb/aita-human-vs-ai) (Apache 2.0), human stories from [Scruples](https://github.com/allenai/scruples), and the [WasItAIGenerated benchmark](https://huggingface.co/datasets/wasitaigeneratedcom/ai-detector-benchmark-2026-09) with real GPTZero, ZeroGPT and Pangram verdicts
- Essays and papers: [ChatGPT-Detector-Bias](https://github.com/Weixin-Liang/ChatGPT-Detector-Bias) (real college, school and TOEFL essays, research abstracts), [ai-text-detection](https://github.com/lukitukixx/ai-text-detection) (Claude and Gemini texts, December 2026), [TextSight benchmark](https://huggingface.co/datasets/textsightai/ai-text-detection-benchmark-2026) (CC-BY-SA-4.0). Texts are downloaded when you train and are not stored in this repo.
