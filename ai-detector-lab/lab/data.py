"""Labelled human / AI text, old (2020-2023 models) and new (2026 models).

2023 set: Fast-DetectGPT paper (MIT): news, stories, medical answers.
2026 set: mild-rgb/eli5-human-vs-ai (CC-BY-4.0) and mild-rgb/aita-human-vs-ai
(Apache 2.0): explanations and personal stories by seven 2026 models. Their
human halves are Reddit posts from before ChatGPT, fetched from the original
public corpora. They stay in the local cache and are not redistributed here.

Traps handled here:
* Every AI text starts with words copied from its human twin (the prompt), so
  the shared opening is removed from both.
* The same human texts are reused for each AI model, so the split is by human
  source. Otherwise test texts would also be in the training set.
* In the 2026 set AI answers run longer, so each human/AI pair is cut to the
  same length at a sentence end. Otherwise length alone gives the answer away.
"""
import hashlib
import json
import random
import re
import tarfile
import urllib.request
from pathlib import Path

from .models import CACHE
from .signals import sentence_spans

COMMIT_URL = "https://raw.githubusercontent.com/baoguangsheng/fast-detect-gpt/main/exp_gpt3to4/data"
DOMAINS = ["xsum", "writing", "pubmed"]
GENERATORS = ["davinci", "gpt-3.5-turbo", "gpt-4"]
MIN_WORDS = 20
REAL_ESSAYS = "CollegeEssay_real_70"
OWN_DATA = Path(__file__).resolve().parent.parent / "data"


def clean(text):
    """Flatten formatting quirks so a model can't use them as a shortcut."""
    for a, b in {"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
                 "\u2014": " - ", "\u2013": "-", "``": '"', "''": '"'}.items():
        text = text.replace(a, b)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    return text.strip()


def _strip_shared_opening(human, ai):
    h, a = human.split(), ai.split()
    k = 0
    while k < min(len(h), len(a)) and h[k] == a[k]:
        k += 1
    return " ".join(h[k:]), " ".join(a[k:])


def _split_of(key):
    bucket = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 100
    return "train" if bucket < 60 else "calib" if bucket < 80 else "test"


def load_2023():
    """Rows of {text, label (1 = AI), domain, generator, split}."""
    folder = CACHE / "data"
    folder.mkdir(parents=True, exist_ok=True)
    rows, seen = [], set()
    for domain in DOMAINS:
        for gen in GENERATORS:
            path = folder / f"{domain}_{gen}.raw_data.json"
            if not path.exists():
                urllib.request.urlretrieve(f"{COMMIT_URL}/{path.name}", path)
            raw = json.loads(path.read_text())
            for original, sampled in zip(raw["original"], raw["sampled"]):
                human, ai = _strip_shared_opening(clean(original), clean(sampled))
                key = domain + clean(original)[:40]
                split = _split_of(key)
                if len(ai.split()) >= MIN_WORDS:
                    rows.append(dict(text=ai, label=1, domain=domain, generator=gen, split=split, era=2023))
                if key not in seen and len(human.split()) >= MIN_WORDS:
                    seen.add(key)
                    rows.append(dict(text=human, label=0, domain=domain, generator="human", split=split, era=2023))
    return rows


HF = "https://huggingface.co/datasets"
SCRUPLES = "https://storage.googleapis.com/ai2-mosaic-public/projects/scruples/v1.0/data/anecdotes.tar.gz"
MAX_WORDS, MIN_WORDS_2026 = 250, 80
PER_SPLIT = {"train": 1000, "calib": 200, "test": 290}  # human/AI pairs per domain


def _fetch(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path


def crop(text, max_words):
    """Cut at the last sentence end within max_words. None if nothing fits."""
    end = 0
    for _, b in sentence_spans(text):
        if len(text[:b].split()) > max_words:
            break
        end = b
    return text[:end] if len(text[:end].split()) >= 0.6 * max_words else None


def _pairs_to_rows(pairs, domain):
    rows, used = [], dict.fromkeys(PER_SPLIT, 0)
    for human, ai, model, split in pairs:
        split = {"validation": "calib", "dev": "calib"}.get(split, split)
        if used[split] >= PER_SPLIT[split]:
            continue
        n = min(len(human.split()), len(ai.split()), MAX_WORDS)
        human, ai = crop(human, n), crop(ai, n)
        if n < MIN_WORDS_2026 or not human or not ai:
            continue
        used[split] += 1
        rows.append(dict(text=human, label=0, domain=domain, generator="human", split=split, era=2026))
        rows.append(dict(text=ai, label=1, domain=domain, generator=model.split("/")[-1], split=split, era=2026))
    return rows


def load_2026():
    import pandas as pd

    folder = CACHE / "data2026"
    read = lambda p: [json.loads(line) for line in p.read_text().splitlines()]

    rows = read(_fetch(f"{HF}/mild-rgb/aita-human-vs-ai/resolve/main/dataset.jsonl", folder / "aita.jsonl"))
    posts = {}
    with tarfile.open(_fetch(SCRUPLES, folder / "scruples.tar.gz")) as tar:
        for member in tar.getmembers():
            if member.name.endswith(".jsonl"):
                for line in tar.extractfile(member):
                    r = json.loads(line)
                    posts[r["post_id"]] = r["text"]
    pairs = [(clean(posts[r["q_id"]]), clean(r["text"]), r["generator"], r["split"])
             for r in rows if r["label"] == "ai" and r["q_id"] in posts]
    random.Random(0).shuffle(pairs)
    out = _pairs_to_rows(pairs, "aita")

    # The ELI5 cards list no usable text ids, so humans here are other answers
    # from the same forum and period, not answers to the same question.
    rows = read(_fetch(f"{HF}/mild-rgb/eli5-human-vs-ai/resolve/main/dataset.jsonl", folder / "eli5.jsonl"))
    answers = pd.read_parquet(_fetch(f"{HF}/sentence-transformers/eli5/resolve/main/pair/train-00000-of-00001.parquet",
                                     folder / "eli5_pairs.parquet"))["answer"].drop_duplicates()
    answers = [a for a in answers if len(a.split()) >= 100 and "http" not in a and "_URL" not in a]
    random.Random(0).shuffle(answers)
    ai = [r for r in rows if r["label"] == "ai"]
    random.Random(0).shuffle(ai)
    pairs = [(clean(h), clean(r["text"]), r["model"], r["split"]) for h, r in zip(answers, ai)]
    return out + _pairs_to_rows(pairs, "eli5")


LIANG = "https://raw.githubusercontent.com/Weixin-Liang/ChatGPT-Detector-Bias/main/Data_and_Results"
CLAUDE_GEMINI = "https://raw.githubusercontent.com/lukitukixx/ai-text-detection/main/data_generated"
TEXTSIGHT = f"{HF}/textsightai/ai-text-detection-benchmark-2026/resolve/main/data"
BENCH = f"{HF}/wasitaigeneratedcom/ai-detector-benchmark-2026-09/resolve/main/data/benchmark.parquet"
BRAND_NEW = r"gpt-6|opus-5\.5|fable-5\.1|gemini-3\.8|grok-4\.7|deepseek-v4\.1"  # test only


def load_benchmark():
    """English benchmark texts, with a `role`: test texts are never trained on.

    Test = everything the real GPTZero judged, plus the newest AI models.
    """
    import pandas as pd

    b = pd.read_parquet(_fetch(BENCH, CACHE / "data2026" / "benchmark.parquet"))
    b = b[(b.lang == "en") & b.text.notna() & (b.words >= 40)].copy()
    b["text"] = [" ".join(clean(t).split()[:MAX_WORDS]) for t in b.text]
    b["kind"] = b.group.str.split("/").str[0]
    b["brand_new"] = b.generator.fillna("").str.contains(BRAND_NEW)
    b["role"] = "train"
    b.loc[b.gptzero_label.notna() | b.brand_new | ~b.kind.isin(["human", "ai_raw"]), "role"] = "test"
    return b


def load_academic():
    """Essays, research papers and reference writing.

    35 of the 70 real college application essays are here, for testing only. The
    other 35 are in load_supplementals().
    """
    folder, items = CACHE / "data2026", []
    lines = lambda url, name: [json.loads(x) for x in _fetch(url, folder / name).read_text().splitlines()]
    add = lambda text, label, domain, gen, split=None: items.append((clean(text), label, domain, gen, split))

    for name, side, label, domain, split in [
            ("HewlettStudentEssay_real_88", "Human_Data", 0, "school essay", None),
            ("TOEFL_real_91", "Human_Data", 0, "non-native essay", None),
            ("CS224N_real_145", "Human_Data", 0, "research abstract", None),
            ("CollegeEssay_gpt3_31", "GPT_Data", 1, "college essay", None),
            ("CollegeEssay_gpt3PromptEng_31", "GPT_Data", 1, "college essay", None),
            ("CS224N_gpt3PromptEng_145", "GPT_Data", 1, "research abstract", None)]:
        path = _fetch(f"{LIANG}/{side}/{name}/data.json", folder / "liang" / f"{name}.json")
        for r in json.loads(path.read_text()):
            add(r["document"], label, domain, "gpt-3.5" if label else "human", split)
    for i, text in _real_essays():
        if essay_split(i) == "test":
            add(text, 0, "college essay", "human", "test")
    for name in ("claude", "gemini"):
        for r in lines(f"{CLAUDE_GEMINI}/{name}.jsonl", f"{name}.jsonl"):
            add(r["text"], 1, r["kind"], r["model"])
    for r in lines(f"{TEXTSIGHT}/ai_generated_2026-09-29.jsonl", "ts_ai_generated_2026-09-29.jsonl"):
        add(r["text"], 1, "reference", r["source"])
    for name, domain in (("human_pmc_ccby_nonanglophone", "research paper"), ("human_wikipedia_pre2022", "reference")):
        for r in lines(f"{TEXTSIGHT}/{name}.jsonl", f"ts_{name}.jsonl"):
            add(r["text"], 0, domain, "human")
    b = load_benchmark()
    for r in b[b.role == "train"].itertuples():
        add(r.text, int(r.kind != "human"), "benchmark", r.generator if r.kind != "human" else "human")

    test_texts = {t[:200] for t in b[b.role == "test"].text}
    rows, seen = [], set()
    for text, label, domain, gen, split in items:
        text = crop(text, MAX_WORDS) or " ".join(text.split()[:MAX_WORDS])
        if len(text.split()) < 40 or text[:200] in seen or text[:200] in test_texts:
            continue
        seen.add(text[:200])
        rows.append(dict(text=text, label=label, domain=domain, generator=gen, era="academic",
                         split=split or _split_of(text[:200])))
    return rows


def _real_essays():
    path = _fetch(f"{LIANG}/Human_Data/{REAL_ESSAYS}/data.json", CACHE / "data2026" / "liang" / f"{REAL_ESSAYS}.json")
    return enumerate(clean(r["document"]) for r in json.loads(path.read_text()))


def essay_split(i):
    """27 real essays to learn from, 8 for the threshold, 35 for testing."""
    place = random.Random(0).sample(range(70), 70).index(i)
    return "train" if place < 27 else "calib" if place < 35 else "test"


def pieces(text, max_words=250, min_words=100):
    """Cut a long essay into supplemental-sized parts at sentence ends."""
    out, words = [], [text[a:b].strip() for a, b in sentence_spans(text)]
    part = []
    for s in words:
        if part and len(" ".join(part + [s]).split()) > max_words:
            out.append(" ".join(part))
            part = []
        part.append(s)
    return [p for p in out + [" ".join(part)] if len(p.split()) >= min_words]


def load_supplementals():
    """College application writing: half of the real essays, and AI supplementals."""
    rows = []
    add = lambda text, label, gen, split: rows.append(dict(
        text=text, label=label, domain="supplemental", generator=gen, era="supplemental", split=split))
    for i, text in _real_essays():
        if essay_split(i) != "test":
            for p in pieces(text):
                add(p, 0, "human", essay_split(i))
    for path in sorted(OWN_DATA.glob("ai_supplementals_*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            add(clean(r["text"]), 1, r["model"].split("/")[-1], _split_of(r["text"][:200]))
    return rows


def load(era=None):
    parts = {2023: load_2023, 2026: load_2026, "academic": load_academic, "supplemental": load_supplementals}
    return [r for name, fn in parts.items() if era in (None, name) for r in fn()]
