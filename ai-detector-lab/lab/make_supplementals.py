"""Write AI college supplementals with a small open 2026 model, for detector training.

  python -m lab.make_supplementals LiquidAI/LFM3-1.7B --count 80

Every applicant is made up from the lists below. Output is labelled as AI.
"""
import argparse
import json
import random
import re

import torch

from .data import clean
from .models import CACHE, fast_bf16

LEFTOVERS = re.compile(r"word count|as an ai\b|here('s| is) (a|an|the|my|your) (\w+ )?(essay|draft)|\*\*|^#", re.I | re.M)

PROMPTS = [
    "Why do you want to attend {school}? What will you contribute to our community?",
    "Describe a community you belong to and your place within it.",
    "Briefly describe an extracurricular activity or work experience and what it means to you.",
    "Tell us about a time you were wrong about something and what changed.",
    "How has your family or background shaped the person you are today?",
    "What academic question keeps you curious, and how would you explore it at {school}?",
    "What would you want your future roommate to know about you?",
    "Tell us about a responsibility you have taken on for other people.",
]
SCHOOLS = ["Rice", "Emory", "Tufts", "the University of Michigan", "Boston College", "Duke", "Northwestern",
           "Carleton", "Georgetown", "USC", "Pomona", "Wake Forest"]
FACTS = [
    "repairs old radios with an uncle", "translates for grandparents at the clinic", "runs the school greenhouse",
    "works weekends at a bakery", "coaches a younger sibling's chess team", "plays bass in a wedding band",
    "maps stray cats in the neighborhood", "moved between three countries", "swims distance events",
    "volunteers at a bike repair shop", "keeps bees behind the garage", "writes obituaries for the local paper",
    "tutors algebra at the library", "sews costumes for the theater", "farms cotton with cousins in summer",
    "does the scoring at judo tournaments", "records birdsong", "helps run a family grocery store",
]
STYLES = [
    "Write it the way a strong applicant would.",
    "Make it sound like a real seventeen-year-old: plain words, specific details, no cliches.",
    "Keep it understated and concrete. Avoid fancy vocabulary and avoid sounding like AI.",
    "Make it warm, with one small honest detail and a quiet ending.",
]


def usable(text):
    """Complete essays only, or the detector would learn to spot leftovers and cut-off endings."""
    return len(text.split()) >= 80 and text[-1] in '.!?")' and not LEFTOVERS.search(text)


def requests(count, seed):
    rng = random.Random(seed)
    for _ in range(count):
        prompt = rng.choice(PROMPTS).format(school=rng.choice(SCHOOLS))
        yield (f"Write a college application supplemental essay in the first person, {rng.choice([120, 150, 200, 250])} "
               f"words. The question: \"{prompt}\" About the applicant: {' and '.join(rng.sample(FACTS, 2))}. "
               f"{rng.choice(STYLES)} Reply with the essay only, no title.")


@torch.inference_mode()
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--count", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    folder = str(CACHE / "hf")
    tok = AutoTokenizer.from_pretrained(args.model, cache_dir=folder, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, cache_dir=folder, dtype=torch.bfloat16 if fast_bf16() else torch.float32).eval()
    path = CACHE / "supplementals" / f"{args.model.split('/')[-1]}.jsonl"
    path.parent.mkdir(exist_ok=True)
    todo = list(requests(args.count, args.seed))
    done = len(path.read_text().splitlines()) if path.exists() else 0
    torch.manual_seed(args.seed + done)
    with path.open("a") as f:
        for i in range(done, len(todo), 8):
            chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False) for p in todo[i:i + 8]]
            enc = tok(chats, return_tensors="pt", padding=True, add_special_tokens=False)
            out = model.generate(**enc, do_sample=True, temperature=0.8, top_p=0.95, max_new_tokens=380)
            for p, o in zip(todo[i:i + 8], out[:, enc["input_ids"].shape[1]:]):
                text = clean(tok.decode(o, skip_special_tokens=True).split("</think>")[-1])
                text = re.sub(r"\s*\(\d+ words?\)$", "", text)
                f.write(json.dumps(dict(prompt=p, model=args.model, text=text, usable=usable(text))) + "\n")
            f.flush()
            print(f"{min(i + 8, len(todo))}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
