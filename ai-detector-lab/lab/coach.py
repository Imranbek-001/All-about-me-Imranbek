"""Helps a writer replace generic sentences instead of rewriting them.

  1. Rate every sentence: does it hold a detail only this writer would know?
  2. No "I" and nothing happens in it: suggest a cut, if the next sentence survives it.
  3. Generic sentences about the writer: ask for the real detail. The tool never makes one up.

The rating adds a small language model's yes/no answer to a count of names,
numbers, quotes and physical things. Weight and cutoff were picked on 60 hand-labelled
sentences and checked on 60 others (see README).
"""
import re
from dataclasses import dataclass

import numpy as np
import torch

from .data import clean
from .meaning import sentences
from .models import load_nltk
from .paraphraser import load_writer

DETAIL_WEIGHT = 0.5
GENERIC = 0.54
MIN_WORDS = 7        # shorter ones are usually rhythm ("It was never a big deal."), not filler
MAX_CUT = 0.25       # share of the words
MAX_QUESTIONS = 6
RATE = ("Here is one sentence from an essay:\n\n{}\n\nDoes it contain a concrete detail that only this writer would "
        "know or notice, such as a particular person, object, place, action or moment? Answer yes or no.")
# First match wins. Fixed questions on purpose: the 2B model kept assuming things the essay never said.
QUESTIONS = [(re.compile(rf"\b(?:{words})\b", re.I), asks) for words, asks in [
    (r"hope|will|would like|goals?|future|someday|plan to|want to|I'll",
     ["What is the first thing you would actually do, and where?",
      "Who would notice this first, and what would they see you doing?"]),
    (r"learn(?:ed|t|ing)?|taught|teach(?:es|ing)?|show(?:ed|s) me|reali[sz]\w+|understood|importance|lessons?|value of",
     ["What happened that taught you this? Pick one moment.",
      "What did you do differently the next time because of this?"]),
    (r"some|others|people|everyone|everybody|many|most|them|they|teammates|friends|students|classmates",
     ["Pick one real person here. What did they do or say?",
      "Who is the first person you think of here, and what do you remember about them?"]),
    (r"years|over time|gradually|transform\w*|improv\w+|better|chang\w+|gr[eo]w\w*|became|personal growth",
     ["What could you do at the end that you couldn't do at the start?",
      "When did you first notice this had changed?"]),
    (r"fe(?:el|lt|eling)s?|surpris\w+|worr\w+|proud|happy|joy|confiden\w+|afraid|nervous|frustrat\w+|passion\w*|love[ds]?",
     ["What did you do or say right then that would show this feeling?",
      "Where were you when you felt this, and what was in front of you?"]),
]]
ANYTHING = ["What is one thing you saw, heard or did that shows this?",
            "If a friend had filmed this, what would be on the video?"]

FIRST_PERSON = re.compile(r"\b(?:I|[Mm]e|[Mm]y|[Mm]ine|[Mm]yself|[Ww]e|[Uu]s|[Oo]ur|[Oo]urs|[Oo]urselves)\b")
LEANS_BACK = re.compile(
    r"^(?:it|this|that|these|those|they|he|she|his|her|their|its|but|however|so|and|or|then|instead|therefore|thus|"
    r"hence|consequently|still|yet|because|such|another|also|moreover|furthermore|additionally|conversely|similarly|"
    r"likewise|nevertheless|which|for example|for instance|as a result|in contrast|on the other hand|in addition|"
    r"(?:in|with|through|by|from|at|after|for|of|on|to) (?:this|that|these|those|such))\b", re.I)
SETS_UP = re.compile(r"^(?:first|second|third|finally)\w*\b|[:?]\W*$", re.I)


@dataclass
class Note:
    paragraph: int
    position: int
    sentence: str
    rating: float
    action: str  # "cut" or "ask"
    question: str = ""


def tagged(sentence):
    import nltk

    return nltk.pos_tag(re.findall(r"\w+(?:['’-]\w+)*|[^\w\s]", sentence))


def general_truth(sentence):
    """Nobody in it and nothing happens: no "I" or "we", no past tense."""
    return not FIRST_PERSON.search(sentence) and not any(t == "VBD" for _, t in tagged(sentence))


def detail_count(sentence):
    """Names, numbers, quotes and physical things, minus half the abstract nouns."""
    from nltk.corpus import wordnet as wn

    def physical(word):
        lemma = wn.morphy(word.lower(), "n")
        return bool(lemma) and any(h.name() == "physical_entity.n.01"
                                   for path in wn.synsets(lemma, "n")[0].hypernym_paths() for h in path)

    tags = tagged(sentence)
    proper = sum(t.startswith("NNP") and w[0].isupper() for w, t in tags[1:])
    digits = sum(t == "CD" and w.lower() != "one" for w, t in tags)
    things = [physical(w) for w, t in tags if t in {"NN", "NNS"}]
    return (min(proper, 3) + min(digits, 2) + bool(re.search('["“]', sentence))
            + min(sum(things), 4) - 0.5 * min(len(things) - sum(things), 4))


def plan(paragraphs, ratings):
    """Decide what to do with each generic sentence, most generic first: {(paragraph, position): action}."""
    budget = MAX_CUT * sum(len(s.split()) for p in paragraphs for s in p)
    todo = sorted(((r, i, j) for i, p in enumerate(ratings) for j, r in enumerate(p)
                   if r >= GENERIC and len(paragraphs[i][j].split()) >= MIN_WORDS), reverse=True)
    actions = {}
    for _, i, j in todo:
        s = paragraphs[i][j]
        kept = [k for k in range(len(paragraphs[i])) if actions.get((i, k)) != "cut" and k != j]
        after = next((paragraphs[i][k] for k in kept if k > j), "")
        safe = kept and not LEANS_BACK.match(after) and not SETS_UP.search(s)
        if safe and general_truth(s) and len(s.split()) <= budget:
            actions[i, j] = "cut"
            budget -= len(s.split())
        else:
            actions[i, j] = "ask"
    return actions


def apply(paragraphs, changes):
    """Swap in new sentences by (paragraph, position); an empty string removes one."""
    out = [" ".join(t for j, s in enumerate(p) if (t := changes.get((i, j), s))) for i, p in enumerate(paragraphs)]
    return "\n\n".join(p for p in out if p)


def question_for(sentence, used=()):
    asks = next((asks for pattern, asks in QUESTIONS if pattern.search(sentence)), ANYTHING)
    return min(asks, key=list(used).count)


class Coach:
    def __init__(self):
        load_nltk()
        self.tok, self.lm = load_writer()
        first = lambda *words: [self.tok(w, add_special_tokens=False)["input_ids"][0] for w in words]
        self.yes, self.no = first("yes", "Yes"), first("no", "No")

    def _chat(self, prompts):
        chats = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False) for p in prompts]
        return self.tok(chats, return_tensors="pt", padding=True, add_special_tokens=False)

    @torch.inference_mode()
    def ratings(self, texts, batch=24):
        """Higher means more generic."""
        out = []
        for i in range(0, len(texts), batch):
            logits = self.lm(**self._chat([RATE.format(t) for t in texts[i:i + batch]]),
                             logits_to_keep=1).logits[:, -1].float()
            out += (logits[:, self.no].logsumexp(-1) - logits[:, self.yes].logsumexp(-1)).tolist()
        return np.array(out) - DETAIL_WEIGHT * np.array([detail_count(t) for t in texts])

    def review(self, text, max_questions=MAX_QUESTIONS):
        """The text as paragraphs of sentences, and notes on the generic ones in reading order."""
        paragraphs = [p for p in (sentences(clean(p)) for p in re.split(r"\n\s*\n", text)) if p]
        flat = iter(self.ratings([s for p in paragraphs for s in p]))
        ratings = [[float(next(flat)) for _ in p] for p in paragraphs]
        notes = [Note(i, j, paragraphs[i][j], ratings[i][j], a) for (i, j), a in plan(paragraphs, ratings).items()]
        ask = [n for n in notes if n.action == "ask"][:max_questions]
        notes = sorted([n for n in notes if n.action == "cut"] + ask, key=lambda n: (n.paragraph, n.position))
        used = []
        for n in ask:
            n.question = question_for(n.sentence, used)
            used.append(n.question)
        return paragraphs, notes
