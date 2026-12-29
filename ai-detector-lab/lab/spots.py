"""Which sentences sound most like AI, why, and what the writer can do about it.

The ranking adds the classifier's view of a sentence alone to its view of the
sentence with its neighbours. The reasons are simple text rules, separate from
the classifier: they point at common AI habits, not at what the model "saw".
"""
import re
from dataclasses import dataclass, field

import numpy as np

from .coach import MIN_WORDS, detail_count, question_for
from .data import clean
from .detector import classifier_probs, logit
from .meaning import sentences
from .models import load_nltk

# formal word -> what most people would say
PLAIN = [(re.compile(rf"\b(?:{a})\b", re.I), b) for a, b in [
    (r"pleaded with", "begged"), (r"purchas(?:e|ed|ing)", "buy / bought"), (r"obtain(?:ed|ing)?|acquir(?:e|ed|ing)", "get / got"),
    (r"secur(?:ed|ing)", "got"), (r"achiev(?:e|ed|ing)", "get / got"), (r"unremarkable|ordinary", "normal / random"),
    (r"affordable", "cheap"), (r"utili[sz](?:e|ed|ing)", "use"), (r"numerous", "many / a lot of"), (r"individuals", "people"),
    (r"assist(?:ed|ing)?|facilitat(?:e|ed|ing)", "help"), (r"commenc(?:e|ed|ing)", "start"), (r"determined to", "really wanted to"),
    (r"moreover|furthermore|additionally", "also"), (r"consequently|therefore|thus", "so"), (r"however|nevertheless", "but"),
    (r"in order to", "to"), (r"prior to", "before"), (r"approximately", "about"), (r"crucial|vital|essential|pivotal", "important, or cut it"),
    (r"profound(?:ly)?|immeasurabl[ey]|invaluable", "big, or say what it did"), (r"countless|myriad|plethora", "a lot of, or the real number"),
    (r"testament to", "shows"), (r"delv(?:e|ed|ing) into", "look into"), (r"navigat(?:e|ed|ing)", "deal with"),
    (r"foster(?:ed|ing|s)?|cultivat(?:e|ed|ing)", "build / grow"), (r"embark(?:ed|ing)? on", "start"),
    (r"tapestry|realm|landscape of", "the plain name of the thing"), (r"resilience|perseverance", "what you kept doing"),
]]
HABITS = [(re.compile(pattern, re.I), why, fix) for pattern, why, fix in [
    (r"\b(?:I|we) (?:\w+ )?(?:learned|reali[sz]ed|understood|discovered|came to (?:see|understand))\b|\btaught me\b|\blooking back\b"
     r"|\bwhat matters\b|\bmatters (?:less|more|most)\b|\bnow I (?:know|see|understand)\b",
     "it announces a lesson", "Cut the lesson, or tell the moment that taught you it."),
    (r"\bnot (?:only|just|merely)\b.*\bbut\b|\bless about\b.*\bmore about\b|\bisn't (?:just )?about\b|\bnot because\b.*\bbut\b"
     r"|\bno longer\b.*\bbut\b", "it uses the 'not this, but that' pattern", "Just say the second half."),
    (r"\b(each|every)\b.*\band \1\b", "it is a perfectly balanced pair", "Keep one half and make it a real example."),
    (r"\b[\w' -]+, [\w' -]+, and [\w' -]+", "it is a neat list of three", "Keep the one that matters most."),
    (r", (?:\w+ly )?\w+ing (?:the|my|our|a|an|that|it|them|me)\b[^,]*[.!]$", "it ends on a trailing '-ing' phrase",
     "Stop at the comma, or make it its own sentence."),
]]
SAY_IT = "Say it out loud to a friend, then write down exactly what you said."


@dataclass
class Spot:
    place: int
    sentence: str
    strength: float  # higher sounds more like AI; only useful for ranking
    tips: list = field(default_factory=list)  # (why, how to fix it)


def tips(sentence):
    words = [(m.group(), plain) for pattern, plain in PLAIN if (m := pattern.search(sentence))]
    out = [("formal wording", "; ".join(f'"{w}" -> {plain}' for w, plain in words))] if words else []
    out += [(why, fix) for pattern, why, fix in HABITS if pattern.search(sentence)][:2]
    if not out and len(sentence.split()) >= MIN_WORDS and detail_count(sentence) <= 0:
        out.append(("no real detail in it", question_for(sentence)))
    return out or [("the overall style, no single habit stands out", SAY_IT)]


def strengths(detector, s):
    """How AI-like each sentence looks, alone and with its neighbours, added up."""
    around = [" ".join(s[max(0, i - 1):i + 2]) for i in range(len(s))]
    seen = logit(classifier_probs(s + around, detector.clf_tok, detector.clf))
    return seen[:len(s)] + seen[len(s):]


def find_spots(detector, text, count=None):
    """The most AI-sounding sentences, strongest first: about a third of them, 2 to 6."""
    load_nltk()
    s = sentences(clean(text))
    strength = strengths(detector, s)
    count = count or min(max(2, round(len(s) / 3)), 6)
    return [Spot(int(i), s[i], float(strength[i]), tips(s[i])) for i in np.argsort(-strength)[:count] if strength[i] > 0]
