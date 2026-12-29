"""Rewrites text to lower the mini detector's score, step by step.

It is a guided search: propose changes, keep the ones that lower the score.
  0. Paraphrase (optional): a small language model rewrites the whole text.
  1. Plain-English pass: swap stock AI phrases, add contractions.
  2. Rhythm pass: join or split sentences so lengths vary more.
  3. Word pass: WordNet synonyms that a masked language model says fit.

Names, numbers and quoted text are left alone. It never uses invisible
characters, look-alike letters or planted typos: those corrupt the text and the
detector checks for them anyway.
"""
import re
from dataclasses import dataclass, field

import numpy as np
import torch

from .data import clean
from .models import load_nltk, model_dir
from .signals import sentence_spans

PHRASES = [(re.compile(rf"\b{a}\b", re.I), b) for a, b in [
    ("moreover", "also"), ("furthermore", "also"), ("additionally", "also"),
    ("in addition", "also"), ("consequently", "so"), ("therefore", "so"),
    ("thus", "so"), ("however", "but"), ("nevertheless", "still"),
    ("in order to", "to"), ("due to the fact that", "because"),
    ("it is important to note that ", ""), ("it is worth noting that ", ""),
    ("plays a crucial role in", "matters for"), ("plays a vital role in", "matters for"),
    ("a testament to", "proof of"), ("a wide range of", "many"), ("a variety of", "many"),
    ("delve into", "look at"), ("delves into", "looks at"), ("utilize", "use"),
    ("utilizes", "uses"), ("utilizing", "using"), ("facilitate", "help"),
    ("facilitates", "helps"), ("numerous", "many"), ("crucial", "key"),
    ("commence", "start"), ("commenced", "started"), ("subsequently", "later"),
    ("approximately", "about"), ("individuals", "people"), ("prior to", "before"),
    ("such as", "like"), ("in conclusion", "overall"), ("demonstrates", "shows"),
    ("demonstrate", "show"), ("endeavor", "effort"), ("amidst", "amid"),
]]
CONTRACTIONS = [(re.compile(rf"\b{a}\b"), b) for a, b in [
    ("do not", "don't"), ("does not", "doesn't"), ("did not", "didn't"),
    ("is not", "isn't"), ("are not", "aren't"), ("was not", "wasn't"),
    ("were not", "weren't"), ("cannot", "can't"), ("could not", "couldn't"),
    ("would not", "wouldn't"), ("should not", "shouldn't"), ("has not", "hasn't"),
    ("have not", "haven't"), ("had not", "hadn't"), ("will not", "won't"),
    ("it is", "it's"), ("It is", "It's"), ("that is", "that's"), ("there is", "there's"),
    ("There is", "There's"), ("they are", "they're"), ("They are", "They're"),
    ("we are", "we're"), ("We are", "We're"), ("you are", "you're"),
    ("I am", "I'm"), ("I have", "I've"), ("we have", "we've"), ("they have", "they've"),
]]
CLAUSE_START = re.compile(r"(?:^|[.!?,;:\"]\s|\b(?:and|but|or|so|that|because|if|when|while|as|though|since|where) )$", re.I)
POS = {"JJ": "a", "RB": "r", "NN": "n", "NNS": "n", "VB": "v", "VBD": "v",
       "VBG": "v", "VBN": "v", "VBP": "v", "VBZ": "v"}
KEEP = set("be is are was were been being am have has had do does did not no nor never so very "
           "also just only more most less least many much few other such own same than too "
           "can will would could should may might must one two first last new "
           "three four five six seven eight nine ten twenty thirty forty fifty hundred hundreds thousand "
           "thousands million millions billion billions trillion trillions dozen dozens half third quarter "
           "second double triple zero second seconds minute minutes hour hours week weeks month months "
           "year years decade decades century centuries percent".split())


@dataclass
class Result:
    text: str
    before: float
    after: float
    edits: list = field(default_factory=list)
    changed: float = 0.0


def _match_case(old, new):
    return new[:1].upper() + new[1:] if old[:1].isupper() else new


def _fix_article(text):
    text = re.sub(r"\b([Aa])n (?=[bcdfgjklmnpqrstvwxyz])", r"\1 ", text)
    return re.sub(r"\b([Aa]) (?=[aeio])(?!one\b|once\b)", r"\1n ", text)


def phrase_edits(text):
    for table in (PHRASES, CONTRACTIONS):
        for pattern, new in table:
            for m in pattern.finditer(text):
                if new.endswith(("'s", "'re", "'ve", "'m")) and not (
                        re.match(r" \w", text[m.end():]) and CLAUSE_START.search(text[:m.start()])):
                    continue  # not "what it's.", not "the mystery around it's deeper"
                out = text[:m.start()] + _match_case(m.group(), new) + text[m.end():]
                if new == "but":
                    out = re.sub(r"\b([Bb]ut), ", r"\1 ", out)
                if not new:
                    out = out[:m.start()] + out[m.start():m.start() + 1].upper() + out[m.start() + 1:] \
                        if m.group()[0].isupper() else out
                yield out, f"{m.group().strip()} -> {new or '(cut)'}"


def rhythm_edits(text):
    spans = sentence_spans(text)
    for (a, b), (c, d) in zip(spans, spans[1:]):
        first, second = text[a:b], text[c:d]
        if first.endswith(".") and len(first.split()) + len(second.split()) < 32 and '"' not in first + second:
            word = second.split()[0]
            low = second[0].lower() + second[1:] if word in {
                "The", "This", "It", "They", "He", "She", "We", "There", "These", "His", "Her", "Their", "A"} else None
            if low:
                yield text[:b - 1] + ", and " + low + text[d:], "joined two sentences"
    for a, b in spans:
        sent = text[a:b]
        for m in re.finditer(r", (and|but|so) (?=(?:he|she|it|they|we|I|the|this|there)\b)", sent):
            left, right = sent[:m.start()], sent[m.end():]
            if min(len(left.split()), len(right.split())) >= 5 and left.count('"') % 2 == 0:
                lead = "" if m.group(1) == "and" else m.group(1).capitalize() + " "
                right = lead + (right if lead else right[0].upper() + right[1:])
                yield text[:a] + left + ". " + right + text[b:], "split a sentence"


class WordSwapper:
    """Same-meaning swaps: WordNet proposes, a masked language model vets."""

    def __init__(self):
        from transformers import RobertaForMaskedLM, RobertaTokenizerFast

        load_nltk()
        base = model_dir("distilroberta-base")
        self.tok = RobertaTokenizerFast.from_pretrained(base)
        self.mlm = RobertaForMaskedLM.from_pretrained(base).eval()

    def targets(self, text):
        import nltk

        words = list(re.finditer(r"[A-Za-z]+(?:'[a-z]+)?", text))
        tags = nltk.pos_tag([m.group() for m in words])
        quoted = [m.span() for m in re.finditer(r'"[^"]*"', text)]
        for m, (word, tag) in zip(words, tags):
            joined = text[m.start() - 1:m.start()] in {"-", "/"} or text[m.end():m.end() + 1] in {"-", "/"}
            if (tag in POS and len(word) > 3 and word.islower() and word not in KEEP and not joined
                    and not any(a <= m.start() < b for a, b in quoted)):
                yield m.start(), m.end(), word, tag

    def synonyms(self, word, tag):
        """Synonyms where the shared sense is the main sense of *both* words.

        Looser matching gave "millions -> billions" and "home -> dwelling".
        """
        from nltk.corpus import wordnet as wn

        pos = POS[tag]
        lemma = wn.morphy(word, pos)
        if not lemma:
            return []
        main = wn.synsets(lemma, pos)[0]
        names = [l.name() for l in main.lemmas()]
        names = [n for n in names if n.isalpha() and n.islower() and n != lemma and n not in KEEP
                 and wn.synsets(n, pos)[0] == main]
        return [f for f in dict.fromkeys(inflect(n, tag) for n in names) if f != word]

    @torch.inference_mode()
    def fitting(self, text, start, end, options, margin=2.5):
        """Keep options the masked model finds about as natural as the original."""
        left, right = text[max(0, start - 300):start].rstrip(), text[end:end + 300]
        ids = ([self.tok.bos_token_id] + self.tok(left, add_special_tokens=False)["input_ids"]
               + [self.tok.mask_token_id] + self.tok(right, add_special_tokens=False)["input_ids"]
               + [self.tok.eos_token_id])
        logp = torch.log_softmax(self.mlm(torch.tensor([ids])).logits[0, ids.index(self.tok.mask_token_id)], -1)

        def lp(w):
            piece = self.tok(" " + w, add_special_tokens=False)["input_ids"]
            return logp[piece[0]].item() if len(piece) == 1 else None

        base = lp(text[start:end])
        floor = max((base if base is not None else -6.0) - margin, -8.5)
        return [w for w in options if (s := lp(w)) is not None and s >= floor]


IRREGULAR = {"begin": ("began", "begun"), "get": ("got", "got"), "make": ("made", "made"),
             "take": ("took", "taken"), "give": ("gave", "given"), "find": ("found", "found"),
             "keep": ("kept", "kept"), "leave": ("left", "left"), "hold": ("held", "held"),
             "tell": ("told", "told"), "say": ("said", "said"), "see": ("saw", "seen"),
             "go": ("went", "gone"), "come": ("came", "come"), "think": ("thought", "thought"),
             "build": ("built", "built"), "bring": ("brought", "brought"), "feel": ("felt", "felt"),
             "lead": ("led", "led"), "lose": ("lost", "lost"), "meet": ("met", "met"),
             "run": ("ran", "run"), "send": ("sent", "sent"), "show": ("showed", "shown"),
             "speak": ("spoke", "spoken"), "stand": ("stood", "stood"), "write": ("wrote", "written"),
             "grow": ("grew", "grown"), "know": ("knew", "known"), "choose": ("chose", "chosen")}


def inflect(verb_or_noun, tag):
    """Regular English endings plus common irregular verbs."""
    w = verb_or_noun
    if tag in {"JJ", "RB", "NN", "VB", "VBP"}:
        return w
    sibilant, cy = re.search(r"(s|x|z|ch|sh)$", w), re.search(r"[^aeiou]y$", w)
    if tag in {"NNS", "VBZ"}:
        return w + "es" if sibilant else w[:-1] + "ies" if cy else w + "s"
    if tag in {"VBD", "VBN"} and w in IRREGULAR:
        return IRREGULAR[w][tag == "VBN"]
    double = re.fullmatch(r"[^aeiou]*[aeiou][bdgklmnprt]", w)
    if tag == "VBG":
        return w[:-1] + "ing" if re.search(r"[^eoy]e$", w) else w + w[-1] + "ing" if double else w + "ing"
    return w + "d" if w.endswith("e") else w[:-1] + "ied" if cy else w + w[-1] + "ed" if double else w + "ed"


class Humanizer:
    def __init__(self, detector, max_changed=0.25, paraphraser=None):
        self.detector, self.max_changed, self.paraphraser = detector, max_changed, paraphraser
        self.swapper = WordSwapper()

    def _greedy(self, text, score, make, edits, target, rounds):
        """Try every proposed edit, keep the best one, repeat."""
        for _ in range(rounds):
            options = list(make(text))[:24]
            if score < target or not options:
                break
            scores = self.detector.score([o for o, _ in options])
            best = int(np.argmin(scores))
            if scores[best] >= score - 1e-4:
                break
            text, score = options[best][0], float(scores[best])
            edits.append(options[best][1])
        return text, score

    def rewrite(self, text, target=None):
        target = self.detector.threshold * 0.5 if target is None else target
        if self.paraphraser:
            return self._full_rewrite(text, target)
        return self._small_edits(clean(text), target)

    def _full_rewrite(self, text, target, passes=2):
        """Rewrite a few sentences at a time and keep the mix the detector likes best.

        Only rewrites that passed the paraphraser's checks are offered, and there
        are no word swaps afterwards: those read badly.
        """
        paragraphs = [split_units(clean(p)) for p in re.split(r"\n\s*\n", text) if p.strip()]
        old = [u for p in paragraphs for u in p]
        options = [[t for t, _ in self.paraphraser.candidates(u, seed=i)] for i, u in enumerate(old)]
        now = list(old)
        before = score = float(self.detector.score([" ".join(old)])[0])
        for _ in range(passes):
            for i, new in enumerate(options):
                if score < target or not new:
                    continue
                scores = self.detector.score([" ".join(now[:i] + [t] + now[i + 1:]) for t in new])
                best = int(np.argmin(scores))
                if scores[best] < score - 1e-4:
                    now[i], score = new[best], float(scores[best])
        units = iter(now)
        out = "\n\n".join(" ".join(next(units) for _ in p) for p in paragraphs)
        changed = sum(a != b for a, b in zip(old, now))
        edits = [f"paraphrased {changed} of {len(old)} parts"] if changed else []
        return Result(out, before, score, edits, changed_share(" ".join(old), " ".join(now)))

    def _small_edits(self, text, target):
        original, edits = text, []
        before = score = float(self.detector.score([text])[0])
        if score >= target:  # wording that is plainer anyway, so take all of it
            for _ in range(40):
                option = next(iter(phrase_edits(text)), None)
                if option is None:
                    break
                text = option[0]
                edits.append(option[1])
            text = _fix_article(text)
            score = float(self.detector.score([text])[0])
            text, score = self._greedy(text, score, rhythm_edits, edits, target, rounds=4)

        if score >= target:
            text, score = self._swap_words(text, score, edits, target)
        return Result(text, before, score, edits, changed_share(original, text))

    def _swap_words(self, text, score, edits, target):
        """Each swap changes every occurrence of a word, so wording stays consistent."""
        budget = int(self.max_changed * len(text.split()))
        places = {}
        for start, end, word, tag in self.swapper.targets(text):
            places.setdefault((word, tag), []).append((start, end))
        candidates = []
        for (word, tag), spots in places.items():
            if len(re.findall(rf"\b{word}\b", text)) != len(spots):
                continue  # also used as another part of speech, or inside a quote
            options = self.swapper.synonyms(word, tag)
            for start, end in spots:
                options = self.swapper.fitting(text, start, end, options) if options else []
            candidates += [(word, new, [(a, b, word, new) for a, b in spots]) for new in options[:3]]
        if not candidates:
            return text, score
        gains = score - self.detector.score([apply_swaps(text, swaps) for _, _, swaps in candidates])
        chosen, used = [], set()
        for i in np.argsort(-gains):  # strongest first
            word, new, swaps = candidates[i]
            if gains[i] <= 0 or score < target:
                break
            if word in used or new in used or len(chosen) + len(swaps) > budget:
                continue
            s = float(self.detector.score([apply_swaps(text, chosen + swaps)])[0])
            if s < score:
                chosen, score = chosen + swaps, s
                used |= {word, new}
                edits.append(f"{word} -> {new}")
        return _fix_article(apply_swaps(text, chosen)), score


def split_units(paragraph, size=2):
    """Groups of neighbouring sentences: small enough for a small model to rewrite without drifting."""
    s = [paragraph[a:b].strip() for a, b in sentence_spans(paragraph)]
    s = [x for x in s if x]
    units = [s[i:i + size] for i in range(0, len(s), size)]
    if len(units) > 1 and len(units[-1]) == 1:
        tail = units.pop()
        units[-1] += tail
    return [" ".join(u) for u in units]


def apply_swaps(text, swaps):
    for a, b, _, new in sorted(swaps, reverse=True):
        text = text[:a] + new + text[b:]
    return text


def changed_share(old, new):
    import difflib

    a, b = old.split(), new.split()
    same = sum(m.size for m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
    return 1 - same / max(len(a), 1)
