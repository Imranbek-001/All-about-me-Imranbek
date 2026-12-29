"""Fast tests that need no model downloads."""
import io
import pickle

import numpy as np
import pytest

from lab.data import _strip_shared_opening, clean
from lab.detector import tamper_signs
from lab.humanizer import _fix_article, apply_swaps, changed_share, inflect, phrase_edits, rhythm_edits
from lab.models import _TensorOnlyUnpickler
from lab.signals import curvature, sentence_spans


def test_shared_opening_is_removed():
    assert _strip_shared_opening("a b c human end", "a b c machine end") == ("human end", "machine end")


def test_sentences_cover_text_and_respect_abbreviations():
    text = "Dr. Smith went home early. He was tired of waiting. Then it rained a lot."
    assert [text[a:b] for a, b in sentence_spans(text)] == [
        "Dr. Smith went home early.", "He was tired of waiting.", "Then it rained a lot."]


def test_curvature_sign():
    base = dict(exp_nll=np.full(10, 3.0), var=np.ones(10))
    assert curvature(dict(nll=np.full(10, 2.0), **base)) > 0 > curvature(dict(nll=np.full(10, 4.0), **base))


def test_tampering():
    assert tamper_signs("plain text") == dict(hidden_characters=0, lookalike_words=0)
    assert tamper_signs("pl\u200bain t\u0435xt") == dict(hidden_characters=1, lookalike_words=1)
    assert tamper_signs("\u041f\u0440\u0438\u0432\u0435\u0442 friend")["lookalike_words"] == 0


@pytest.mark.parametrize("word,tag,want", [
    ("carry", "VBD", "carried"), ("make", "VBG", "making"), ("stop", "VBD", "stopped"),
    ("give", "VBN", "given"), ("box", "NNS", "boxes"), ("help", "VBZ", "helps"), ("see", "VBG", "seeing")])
def test_inflect(word, tag, want):
    assert inflect(word, tag) == want


def test_phrase_edits():
    assert next(phrase_edits("Moreover, it works."))[0] == "Also, it works."
    assert next(phrase_edits("It is important to note that cats sleep."))[0] == "Cats sleep."
    assert next(phrase_edits("However, it works."))[0] == "But it works."
    assert not any("what it's" in t for t, _ in phrase_edits("That's what it is."))


def test_rhythm_join_and_split():
    assert "The cat sat down, and it slept there." in [t for t, _ in rhythm_edits("The cat sat down. It slept there.")]
    split = [t for t, _ in rhythm_edits("The old cat sat on the mat, but the dog ran all the way home.")]
    assert split == ["The old cat sat on the mat. But the dog ran all the way home."]


def test_swaps_and_articles():
    assert apply_swaps("a big red dog", [(2, 5, "big", "large"), (6, 9, "red", "crimson")]) == "a large crimson dog"
    assert _fix_article("a old car and an new one") == "an old car and a new one"
    assert changed_share("a b c d", "a b x d") == 0.25


def test_unpickler_blocks_code():
    class Evil:
        def __reduce__(self):
            return print, ("ran",)
    with pytest.raises(pickle.UnpicklingError):
        _TensorOnlyUnpickler(io.BytesIO(pickle.dumps(Evil()))).load()


def test_clean():
    assert clean("He said , \u201chi\u201d  there .") == 'He said, "hi" there.'


def test_every_head_pushes_the_score_up():
    from lab.detector import Combiner

    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1], 100)
    first = np.clip(labels * 0.4 + rng.uniform(0, 0.6, 200), 0.01, 0.99)
    heads = np.column_stack([first, np.clip(first + rng.normal(0, 0.1, 200), 0.01, 0.99)])
    c = Combiner().fit(heads, labels)
    low, high = c.score(np.array([[0.5, 0.2]])), c.score(np.array([[0.5, 0.8]]))
    assert high > low


def test_contractions_only_at_clause_start():
    assert not list(phrase_edits("The mystery shrouding it is further deepened."))
    assert next(phrase_edits("He left because it is late."))[0] == "He left because it's late."


def test_fact_checks():
    from lab.paraphraser import keeps_facts

    old = "Last year the mayor of Paris, Anne Hidalgo, planted 1,200 trees along the river."
    assert keeps_facts(old, "The mayor of Paris, Anne Hidalgo, had 1200 trees planted by the river last year.")
    assert not keeps_facts(old, "The mayor of Paris, Anne Hidalgo, had 1300 trees planted by the river last year.")
    assert not keeps_facts(old, "The mayor of London, Anne Hidalgo, had 1200 trees planted by the river last year.")
    assert not keeps_facts(old, "The mayor planted 1200 trees.")


def test_rate_interval_and_crop():
    from lab.data import crop
    from lab.evaluate import rate

    r = rate(np.array([True] * 24 + [False] * 6))
    assert r["pct"] == 80.0 and r["low"] < 65 and r["high"] > 88 and r["n"] == 30
    text = "One two three four five. Six seven eight nine ten. Eleven twelve thirteen."
    assert crop(text, 11) == "One two three four five. Six seven eight nine ten."
    assert crop(text, 3) is None


def test_essay_split_and_pieces():
    from lab.data import essay_split, pieces
    sides = [essay_split(i) for i in range(70)]
    assert [sides.count(s) for s in ("train", "calib", "test")] == [27, 8, 35]
    text = " ".join(f"This is sentence number {i} of the essay." for i in range(90))
    parts = pieces(text)
    assert all(100 <= len(p.split()) <= 250 for p in parts) and " ".join(parts) in text


def test_broken_supplementals_are_dropped():
    from lab.make_supplementals import usable
    good = "I repair old radios with my uncle on Sundays. " * 12
    assert usable(good.strip())
    assert not usable(good + "Word count: 108.") and not usable(good + "And then I") and not usable("Too short.")


def test_split_units_keeps_everything():
    from lab.humanizer import split_units
    text = "One is here. Two is here. Three is here. Four is here. Five is here."
    units = split_units(text)
    assert " ".join(units) == text and len(units) == 2


@pytest.fixture
def plan(monkeypatch):
    """The coach's planner with a stand-in tagger, so no download is needed."""
    from lab import coach

    monkeypatch.setattr(coach, "tagged", lambda s: [(w, "VBD" if w.endswith("ed") else "NN") for w in s.split()])
    return coach.plan


def test_coach_plan(plan):
    truth, mine = "Teamwork is important for every kind of success.", "I learned the true value of working hard."
    plain = "The bus broke down outside Samarkand in the rain."
    long = [plain] * 6
    assert plan([[truth] + long], [[2] + [-1] * 6]) == {(0, 0): "cut"}
    assert plan([[mine] + long], [[2] + [-1] * 6]) == {(0, 0): "ask"}  # about the writer
    assert plan([[truth, "This is why we trained."] + long], [[2, -1] + [-1] * 6]) == {(0, 0): "ask"}  # next one needs it
    assert plan([[truth], long], [[2], [-1] * 6]) == {(0, 0): "ask"}  # only sentence in its paragraph
    assert plan([["Several people wanted to go home before the end."] + long],
                [[2] + [-1] * 6]) == {(0, 0): "ask"}  # something that happened
    assert plan([["It was fine."] + long], [[2] + [-1] * 6]) == {}  # too short to judge


def test_coach_checks_the_next_sentence_before_cutting(plan):
    truth, lean = "Teamwork is important for every kind of success.", "It makes every single person stronger and better."
    rest = ["The bus broke down outside Samarkand in the rain."] * 9
    got = plan([[truth, lean] + rest], [[3, 2] + [-1] * 9])
    assert got[0, 0] == "ask" and got[0, 1] == "cut"


def test_coach_apply_and_questions():
    from lab.coach import QUESTIONS, apply, question_for

    text = [["One.", "Two."], ["Three."]]
    assert apply(text, {}) == "One. Two.\n\nThree."
    assert apply(text, {(0, 1): "New.", (1, 0): ""}) == "One. New."
    first = question_for("Some people liked the plan and others hated it.")
    assert "real person" in first
    assert question_for("Some people liked the plan and others hated it.", [first]) != first
    assert all("?" in q for _, asks in QUESTIONS for q in asks)


def test_messy_keeps_the_words_and_light_spots_rewrites():
    import random

    from lab.casual import light, messy

    text = "I didn't sleep. It was too hot in the bus. We got home at six."
    out = messy(text, random.Random(0), ["lol"])
    plain = lambda t: [w for w in t.lower().replace("'", "").replace(",", "").replace(".", "").split() if w != "lol"]
    assert plain(out) == plain(text)
    assert light(text, "I didn't sleep; it was too hot on the bus. We got home at six.")
    assert not light(text, "Sleep proved impossible in the sweltering vehicle, and dawn had broken by our return.")


def test_spot_tips(monkeypatch):
    from lab import spots

    monkeypatch.setattr(spots, "detail_count", lambda s: 2)
    why = lambda s: [w for w, _ in spots.tips(s)]
    assert why("I used my savings to purchase a case.") == ["formal wording"]
    assert "it announces a lesson" in why("I learned that failing is fine.")
    assert "it is a perfectly balanced pair" in why("Each test helped me grow, and each mistake taught me something new.")
    assert "it ends on a trailing '-ing' phrase" in why("We found a cheaper seller, securing the same iPad for less.")
    assert spots.tips("My dog ate it at the bus stop.") == [
        ("the overall style, no single habit stands out", spots.SAY_IT)]
