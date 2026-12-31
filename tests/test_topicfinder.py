import numpy as np
import pytest

from topicfinder.data import make_vocab, words
from topicfinder.evaluate import coherence, table
from topicfinder.lda import LDA

# Three made-up themes with ten words each. Every article mixes at most two of them.
RNG = np.random.default_rng(0)
DOCS = []
for _ in range(300):
    a, b = RNG.choice(3, 2, replace=False)
    DOCS.append([int(RNG.integers(10) + 10 * (a if RNG.random() < 0.8 else b)) for _ in range(30)])


def themes(model):
    return {frozenset(int(w) // 10 for w in np.argsort(-row)[:10]) for row in model.words_given_topic()}


@pytest.mark.parametrize("exact", [True, False])
def test_finds_the_hidden_themes(exact):
    model = LDA(3, seed=1).fit(DOCS, 30, 15 if exact else 60, exact=exact)
    assert themes(model) == {frozenset({0}), frozenset({1}), frozenset({2})}


def test_counts_always_match_the_labels():
    m = LDA(4).fit(DOCS[:50], 30, 3)
    again = np.zeros_like(m.in_topic)
    np.add.at(again, (m.topic, m.word), 1)
    assert (again == m.in_topic).all() and (m.in_doc.sum(1) == 30).all() and m.size.sum() == 1500


def test_the_fit_improves():
    scores = []
    LDA(3).fit(DOCS, 30, 50, log=lambda r, s: scores.append(s))
    start = LDA(3)
    start._start(DOCS, 30)
    assert scores[-1] > start.fit_score() + 0.3


def test_reads_new_articles():
    model = LDA(3, seed=1).fit(DOCS, 30, 60)
    mix, _, _ = model.read([[0, 1, 2, 3, 4, 5], [20, 21, 22, 23, 24]])
    assert mix.sum(1) == pytest.approx([1, 1]) and mix.max(1).min() > 0.8 and mix[0].argmax() != mix[1].argmax()


def test_coherence():
    seen = table([[0, 1], [0, 1], [2], [3], [0, 1], [2, 3]], 4)
    together, apart = coherence([[0, 1], [0, 2]], seen)
    assert together == pytest.approx(1) and apart == -1


def test_cleaning():
    assert words("Oil prices #39;s rise &lt;b&gt;again&lt;/b&gt; in the U.S.") == ["oil", "prices", "rise"]
    assert make_vocab([["a", "b"], ["a", "c"], ["a", "b"]], 2, 0.9)[0] == ["b"]
