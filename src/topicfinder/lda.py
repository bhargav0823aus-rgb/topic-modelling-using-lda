"""Latent Dirichlet allocation (LDA): find topics by guessing, then improving every guess again and again.

Each word in each article belongs to one topic, but nobody tells us which. We start with random guesses. Then we
visit each word, forget its topic, and pick a new one by asking two questions:

    1. Which topics does this ARTICLE already use a lot?
    2. Which topics already use this WORD a lot?

Both are plain counts. After enough rounds, words that keep turning up together end up in the same topic.
This is called Gibbs sampling.
"""
import numpy as np


class LDA:
    def __init__(self, topics=12, alpha=0.1, beta=0.01, seed=0):
        """alpha: small means each article has few topics. beta: small means each topic has few words."""
        self.k, self.alpha, self.beta, self.rng = topics, alpha, beta, np.random.default_rng(seed)

    def _start(self, docs, size):
        self.doc = np.repeat(np.arange(len(docs)), [len(d) for d in docs])
        self.word = np.array([w for d in docs for w in d], dtype=np.int64)
        self.place = np.concatenate([np.arange(len(d)) for d in docs]) if docs else np.array([], int)
        self.topic = self.rng.integers(self.k, size=len(self.word))
        self.in_doc = np.zeros((len(docs), self.k))   # how many words of each article are in each topic
        self.in_topic = np.zeros((self.k, size))      # how often each topic uses each word
        np.add.at(self.in_doc, (self.doc, self.topic), 1)
        np.add.at(self.in_topic, (self.topic, self.word), 1)
        self.size = self.in_topic.sum(1)

    def fit(self, docs, vocab_size, rounds=200, exact=False, log=None):
        self._start(docs, vocab_size)
        by_place = [np.flatnonzero(self.place == p) for p in range(self.place.max() + 1)]
        for r in range(rounds):
            if exact:
                self.round_exact()
            else:
                for tokens in by_place:
                    self.round_fast(tokens)
            if log and (r + 1) % 25 == 0:
                log(r + 1, self.fit_score())
        return self

    def round_exact(self):
        """The textbook way: one word at a time."""
        v = self.in_topic.shape[1]
        for i in self.rng.permutation(len(self.word)):
            d, w, t = self.doc[i], self.word[i], self.topic[i]
            self.in_doc[d, t] -= 1  # forget this word's topic
            self.in_topic[t, w] -= 1
            self.size[t] -= 1
            chance = (self.in_doc[d] + self.alpha) * (self.in_topic[:, w] + self.beta) / (self.size + v * self.beta)
            t = np.searchsorted(chance.cumsum(), self.rng.random() * chance.sum())  # pick at random, weighted by chance
            self.in_doc[d, t] += 1
            self.in_topic[t, w] += 1
            self.size[t] += 1
            self.topic[i] = t

    def round_fast(self, tokens):
        """The same step for one word from every article at once.

        The words in one group cannot see each other's latest move. With thousands of articles that hardly matters,
        and it is far faster. A test checks that both ways find the same topics.
        """
        d, w, t = self.doc[tokens], self.word[tokens], self.topic[tokens]
        self.in_doc[d, t] -= 1
        self._count(t, w, -1)
        chance = (self.in_doc[d] + self.alpha) * (self.in_topic[:, w].T + self.beta) / (self.size + self.in_topic.shape[1] * self.beta)
        steps = chance.cumsum(1)
        t = (steps < self.rng.random(len(tokens))[:, None] * steps[:, -1:]).sum(1)
        self.in_doc[d, t] += 1
        self._count(t, w, 1)
        self.topic[tokens] = t

    def _count(self, t, w, change):
        v = self.in_topic.shape[1]
        self.in_topic += change * np.bincount(t * v + w, minlength=self.k * v).reshape(self.k, v)
        self.size += change * np.bincount(t, minlength=self.k)

    def words_given_topic(self):
        p = self.in_topic + self.beta
        return p / p.sum(1, keepdims=True)

    def topics_given_doc(self):
        p = self.in_doc + self.alpha
        return p / p.sum(1, keepdims=True)

    def fit_score(self):
        """Average log probability of each word. Higher means the topics explain the text better."""
        return float(np.log((self.topics_given_doc()[self.doc] * self.words_given_topic()[:, self.word].T).sum(1)).mean())

    def read(self, docs, rounds=50, keep=20):
        """Topic mix for new articles. The topics themselves stay fixed."""
        fixed, new = self.words_given_topic(), LDA(self.k, self.alpha, self.beta, seed=1)
        new._start(docs, self.in_topic.shape[1])
        total = np.zeros_like(new.in_doc)
        groups = [np.flatnonzero(new.place == p) for p in range(new.place.max() + 1)]
        for r in range(rounds):
            for tokens in groups:
                d, t = new.doc[tokens], new.topic[tokens]
                new.in_doc[d, t] -= 1
                steps = ((new.in_doc[d] + self.alpha) * fixed[:, new.word[tokens]].T).cumsum(1)
                t = (steps < new.rng.random(len(tokens))[:, None] * steps[:, -1:]).sum(1)
                new.in_doc[d, t] += 1
                new.topic[tokens] = t
            if r >= rounds - keep:
                total += new.topics_given_doc()
        return total / keep, new.topic, new.doc
