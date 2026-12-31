"""Do the topics make sense? Two checks that do not need a person's opinion."""
import argparse
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import SECTIONS, load, make_vocab
from .lda import LDA


def coherence(topics, docs_with):
    """Do a topic's top words really turn up together in OTHER articles? From -1 (never) to 1 (always). 0 is chance.

    docs_with: a true/false table with one row per article and one column per word. This measure is called NPMI.
    """
    n, out = len(docs_with), []
    for top in topics:
        seen = docs_with[:, top]
        alone, pairs = seen.mean(0), (seen.T.astype(np.float32) @ seen.astype(np.float32)) / n
        scores = []
        for i in range(len(top)):
            for j in range(i):
                both = pairs[i, j]
                scores.append(-1.0 if both == 0 else 1.0 if both == 1 else np.log(both / (alone[i] * alone[j])) / -np.log(both))
        out.append(float(np.mean(scores)))
    return out


def table(docs, size):
    t = np.zeros((len(docs), size), bool)
    for i, d in enumerate(docs):
        t[i, d] = True
    return t


def try_size(job):
    docs, size, k, seed, rounds = job
    return k, [np.argsort(-row)[:10] for row in LDA(k, seed=seed).fit(docs, size, rounds).words_given_topic()]


def exact_or_fast(docs, size, k, rounds=60):
    """Does moving many words at once change the result? Compare both ways on the same small set of articles."""
    out = {"articles": len(docs), "rounds": rounds}
    for name, exact in (("one word at a time", True), ("many words at once", False)):
        t = time.time()
        fits = [LDA(k, seed=s).fit(docs, size, rounds, exact=exact).fit_score() for s in range(2)]
        out[name] = {"fit": [round(f, 3) for f in fits], "seconds": round((time.time() - t) / 2, 1)}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--articles", type=int, default=20_000)
    p.add_argument("--topics", type=int, default=12)
    p.add_argument("--rounds", type=int, default=300)
    a = p.parse_args()
    all_docs, all_labels = load("train")
    order = np.random.default_rng(0).permutation(len(all_docs))
    learn, other = order[: a.articles], order[a.articles: a.articles + 30_000]
    names, index = make_vocab([all_docs[i] for i in learn])
    number = lambda docs: [[index[w] for w in d if w in index] for d in docs]
    docs, labels = number([all_docs[i] for i in learn]), np.array([all_labels[i] for i in learn])
    other_table = table(number([all_docs[i] for i in other]), len(names))
    print(f"{len(docs)} articles, {sum(map(len, docs)):,} words, vocabulary {len(names):,}", flush=True)
    top = lambda m, n=10: [np.argsort(-row)[:n] for row in m.words_given_topic()]

    k, curve = a.topics, {}
    with ProcessPoolExecutor(3) as pool:
        for size, found in pool.map(try_size, [(docs, len(names), size, s, 100) for size in (4, 8, 12, 20, 30) for s in range(2)]):
            curve.setdefault(size, []).append(round(float(np.mean(coherence(found, other_table))), 4))
            print("topics", size, "coherence", curve[size], flush=True)
    speed = exact_or_fast(docs[:1500], len(names), k)
    print(speed, flush=True)
    start, progress = time.time(), []
    model = LDA(k).fit(docs, len(names), a.rounds, log=lambda r, s: progress.append([r, round(s, 4)]))
    seconds = time.time() - start

    rng = np.random.default_rng(0)
    often = np.bincount([w for d in docs for w in d], minlength=len(names)).astype(float)
    chance = [rng.choice(len(names), 10, replace=False, p=often / often.sum()) for _ in range(200)]
    scores = {"random common words": round(float(np.mean(coherence(chance, other_table))), 4), "this LDA": round(float(np.mean(coherence(top(model), other_table))), 4)}
    try:
        from scipy import sparse
        from sklearn.decomposition import LatentDirichletAllocation
        counts = sparse.csr_matrix((np.ones(sum(map(len, docs))), (np.repeat(np.arange(len(docs)), [len(d) for d in docs]), [w for d in docs for w in d])), (len(docs), len(names)))
        t = time.time()
        other_lda = LatentDirichletAllocation(k, doc_topic_prior=0.1, topic_word_prior=0.01, max_iter=30, learning_method="batch", random_state=0).fit(counts)
        scores["scikit-learn's LDA"] = round(float(np.mean(coherence([np.argsort(-r)[:10] for r in other_lda.components_], other_table))), 4)
        sk_seconds = round(time.time() - t, 1)
    except ImportError:
        sk_seconds = None

    # Name each topic after the news section it matches best, then see if the main topic of NEW articles gives the right section.
    mix = np.zeros((k, 4))
    np.add.at(mix, (model.topics_given_doc().argmax(1), labels), 1)
    test_docs, test_labels = load("test")
    numbered = number(test_docs)
    keep = [i for i, d in enumerate(numbered) if d]
    new_mix, _, _ = model.read([numbered[i] for i in keep])
    truth, guess = np.array(test_labels)[keep], mix.argmax(1)[new_mix.argmax(1)]
    report = {"articles": len(docs), "words": sum(map(len, docs)), "vocabulary": len(names), "topics": k, "rounds": a.rounds, "train_seconds": round(seconds, 1),
              "sklearn_seconds": sk_seconds, "coherence": scores, "coherence_by_number_of_topics": curve, "exact_or_fast": speed, "fit_by_round": progress,
              "section_from_main_topic": {"new_articles": len(keep), "right": round(float((guess == truth).mean()), 4), "chance": 0.25,
                                          "by_section": {s: round(float((guess[truth == i] == i).mean()), 4) for i, s in enumerate(SECTIONS)}},
              "topics_found": [{"words": [names[i] for i in top(model, 12)[t]], "weights": [round(float(model.words_given_topic()[t, i]), 4) for i in top(model, 12)[t]],
                                "share_of_words": round(float(model.size[t] / model.size.sum()), 3), "coherence": round(coherence([top(model)[t]], other_table)[0], 3),
                                "articles_by_section": (mix[t] / max(mix[t].sum(), 1)).round(3).tolist()} for t in range(k)]}
    Path("results").mkdir(exist_ok=True)
    Path("artifacts").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps(report, indent=2))
    Path("artifacts/model.pkl").write_bytes(pickle.dumps((model, names)))
    print(json.dumps({x: v for x, v in report.items() if x != "topics_found"}, indent=1))
    for t in sorted(report["topics_found"], key=lambda t: -t["share_of_words"]):
        print(t["share_of_words"], t["coherence"], t["articles_by_section"], " ".join(t["words"]))


if __name__ == "__main__":
    main()
