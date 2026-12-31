import html
import os
import re
from collections import Counter
from pathlib import Path

import pandas as pd

DATA = Path(os.environ.get("DATA_DIR", "data"))
SECTIONS = ["World", "Sports", "Business", "Sci/Tech"]
STOP = frozenset("""a about above after again against all also am an and any are as at be because been before being below between both but by can
could did do does doing down during each few for from further had has have having he her here hers him his how i if in into is it its itself just
me more most my new no nor not now of off on once one only or other our out over own said same say says she should so some such than that the their them
then there these they this those through to too two under until up very was we were what when where which while who whom why will with would you your
monday tuesday wednesday thursday friday saturday sunday first last next second three week year years time day today yesterday
ap reuters afp com www http href gt lt quot amp nbsp fullquote target stocks aspx ticker quickinfo inc corp""".split())


def words(text):
    text = re.sub(r"<[^>]+>", " ", html.unescape(html.unescape(text.replace("#39;", "'").replace("\\", " "))))
    return [w for w in re.findall(r"[a-z]{3,}", re.sub(r"'s\b|'", "", text.lower())) if w not in STOP]


def load(split):
    t = pd.read_parquet(DATA / f"agnews_{split}.parquet")
    return [words(x) for x in t["text"]], t["label"].tolist()


def make_vocab(docs, at_least=10, at_most=0.1):
    """Drop words that are very rare, or that turn up everywhere."""
    seen = Counter(w for d in docs for w in set(d))
    names = sorted(w for w, c in seen.items() if at_least <= c <= at_most * len(docs))
    return names, {w: i for i, w in enumerate(names)}
