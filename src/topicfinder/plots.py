"""Draw the topics, how they match the news sections, and one text coloured by topic. Run evaluate first."""
import json
import pickle
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .data import SECTIONS, words  # noqa: E402

BLUE, ORANGE, GREEN, GREY = "#2563a8", "#c2571a", "#2e7d4f", "#8a8a8a"
COLOURS = ["#2563a8", "#c2571a", "#2e7d4f", "#7b4aa3", "#b8860b", "#c0392b", "#16808a", "#8e5a3c", "#d6519c", "#5b6b7b", "#6b8e23", "#3f51b5"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 150})
TEXT = ("The president met Iraqi leaders in Baghdad on Monday. In other news, Microsoft released new security software, "
        "oil prices hit a record, and the Boston team won its third game of the season.")


def coloured(model, names, order, path):
    index = {w: i for i, w in enumerate(names)}
    mix, _, _ = model.read([[index[w] for w in words(TEXT) if w in index]])
    fig, ax = plt.subplots(figsize=(10, 2.5))
    fig.canvas.draw()
    x, y, used = 0.0, 1.0, {}
    for token in re.findall(r"\S+", TEXT):
        w = (words(token) or [""])[0]
        topic = None
        if w in index:
            chance = mix[0] * model.words_given_topic()[:, index[w]]
            topic = order.index(int(chance.argmax()))
            used[topic] = used.get(topic, 0) + 1
        style = {"color": COLOURS[topic], "fontweight": "bold"} if topic is not None else {"color": "#aaaaaa"}
        t = ax.text(x, y, token, fontsize=12.5, va="top", transform=ax.transAxes, **style)
        width = t.get_window_extent().transformed(ax.transAxes.inverted()).width
        if x + width > 1:
            x, y = 0.0, y - 0.25
            t.set_position((x, y))
        x += width + 0.008
    for n, topic in enumerate(sorted(used)):
        top = ", ".join(names[i] for i in np.argsort(-model.words_given_topic()[order[topic]])[:3])
        ax.text((n % 3) * 0.34, y - 0.38 - 0.18 * (n // 3), f"■ topic {topic + 1}: {top}", color=COLOURS[topic], fontsize=9, transform=ax.transAxes, va="top")
    ax.axis("off")
    fig.savefig(path, bbox_inches="tight")
    print({t + 1: c for t, c in used.items()})


def main():
    m = json.loads(Path("results/metrics.json").read_text())
    model, names = pickle.loads(Path("artifacts/model.pkl").read_bytes())
    order = [int(i) for i in np.argsort([-t["share_of_words"] for t in m["topics_found"]])]  # biggest topic first
    topics = [m["topics_found"][i] for i in order]
    coloured(model, names, order, "images/coloured.png")

    fig, axes = plt.subplots(3, 4, figsize=(12, 7.6))
    for n, (ax, t) in enumerate(zip(axes.flat, topics)):
        ax.barh(t["words"][:8][::-1], t["weights"][:8][::-1], color=COLOURS[n], height=0.72)
        ax.set_title(f"Topic {n + 1}  ({t['share_of_words']:.0%} of words)", fontsize=10)
        ax.set_xticks([])
        ax.spines[["bottom"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("results/topics.png")

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), width_ratios=[1.25, 1])
    table = np.array([t["articles_by_section"] for t in topics])
    a.imshow(table, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i, row in enumerate(table):
        for j, v in enumerate(row):
            a.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8.5, color="white" if v > 0.6 else "black")
    a.set_xticks(range(4), SECTIONS)
    a.set_yticks(range(len(topics)), [f"{n + 1}: " + ", ".join(t["words"][:3]) for n, t in enumerate(topics)])
    a.set_title("Which news section do each topic's articles come from?", fontsize=10.5)
    a.xaxis.tick_top()
    a.tick_params(length=0)
    a.spines[:].set_visible(False)
    rows = list(m["coherence"].items())[::-1]
    bars = b.barh([k for k, _ in rows], [v for _, v in rows], color=[GREY, BLUE, "#d9d9d9"], height=0.55)
    b.bar_label(bars, fmt="%+.2f", padding=4)
    b.axvline(0, color="#444", lw=1)
    b.set(xlim=(-0.74, 0.26), title="Do the top words appear together elsewhere?", xlabel="Coherence (higher is better, 0 is chance)")
    b.title.set_fontsize(10.5)
    fig.tight_layout()
    fig.savefig("results/scores.png")


if __name__ == "__main__":
    main()
