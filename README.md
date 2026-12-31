# What Is This About?

Give a program 20,000 news articles, with no labels and no hints. Can it work out what they are about?

**Topic modelling** can. It sorts words into groups that keep turning up together, and each group turns out to be a theme: sport, oil prices, elections, software. This project builds the best-known method, **LDA**, from scratch in NumPy.

Here is a text I made up, with each word coloured by the topic the model gave it. Grey words were ignored.

![A text coloured by topic](images/coloured.png)

Nobody told the model that *Baghdad* and *Iraqi* go together, or that *team* and *season* are about sport. It worked that out by counting.

## How it works

![How it works](images/how-it-works.png)

Every word starts with a random topic, which is nonsense. Then the program visits one word at a time, forgets its topic and picks a new one by asking two questions:

1. **Which topics does this article already use a lot?** An article is usually about one or two things.
2. **Which topics already use this word a lot?** A word usually means the same thing in different articles.

Both answers are plain counts. After a few hundred rounds, order appears out of the noise. This is called **Gibbs sampling**.

### A small example

Suppose the word *goal* appears in an article where 8 words belong to topic A and 2 to topic B. In the whole collection, topic A has used *goal* 30 times and topic B only once. Both questions point to A, so *goal* will almost certainly become A. That makes A even more about sport, which pulls in the next sport word.

## How the code works

The core of [lda.py](src/topicfinder/lda.py) is the two questions multiplied together:

```python
chance = (self.in_doc[d] + self.alpha) * (self.in_topic[:, w] + self.beta) / (self.size + v * self.beta)
t = np.searchsorted(chance.cumsum(), self.rng.random() * chance.sum())
```

The topic is picked **at random**, weighted by the chance. Always taking the best one would lock in the early mistakes.

### Making it fast

The textbook method moves one word at a time, which is slow in Python. I also wrote a version that moves one word from every article at once. The words in a group cannot see each other's latest move, but with thousands of articles that hardly matters. On 1,500 articles:

| | How well the topics fit (higher is better) | Time |
|---|---|---|
| One word at a time | −6.98, −7.02 | 30 s |
| Many words at once | −6.96, −6.98 | 2 s |

*Two runs of each, with different random starts.*

## The topics it found

![The topics](results/topics.png)

## Are they any good?

It is easy to look at a list of words and see a pattern that is not there. So here are two checks that do not rely on opinion.

![Results](results/scores.png)

**1. Do a topic's top words appear together in other articles?** I measured this on 30,000 articles the model had never seen. Random words score −0.55, this LDA +0.10, and scikit-learn's LDA +0.06. One run each, so I would not claim to be better than scikit-learn, only that this works as it should.

**2. Do the topics match real news sections?** Each article comes from one of four sections, which the model never saw. I named each topic after its most common section, then took 7,600 new articles and looked only at their main topic. That gives the right section **81% of the time**. Guessing would give 25%.

## Where it goes wrong

- **Some topics are two things glued together.** Topic 4 mixes the Athens Olympics with medical news, because both talk about *drug* and *test*. Topic 10 puts NASA next to the iPod.
- **You have to choose the number of topics.** I picked 12 because it gave useful detail. By the first check, 4 topics score higher (0.15 against 0.10), because broad topics are full of common words. The numbers cannot make this choice for you.
- **It is a little random.** A different start gives slightly different topics.
- **It ignores word order.** *Dog bites man* and *man bites dog* are the same to it.
- **The world has moved on.** The articles are from around 2004, which is why Arafat and PeopleSoft appear.

## Code map

![Every file and function](docs/code-map.png)

Each box is a file. Orange boxes are the ones you run, and arrows show which file uses which. **[Read the full guide](docs/CODE_MAP.md)** for what each of the 22 functions, classes and methods does, why it is there, and what uses it.

## Run it

```bash
pip install -e .[dev]
python -m pytest                   # needs no data
python download.py                 # 20 MB
python -m topicfinder.evaluate     # about 10 minutes, and saves the model
python -m topicfinder.plots
```

One of the tests makes up articles from three hidden themes, and checks that both versions find exactly those three.

## Credits

- Blei, Ng and Jordan, *Latent Dirichlet Allocation* (2003)
- Griffiths and Steyvers, *Finding Scientific Topics* (2004), for the sampling method
- Newman et al., *Distributed Algorithms for Topic Models* (2009), for moving many words at once
- [AG News](https://huggingface.co/datasets/fancyzhx/ag_news), Zhang, Zhao and LeCun (2015)
