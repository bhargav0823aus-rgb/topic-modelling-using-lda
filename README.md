# Topic Modelling Using LDA

Give a program 20,000 news articles, with no labels and no hints. Can it work out what they are about?

**Topic modelling** can. It sorts words into groups that keep turning up together, and each group turns out to be a theme: sport, oil prices, elections, software. This project builds the best-known method, **LDA**, from scratch in NumPy.

Here is a text I made up, with each word coloured by the topic the model gave it. Grey words were ignored.

![A text coloured by topic](images/coloured.png)

Nobody told the model that *Baghdad* and *Iraqi* go together, or that *team* and *season* are about sport. It worked that out by counting.

## Where this is used

Topic models help when there is too much to read and nobody knows yet what to look for:

- **Newspaper archives.** Historians use them to see when a theme appears, and when it disappears again.
- **Surveys and customer reviews.** Ten thousand free-text answers can be sorted into a dozen themes in minutes.
- **Research.** A model can show how a scientific field has moved from one question to another over the years.

The important point is that nobody has to define the categories first. A classifier finds what you have told it to find. A topic model can surprise you.

**A little history.** LDA was published in 2003 by David Blei, Andrew Ng and Michael Jordan. Three years earlier, biologists had invented nearly the same model for a different purpose: to find out which populations a person's genes come from. Newer methods group texts by their meaning with neural networks. LDA is still popular, because every number in it can be explained.

### The words used on this page

| Term | Meaning |
|---|---|
| Topic | a list of all words, each with a chance. In a sports topic, *game* has a high one |
| Mix | how much of each topic is in one article, for example 70% sport and 30% business |
| Gibbs sampling | improving one guess at a time while all the others stay fixed |
| alpha, beta | two small numbers that say how focused articles and topics should be |

### The story behind the model

LDA imagines that every article was written in a strange way:

![How LDA imagines that an article is written](images/imagined-writer.png)

Nobody writes like that, of course. But it gives the program something to work backwards from. We see only the words at the end. The model has to find the mixes and the topics that would make these words likely.

## How it works

![How it works](images/how-it-works.png)

Every word starts with a random topic, which is nonsense. Then the program visits one word at a time, forgets its topic and picks a new one by asking two questions:

1. **Which topics does this article already use a lot?** An article is usually about one or two things.
2. **Which topics already use this word a lot?** A word usually means the same thing in different articles.

Both answers are plain counts. After a few hundred rounds, order appears out of the noise. This is called **Gibbs sampling**.

### A small example

Suppose the word *goal* appears in an article where 8 words belong to topic A and 2 to topic B. In the whole collection, topic A has used *goal* 30 times and topic B only once. Both questions point to A, so *goal* will almost certainly become A. That makes A even more about sport, which pulls in the next sport word.

**The same example with numbers.** Suppose both topics hold 1,000 words in total, and there are 5,000 different words. With alpha = 0.1 and beta = 0.01, the two questions become:

| | In this article | × Uses *goal* | = Result | Chance |
|---|---|---|---|---|
| Topic A | 8 + 0.1 | 30.01 / 1,050 | 0.2315 | **99.1%** |
| Topic B | 2 + 0.1 | 1.01 / 1,050 | 0.0020 | 0.9% |

The two small extra numbers keep every door open. Without them, a topic that has never used a word could never start to use it. They also set the style of the result. A small alpha says that an article is about few things, and a small beta says that a topic uses few words.

## How the code works

The core of [lda.py](src/topicfinder/lda.py) is the two questions multiplied together:

```python
chance = (self.in_doc[d] + self.alpha) * (self.in_topic[:, w] + self.beta) / (self.size + v * self.beta)
t = np.searchsorted(chance.cumsum(), self.rng.random() * chance.sum())
```

The topic is picked **at random**, weighted by the chance. Always taking the best one would lock in the early mistakes.

**Watching it learn.** After each block of rounds, the code measures how well the topics explain the text:

| Rounds | 25 | 50 | 100 | 200 | 300 |
|---|---|---|---|---|---|
| Fit (higher is better) | −7.38 | −7.25 | −7.19 | −7.17 | −7.16 |

Most of the order appears in the first 50 rounds. After that, the improvements get smaller and smaller. The full training goes through 382,277 words 300 times and takes a little over a minute.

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

### How the first check works

Take two words from the same topic. Suppose one is in 2% of all articles and the other in 1%. If they had nothing to do with each other, they would meet in 2% × 1% = 0.02% of the articles. In reality they meet in 0.5%, which is 25 times as often.

The score, called NPMI, turns this into a number between −1 (never together) and +1 (always together). Here it would be log(25) / −log(0.005) = **0.61**. A topic gets the average over all pairs of its ten strongest words.

The articles used for this check are not the ones that the model learned from. Otherwise it would only prove that the model has a good memory.

### Which sections are easy?

| Section | Sport | World | Sci/Tech | Business |
|---|---|---|---|---|
| Right | 94% | 85% | 73% | 72% |

Sport has a language of its own. Technology and business overlap: is an article about Microsoft's profits one or the other? The newspaper had to choose, and the model sometimes chooses differently.

## Where it goes wrong

- **Some topics are two things glued together.** Topic 4 mixes the Athens Olympics with medical news, because both talk about *drug* and *test*. Topic 10 puts NASA next to the iPod.
- **You have to choose the number of topics.** I picked 12 because it gave useful detail. By the first check, 4 topics score higher (0.15 against 0.10), because broad topics are full of common words. The numbers cannot make this choice for you.
- **It is a little random.** A different start gives slightly different topics.
- **It ignores word order.** *Dog bites man* and *man bites dog* are the same to it.
- **The world has moved on.** The articles are from around 2004, which is why Arafat and PeopleSoft appear.

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 22 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

## Run it

```bash
pip install -e .[dev]
python -m pytest                   # needs no data
python download.py                 # 20 MB
python -m topicfinder.evaluate     # about 10 minutes, and saves the model
python -m topicfinder.plots
```

One of the tests makes up articles from three hidden themes, and checks that both versions find exactly those three.

## Questions you might ask

**Who gives the topics their names?** You do. The model only returns lists of words with numbers. Seeing *oil, prices, dollar, growth* and calling it "economy" is up to a person.

**Why does the new topic have to be picked at random?** Because the first guesses are nonsense. If the program always took the best option, it would hold on to whatever pattern the random start happened to contain. A little chance lets it leave such dead ends.

**Can one word have several topics?** Yes, and that is a strength. *Court* can belong to a trial in one article and to a tennis match in another. The question about the article decides.

**What would come next?** A sensible way to choose the number of topics. One idea is to train several times with different random starts, and to keep the number at which the same topics return each time.

## Credits

- Blei, Ng and Jordan, *Latent Dirichlet Allocation* (2003)
- Griffiths and Steyvers, *Finding Scientific Topics* (2004), for the sampling method
- Newman et al., *Distributed Algorithms for Topic Models* (2009), for moving many words at once
- [AG News](https://huggingface.co/datasets/fancyzhx/ag_news), Zhang, Zhao and LeCun (2015)
