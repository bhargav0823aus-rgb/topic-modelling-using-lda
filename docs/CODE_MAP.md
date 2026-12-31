# Code map: Topic Modelling Using LDA

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)


## Files

| File | What it is for | Uses |
|---|---|---|
| [data.py](../src/topicfinder/data.py) | Cleans the news articles. | nothing else here |
| [lda.py](../src/topicfinder/lda.py) | The topic model. | nothing else here |
| [evaluate.py](../src/topicfinder/evaluate.py) | Checks the topics in ways that need no opinion. | [data.py](#datapy), [lda.py](#ldapy) |
| [plots.py](../src/topicfinder/plots.py) | Draws the topics and the checks. | [data.py](#datapy) |
| [download.py](../download.py) | Fetches the public data this project uses. | nothing else here |

## data.py

Cleans the news articles.

The articles contain leftovers from web pages, such as `#39;` for an apostrophe. These are repaired first. The list `STOP` holds common words and also names of days and news agencies, because they turn up everywhere and would spoil every topic.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`words()`](../src/topicfinder/data.py#L19) | Turns an article into plain words, without very common ones<br>*Takes* `text` | Words such as "the" and "Monday" say nothing about a topic | `coloured` in plots.py, `load` |
| [`load()`](../src/topicfinder/data.py#L24) | Reads the articles and their news sections<br>*Takes* `split` | The sections are used only for checking, never for learning | `main` in evaluate.py |
| [`make_vocab()`](../src/topicfinder/data.py#L29) | Drops words that are very rare or turn up everywhere<br>*Takes* `docs`, `at_least=10`, `at_most=0.1` | Neither kind helps to tell topics apart | `main` in evaluate.py |

## lda.py

The topic model.

Three tables hold everything the model knows: `in_doc` counts the topics in each article, `in_topic` counts the words in each topic, and `size` is the number of words in each topic. Moving a word to another topic means subtracting 1 in one place and adding 1 in another.

`round_exact` is the version to read. `round_fast` does the same for many words at once, which makes it about 15 times faster in Python.

`read` is used for new articles. It only adjusts the mix of the article and leaves the topics alone, because one new article should not change what the model has learned.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class LDA`](../src/topicfinder/lda.py#L15) | Finds topics by guessing, then improving every guess again and again | The main class of this project | `exact_or_fast` in evaluate.py, `main` in evaluate.py, `try_size` in evaluate.py |
| [`.__init__()`](../src/topicfinder/lda.py#L16) | Sets the number of topics and how focused they should be<br>*Takes* `topics=12`, `alpha=0.1`, `beta=0.01`, `seed=0` | Small values mean few topics per article | runs when you create one |
| [`._start()`](../src/topicfinder/lda.py#L20) | Gives every word a random topic and counts everything<br>*Takes* `docs`, `size` | The starting point, before any learning | `.fit()` |
| [`.fit()`](../src/topicfinder/lda.py#L31) | Repeats many rounds of improvement<br>*Takes* `docs`, `vocab_size`, `rounds=200`, `exact=False`, `log=None` | Order appears slowly out of the noise | `exact_or_fast` in evaluate.py, `main` in evaluate.py, `try_size` in evaluate.py |
| [`.round_exact()`](../src/topicfinder/lda.py#L44) | Moves one word at a time | The textbook method: slow, but easy to follow | `.fit()` |
| [`.round_fast()`](../src/topicfinder/lda.py#L59) | Moves one word from every article at once<br>*Takes* `tokens` | About 15 times faster, with the same quality | `.fit()` |
| [`._count()`](../src/topicfinder/lda.py#L75) | Adds or removes a group of words from the counts<br>*Takes* `t`, `w`, `change` | The counts must always match the current topics | `.round_fast()` |
| [`.words_given_topic()`](../src/topicfinder/lda.py#L80) | Gives the chance of each word in each topic | Used to list a topic's top words | `.fit_score()`, `.read()`, `main` in evaluate.py, `try_size` in evaluate.py and 1 more |
| [`.topics_given_doc()`](../src/topicfinder/lda.py#L84) | Gives the mix of topics in each article | Used to find an article's main topic | `.fit_score()`, `main` in evaluate.py |
| [`.fit_score()`](../src/topicfinder/lda.py#L88) | Measures how well the topics explain the text | Shows whether the rounds still help | `.fit()`, `exact_or_fast` in evaluate.py |
| [`.read()`](../src/topicfinder/lda.py#L92) | Works out the topics of new articles<br>*Takes* `docs`, `rounds=50`, `keep=20` | The topics themselves stay fixed | `main` in evaluate.py |

## evaluate.py

Checks the topics in ways that need no opinion.

Both checks use articles that the model has not seen. The number of topics is tested with several values, and each of them twice with different random starts, to see how much is luck.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`coherence()`](../src/topicfinder/evaluate.py#L15) | Measures whether a topic's top words appear together in other articles<br>*Takes* `topics`, `docs_with` | Our eyes find patterns even where there are none | `main` |
| [`table()`](../src/topicfinder/evaluate.py#L33) | Marks which words each article contains<br>*Takes* `docs`, `size` | A quick way to count words that appear together | `main` |
| [`try_size()`](../src/topicfinder/evaluate.py#L40) | Trains a model with a given number of topics<br>*Takes* `job` | Run in parallel for several sizes | `main` |
| [`exact_or_fast()`](../src/topicfinder/evaluate.py#L45) | Compares the two kinds of round<br>*Takes* `docs`, `size`, `k`, `rounds=60` | Checks that the fast one is not worse | `main` |
| [`main()`](../src/topicfinder/evaluate.py#L55) | Trains the model and runs every check | Produces the numbers in the README | you, from the command line |

## plots.py

Draws the topics and the checks.

It needs the saved model in `artifacts/`, because it colours a new text with the topics that were found.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`coloured()`](../src/topicfinder/plots.py#L22) | Colours each word of a text by its topic<br>*Takes* `model`, `names`, `order`, `path` | Shows at a glance what the model does | `main` |
| [`main()`](../src/topicfinder/plots.py#L50) | Draws the coloured text, the topics and the two checks | Produces the pictures in the README | you, from the command line |

## download.py

Fetches the public data this project uses.

Each entry in `FILES` holds an address and a size limit in megabytes. A file that is already there is skipped. If a download turns out larger than its limit, the program stops, because then something other than the expected file is arriving.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../download.py#L13) | Downloads each file once, and stops if a file is larger than expected | The data belongs to others, so it is fetched from them and not stored here | you, from the command line |

## Tests

Each test checks one promise that the code makes.

**[test_topicfinder.py](../tests/test_topicfinder.py)**

- Finds the hidden themes
- Counts always match the labels
- The fit improves
- Reads new articles
- Coherence
- Cleaning
