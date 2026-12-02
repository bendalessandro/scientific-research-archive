# Which artificial intelligence and natural language processing techniques are effective at quantifying and identifying echo chambers on the internet?

A pipeline that scores Reddit communities on how echo-chamber-like their discourse is, from text alone. It runs LDA topic modeling and two pretrained BERT classifiers (sentiment and political lean) over a sample of threads, then merges the features into one weighted index per thread and per subreddit.

Built by Ben D'Alessandro for Scientific Research, Westtown School, 2026. Advised by Dr. Tyler Kochel.

> **Note:** This project is now **archived**. See [STATUS.md](./STATUS.md) for project status.

**Start here:** Read the [research paper](project/final_paper/research_paper_final.pdf) ([abstract](project/final_paper/abstract_final.pdf)) and the [conference poster](project/poster/research_poster_final.pdf) in `project/` to gain a comprehensive understanding of the full study, its figures, and the results.

![Echo-chamber analysis pipeline](pipeline/results/graphs/01_pipeline_flowchart.png)

**Research questions**

1. How can AI be used to build a framework that identifies echo chambers on the internet?
2. Which AI and NLP techniques work for *quantifying and identifying* echo chambers from text alone?

---

## Background and motivation

In an echo chamber, people hear their own beliefs repeated back with little room for disagreement. Researchers describe it along two axes: interaction structure (who talks to whom) and content homogeneity (how alike a community's posts are in topic and tone).

Three papers shape the approach:

| Study | What this project takes from it |
|-------|--------------------------------|
| **Cinelli et al. (2021)** | Defines echo chambers through homophily in interaction networks and bias in information diffusion. Shows the effect changes with the platform and with how much control users have over their own feed. |
| **Garimella et al. (2018)** | Gives political discourse a quantitative treatment: "production polarity," and media "gatekeepers" who read both sides but post for one. |
| **Jiang et al. (2021)** | Ties partisanship to what users share and to their reach, using a task-specific BERT ("Retweet-BERT") for user polarity. |

Earlier work splits in two directions. One line quantifies echo chambers but skips modern NLP. The other builds BERT and LLM methods but rarely points them at echo-chamber measurement, and when it does, the target is usually COVID-19 misinformation on large platforms rather than politics on smaller pseudonymous forums. We bridge the two: LDA and BERT features feed the echo-chamber metrics from the literature.

---

## Approach

The study is observational and quasi-experimental. We choose and tune the model's inputs and weights, but nothing is randomized and no variable is manipulated. That fits the data: a large archive of real Reddit activity, which rules out a controlled experiment.

No dataset labels which subreddits are "really" echo chambers, so the model ranks threads and subreddits against each other within a single run rather than classifying them. The composite score measures how concentrated a community's discourse is across topic, ideology, and tone, and treats that concentration as a proxy for echo-chamber dynamics. A high score is not proof of a network-level echo chamber.

**Headline finding.** Over the 40 largest subreddits (by conversation count, NSFW excluded) in ConvoKit's `reddit-corpus-small` (997 threads), topic narrowness (low LDA topic diversity) tracked the raw score at r ≈ 0.70. The BERT political and sentiment features tracked it far less; political extremity and topic diversity correlate at only r ≈ 0.18. Topic concentration set the ranking, and the political and sentiment signals shifted it much less.

---

## Repository layout

```
├── README.md
├── requirements.txt             Direct dependencies (Python 3.13)
├── activate_env.sh              Create venv13 on first run, then activate it
│
├── project/                     Write-up and deliverables
│   ├── methods.pdf              Materials and procedures
│   ├── final_paper/
│   │   ├── research_paper_final.pdf   Full paper, intro to conclusion, with references
│   │   └── abstract_final.pdf
│   └── poster/
│       ├── research_poster_final.pdf
│       └── research_poster_final.pptx
│
├── pipeline/                    The echo-chamber pipeline
│   ├── run_pipeline.py          CLI entry point
│   ├── pipeline.py              Orchestration
│   ├── config.py                Sample sizes, LDA/BERT settings, score weights
│   ├── data.py                  ConvoKit load and stratified sampling
│   ├── subreddit_filters.py     NSFW subreddit exclusion (blocklist and name patterns)
│   ├── preprocess.py            Drop [removed]/[deleted], bots, replies under 3 words
│   ├── lda_features.py          TF-IDF and Latent Dirichlet Allocation
│   ├── topic_homogeneity.py     Cosine similarity of document-topic vectors
│   ├── bert_features.py         Sentiment and political-lean classification
│   ├── aggregate.py             Roll comment-level labels up to thread and subreddit
│   ├── echo_score.py            Merge features into the weighted echo-chamber score
│   ├── poster_viz.py            Rebuild the 13 poster figures
│   ├── analysis.ipynb / poster_graphs.ipynb   Analysis and figure notebooks
│   ├── cache/                   Parquet caches (git-ignored)
│   ├── output/                  New runs: score CSVs and graphs/ (git-ignored)
│   └── results/                 Archived published run (runs never write here)
│       ├── thread_scores.csv        997 threads by features and score
│       ├── subreddit_scores.csv     40 subreddits by features and score
│       └── graphs/                  13 poster PNGs
│
└── exploratory/                 Early standalone experiments that led to the pipeline
    └── bert.ipynb / lda.ipynb / vectors.{py,ipynb} / subreddit_pull.{py,ipynb}
```

---

## The pipeline

```
ConvoKit reddit-corpus-small
  → stratified sample      top 40 subreddits by conversation count,
                           NSFW removed first, capped threads/comments, fixed seed
  → preprocess             remove [removed]/[deleted], bot speakers, replies under 3 words
  → LDA (per thread and per subreddit)
        topic_diversity = 1 − mean pairwise cosine similarity of document-topic vectors
  → BERT sentiment         positive / neutral / negative   → sentiment polarization
  → BERT political lean    left / center / right            → political polarization,
                                                              lean concentration, spectrum
  → aggregate              comment-level labels → thread and subreddit rows
  → echo_score.py          weighted mean of the components below, then min-max
                           normalized to [0, 1] within the run
```

**Score components and weights** (`config.py`, renormalized over whatever features a row has):

| Component | Meaning | Weight |
|-----------|---------|:------:|
| Topic narrowness (`1 − topic_diversity`) | How tightly the talk clusters around a few topics | 0.30 |
| Mean political polarization | P(left) + P(right), excluding center | 0.30 |
| Dominant lean share | Fraction of comments sharing the majority political label | 0.25 |
| Mean sentiment polarization | P(positive) + P(negative), excluding neutral | 0.15 |

Each run min-max normalizes its own raw scores, so a rank only means something next to the other communities in that same run. Scores from different runs do not compare, and there is no absolute scale.

---

## Running it

Python 3.13. Set up the environment once, from the repository root:

```bash
python3.13 -m venv venv13
source venv13/bin/activate
pip install --no-cache-dir -r requirements.txt
```

`source activate_env.sh` does the same in one step, from bash or zsh and from any directory. It creates `venv13` on first run, then activates it.

Then run the pipeline from `pipeline/`:

```bash
cd pipeline

python run_pipeline.py --resample                       # full run: 40 subreddits, ~997 threads
python run_pipeline.py --quick --resample --reclassify  # smoke test (~5 min): 3 subreddits
python run_pipeline.py --medium --resample --reclassify # balanced (~15-25 min on Apple GPU)
python run_pipeline.py --reclassify                     # re-run BERT only, keep the sample
python poster_viz.py                                    # rebuild the figures into output/graphs/
```

`--resample` rebuilds the stratified sample. `--reclassify` forces BERT to run again; it also runs automatically whenever the cached labels don't match the current sample. `--no-progress` hides the tqdm bars. `--out DIR` writes the score CSVs somewhere other than `pipeline/output/`, and `poster_viz.py --out DIR` reads that run and writes its figures into `DIR/graphs/`.

The first run needs internet access. It downloads the ConvoKit corpus from Cornell and the two classifiers from Hugging Face (roughly 1 GB of model weights). Downloads and caches stay inside the repository, all git-ignored:

| What | Where |
|------|-------|
| ConvoKit corpus | `.convokit/` |
| Hugging Face models | `.cache/huggingface/` |
| Matplotlib font cache | `pipeline/.mplconfig/` |

`pipeline/config.py` sets these locations, and `activate_env.sh` exports the same ones for notebooks. If `HF_HOME` or `MPLCONFIGDIR` is already set in your shell, that value wins.

The run writes `thread_scores.csv` and `subreddit_scores.csv` to `pipeline/output/`, plus Parquet feature and label caches under `pipeline/cache/`. The archived results of the published run in `pipeline/results/` are never overwritten. `poster_viz.py` and the notebooks read the latest run in `output/` if there is one, otherwise the archived results. Figures 12 and 13 need the BERT label cache from the same run, so on a fresh clone `poster_viz.py` builds the other 11 and skips those two.

---

## Data and models

**Corpus.** Cornell ConvoKit's `reddit-corpus-small`: archived Reddit posts and comments through October 2018, with post titles, body text, full thread text, usernames, and conversation IDs. The pipeline reads this archive rather than live Reddit, whose terms of service forbid scraping.

**Sampling** (`data.py`, `config.py`). `data.py` groups conversations by subreddit and removes NSFW subreddits first, using a blocklist and name patterns from `subreddit_filters.py` since ConvoKit carries no `over_18` flag. It then keeps the 40 subreddits with the most conversations and caps each subreddit at 25 threads and each thread at 50 comments. A fixed random seed keeps the sample reproducible.

**Preprocessing** (`preprocess.py`). `preprocess.py` drops empty and whitespace-only comments, `[removed]` and `[deleted]` markers, bot accounts (`AutoModerator` and any name ending in `bot`), and replies shorter than three words.

We designed two levels of analysis and built the first:

- **Forum level** (built): topic and tone features per subreddit and per thread.
- **User and network level** (not built): reply graphs, cross-subreddit behavior, and gatekeeper detection in Garimella's sense. We also considered a comparison against the Stanford SNAP Facebook ego networks and set it aside to keep the scope manageable.

**Models** run through Hugging Face `transformers` as `text-classification` pipelines, `max_length=512`, each returning all class probabilities:

| Purpose | Checkpoint |
|---------|-----------|
| Sentiment (pos / neu / neg) | `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| Political lean (left / center / right) | `matous-volf/political-leaning-politics` (tokenizer `launch/POLITICS`) |

**Stack.** ConvoKit (corpus access), pandas (tabular data), NLTK (tokenization), scikit-learn (TF-IDF and `LatentDirichletAllocation`), Hugging Face `transformers` with PyTorch (BERT), matplotlib and seaborn (figures). Pinned in `requirements.txt`.

---

## Results snapshot

The figures and numbers here come from the archived published run in `pipeline/results/` (40 subreddits, 997 threads), not from whatever you run next; new runs write to `pipeline/output/`. Raw subreddit scores run from 0.591 to 0.728, with a median of 0.661. That is a tight band, so the gaps between communities are small.

| | Subreddits |
|--|--|
| **Highest** (most echo-chamber-like) | r/Movies, r/Drugs, r/Relationships |
| **Lowest** | r/Libertarian, r/UnitedKingdom, r/guns |

![Subreddits ranked by deviation from the median score](pipeline/results/graphs/04_subreddit_ranking_raw.png)

Topic narrowness carries the ranking. It correlates with the raw score at r ≈ 0.70, while sentiment polarization correlates with almost nothing (r ≈ 0.10).

![Correlation between features and the composite score](pipeline/results/graphs/08_correlation_heatmap.png)

The paper and poster carry the rest: score distributions, the diversity-versus-politics scatter, and a r/Movies versus r/Libertarian case study ([paper](project/final_paper/research_paper_final.pdf), [poster](project/poster/research_poster_final.pdf)).

---

## Ethics

The data is public and pseudonymous. The project involves no participants, interviews, or surveys, so it required no IRB review. The corpus includes usernames, and we do not link them to real identities. We selected subreddits by traffic rank, so the sample reflects active, text-heavy Reddit rather than the platform as a whole.

---

## Limitations

- **Text only.** No reply graph, user history, or network layer. The score reflects how concentrated the language is, a narrower claim than a network-level echo chamber.
- **A sample, not the full corpus.** The cap came from compute, not from a shortage of data.
- **Weights come from theory.** The merge formula follows the literature and has no calibration against labeled echo-chamber data.
- **Ranks are relative.** Per-run normalization means a score carries no meaning across runs or against a fixed threshold.

---

## Broader aims

- **Media literacy.** Offer readers a way to gauge whether a community they follow behaves like an echo chamber.
- **Platform and policy.** Support efforts to curb polarization and misinformation. This aim is aspirational.

---

## References

- Blei, D. M., Ng, A. Y., & Jordan, M. I. (2003). Latent Dirichlet Allocation. *JMLR*, 3.
- Del Vicario, M., et al. (2016). The spreading of misinformation online. *PNAS*, 113(3).
- Garimella, K., et al. (2018). Political discourse on social media. *WWW '18*.
- Cinelli, M., et al. (2021). The echo chamber effect on social media. *PNAS*, 118(9).
- Jiang, J., Ren, X., & Ferrara, E. (2021). Social media polarization and echo chambers in the context of COVID-19. *JMIRx Med*, 2(3).
- Wan, B., et al. (2024). Emotion-cognitive reasoning integrated BERT for sentiment analysis. *Information Processing & Management*, 61(2).
- Pha, L. A., & Tran, T. K. (2025). Leveraging large language models for sentiment analysis. *Computers and Electrical Engineering*, 127.
- *Echo chamber (media)*. Wikipedia.
- Cornell ConvoKit, subreddit corpus documentation.
