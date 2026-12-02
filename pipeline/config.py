"""Pipeline configuration for echo-chamber analysis."""
import os
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent

# Keep third-party downloads and caches inside the repository rather than the
# home directory. Import this module before matplotlib, transformers or convokit,
# since those read their cache locations at import time. setdefault means a value
# already set in the environment wins.
HF_HOME_DIR = REPO_ROOT / ".cache" / "huggingface"
MPLCONFIG_DIR = PIPELINE_DIR / ".mplconfig"
CONVOKIT_DIR = REPO_ROOT / ".convokit"
os.environ.setdefault("HF_HOME", str(HF_HOME_DIR))
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))

CACHE_DIR = PIPELINE_DIR / "cache"
# Archived results of the published run (paper and poster). Nothing writes here.
ARCHIVE_DIR = PIPELINE_DIR / "results"
# New runs write score CSVs and figures here (git-ignored). Change with --out.
OUTPUT_DIR = PIPELINE_DIR / "output"
GRAPHS_DIR = OUTPUT_DIR / "graphs"

CORPUS_NAME = "reddit-corpus-small"

# Stratified sampling
MAX_SUBREDDITS = 40
MAX_THREADS_PER_SUBREDDIT = 25
MAX_COMMENTS_PER_THREAD = 50

# Preset caps (--quick / --medium on CLI)
QUICK_MAX_SUBREDDITS = 3
QUICK_MAX_THREADS_PER_SUBREDDIT = 5
QUICK_MAX_COMMENTS_PER_THREAD = 20
MEDIUM_MAX_SUBREDDITS = 10
MEDIUM_MAX_THREADS_PER_SUBREDDIT = 12
MEDIUM_MAX_COMMENTS_PER_THREAD = 15
MIN_WORD_COUNT = 3
RANDOM_SEED = 42
SHOW_PROGRESS = True
EXCLUDE_NSFW_SUBREDDITS = True

# LDA
LDA_NUM_TOPICS = 10
LDA_MAX_ITER = 20
LDA_DOC_TOPIC_PRIOR = 0.05
LDA_TOPIC_WORD_PRIOR = 0.01
TFIDF_MAX_FEATURES = 10000
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 0.95
LDA_MIN_DOCUMENTS = 3

# BERT models (documented for methods.pdf)
SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
POLITICAL_MODEL = "matous-volf/political-leaning-politics"
POLITICAL_TOKENIZER = "launch/POLITICS"

# Echo-chamber score weights (sum used for normalization)
WEIGHT_TOPIC = 0.30
WEIGHT_POLITICAL = 0.30
WEIGHT_LEAN = 0.25
WEIGHT_SENTIMENT = 0.15

# Cache filenames
UTTERANCES_CACHE = CACHE_DIR / "utterances.parquet"
BERT_COMMENTS_CACHE = CACHE_DIR / "bert_comments.parquet"
THREAD_FEATURES_CACHE = CACHE_DIR / "thread_features.parquet"
SUBREDDIT_FEATURES_CACHE = CACHE_DIR / "subreddit_features.parquet"

THREAD_SCORES_CSV = OUTPUT_DIR / "thread_scores.csv"
SUBREDDIT_SCORES_CSV = OUTPUT_DIR / "subreddit_scores.csv"
ARCHIVE_THREAD_SCORES_CSV = ARCHIVE_DIR / "thread_scores.csv"
ARCHIVE_SUBREDDIT_SCORES_CSV = ARCHIVE_DIR / "subreddit_scores.csv"


def set_output_dir(path) -> None:
    """Point run outputs (score CSVs and figures) at another directory."""
    global OUTPUT_DIR, GRAPHS_DIR, THREAD_SCORES_CSV, SUBREDDIT_SCORES_CSV
    out = Path(path).expanduser().resolve()
    if out == ARCHIVE_DIR:
        raise ValueError(f"{ARCHIVE_DIR} holds the archived results; choose another output directory.")
    OUTPUT_DIR = out
    GRAPHS_DIR = OUTPUT_DIR / "graphs"
    THREAD_SCORES_CSV = OUTPUT_DIR / "thread_scores.csv"
    SUBREDDIT_SCORES_CSV = OUTPUT_DIR / "subreddit_scores.csv"


def scores_csvs() -> tuple[Path, Path]:
    """(thread, subreddit) score CSVs to read: the latest run in OUTPUT_DIR if it has
    both files, otherwise the archived results."""
    if THREAD_SCORES_CSV.exists() and SUBREDDIT_SCORES_CSV.exists():
        return THREAD_SCORES_CSV, SUBREDDIT_SCORES_CSV
    return ARCHIVE_THREAD_SCORES_CSV, ARCHIVE_SUBREDDIT_SCORES_CSV
