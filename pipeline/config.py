"""Pipeline configuration for echo-chamber analysis."""
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
CACHE_DIR = PIPELINE_DIR / "cache"
RESULTS_DIR = PIPELINE_DIR / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"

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

THREAD_SCORES_CSV = RESULTS_DIR / "thread_scores.csv"
SUBREDDIT_SCORES_CSV = RESULTS_DIR / "subreddit_scores.csv"
