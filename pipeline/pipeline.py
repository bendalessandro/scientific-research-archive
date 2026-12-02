"""End-to-end echo-chamber feature and scoring pipeline."""
import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from aggregate import aggregate_comments_to_subreddits, aggregate_comments_to_threads
from bert_features import classify_dataframe
from data import load_or_build_utterances, subreddit_thread_documents, thread_documents_from_utterances
from echo_score import add_echo_scores
from lda_features import fit_lda


def run_lda_thread_features(utterances_df: pd.DataFrame) -> pd.DataFrame:
    thread_docs = thread_documents_from_utterances(utterances_df)
    records = []
    items = thread_docs.items()
    if config.SHOW_PROGRESS:
        items = tqdm(items, desc="LDA per thread", unit="thread", dynamic_ncols=True)
    for convo_id, texts in items:
        sub = utterances_df.loc[utterances_df["convo_id"] == convo_id, "subreddit"].iloc[0]
        result = fit_lda(texts)
        if result is None:
            records.append(
                {
                    "convo_id": convo_id,
                    "subreddit": sub,
                    "topic_homogeneity": np.nan,
                    "topic_diversity": np.nan,
                    "lda_n_docs": len(texts),
                }
            )
        else:
            records.append(
                {
                    "convo_id": convo_id,
                    "subreddit": sub,
                    "topic_homogeneity": result.topic_homogeneity,
                    "topic_diversity": result.topic_diversity,
                    "lda_n_docs": len(texts),
                }
            )
    return pd.DataFrame(records)


def run_lda_subreddit_features(utterances_df: pd.DataFrame) -> pd.DataFrame:
    """
    Thread-as-document: one concatenated doc per thread; single LDA fit per subreddit
    so all topic vectors share the same dimension.
    """
    nested = subreddit_thread_documents(utterances_df)
    records = []

    subs = nested.items()
    if config.SHOW_PROGRESS:
        subs = tqdm(subs, desc="LDA per subreddit", unit="subreddit", dynamic_ncols=True)
    for subreddit, convo_map in subs:
        thread_docs = [" ".join(texts) for texts in convo_map.values() if texts]
        result = fit_lda(thread_docs)

        if result is None:
            homogeneity = np.nan
            diversity = np.nan
            n_threads = len(thread_docs)
        else:
            homogeneity = result.topic_homogeneity
            diversity = result.topic_diversity
            n_threads = result.doc_topic_matrix.shape[0]

        records.append(
            {
                "subreddit": subreddit,
                "topic_homogeneity": homogeneity,
                "topic_diversity": diversity,
                "n_threads_lda": n_threads,
            }
        )

    return pd.DataFrame(records)


_SAMPLE_KEY_COLS = ["text", "convo_id", "subreddit"]


def bert_cache_matches(bert_df: pd.DataFrame, utterances_df: pd.DataFrame) -> bool:
    """True if the cached BERT rows are the current sample's comments, row for row."""
    if len(bert_df) != len(utterances_df):
        return False
    if not set(_SAMPLE_KEY_COLS) <= set(bert_df.columns):
        return False
    cached = bert_df[_SAMPLE_KEY_COLS].astype(str).to_numpy()
    current = utterances_df[_SAMPLE_KEY_COLS].astype(str).to_numpy()
    return bool((cached == current).all())


def load_or_classify_bert(utterances_df: pd.DataFrame, force_rebuild: bool = False) -> pd.DataFrame:
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = config.BERT_COMMENTS_CACHE
    if path.exists() and not force_rebuild:
        cached = pd.read_parquet(path)
        if bert_cache_matches(cached, utterances_df):
            return cached
        print(
            f"Cached BERT labels ({len(cached)} rows) do not match the current sample "
            f"({len(utterances_df)} rows); reclassifying."
        )
    print(f"Classifying {len(utterances_df)} comments with BERT...")
    bert_df = classify_dataframe(utterances_df)
    bert_df.to_parquet(path, index=False)
    return bert_df


def build_thread_scores(
    utterances_df: pd.DataFrame,
    bert_df: pd.DataFrame,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    thread_bert = aggregate_comments_to_threads(bert_df)
    thread_lda = run_lda_thread_features(utterances_df)
    merged = thread_bert.merge(thread_lda, on=["convo_id", "subreddit"], how="left")
    return add_echo_scores(merged)


def build_subreddit_scores(
    utterances_df: pd.DataFrame,
    bert_df: pd.DataFrame,
) -> pd.DataFrame:
    sub_bert = aggregate_comments_to_subreddits(bert_df)
    sub_lda = run_lda_subreddit_features(utterances_df)
    merged = sub_bert.merge(sub_lda, on="subreddit", how="left")
    return add_echo_scores(merged)


def run_full_pipeline(force_sample: bool = False, force_bert: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    utterances = load_or_build_utterances(force_rebuild=force_sample)
    print(f"Utterances: {len(utterances)} rows, {utterances['subreddit'].nunique()} subreddits")

    bert_df = load_or_classify_bert(utterances, force_rebuild=force_bert)

    thread_scores = build_thread_scores(utterances, bert_df)
    subreddit_scores = build_subreddit_scores(utterances, bert_df)

    thread_scores.to_csv(config.THREAD_SCORES_CSV, index=False)
    subreddit_scores.to_csv(config.SUBREDDIT_SCORES_CSV, index=False)

    thread_scores.to_parquet(config.THREAD_FEATURES_CACHE, index=False)
    subreddit_scores.to_parquet(config.SUBREDDIT_FEATURES_CACHE, index=False)

    print(f"Wrote {config.THREAD_SCORES_CSV} ({len(thread_scores)} threads)")
    print(f"Wrote {config.SUBREDDIT_SCORES_CSV} ({len(subreddit_scores)} subreddits)")

    return thread_scores, subreddit_scores
