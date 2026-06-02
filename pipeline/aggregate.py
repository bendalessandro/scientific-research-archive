"""Aggregate comment-level BERT features to thread and subreddit level."""
import numpy as np
import pandas as pd


def dominant_lean_share(leans: pd.Series) -> float:
    if leans.empty:
        return np.nan
    counts = leans.value_counts(normalize=True)
    return float(counts.max())


def ideological_homogeneity(spectrum_scores: pd.Series) -> float:
    """From bert.ipynb: 1 - min(std(spectrum), 1) on political spectrum."""
    if len(spectrum_scores) < 2:
        return 1.0
    dispersion = float(spectrum_scores.std())
    return 1.0 - min(dispersion, 1.0)


def aggregate_bert_group(df: pd.DataFrame) -> dict:
    return {
        "n_comments": len(df),
        "mean_sentiment_polarization": float(df["sentiment_polarization_score"].mean()),
        "mean_political_polarization": float(df["political_polarization_score"].mean()),
        "mean_variance_political_polarization": float(
            df["variance_political_polarization_score"].mean()
        ),
        "dominant_lean_share": dominant_lean_share(df["dominant_political_leaning"]),
        "ideological_homogeneity": ideological_homogeneity(df["political_spectrum_score"]),
        "mean_political_spectrum": float(df["political_spectrum_score"].mean()),
    }


def aggregate_comments_to_threads(bert_df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for convo_id, group in bert_df.groupby("convo_id"):
        subreddit = group["subreddit"].iloc[0]
        agg = aggregate_bert_group(group)
        records.append({"convo_id": convo_id, "subreddit": subreddit, **agg})
    return pd.DataFrame(records)


def aggregate_comments_to_subreddits(bert_df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for subreddit, group in bert_df.groupby("subreddit"):
        agg = aggregate_bert_group(group)
        records.append({"subreddit": subreddit, **agg})
    return pd.DataFrame(records)
