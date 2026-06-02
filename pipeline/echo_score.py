"""Merge features into echo-chamber score."""
import numpy as np
import pandas as pd

import config


def _normalize_series(s: pd.Series) -> pd.Series:
    """Min-max normalize to [0, 1]; constant series -> 0.5."""
    valid = s.dropna()
    if valid.empty:
        return s
    lo, hi = valid.min(), valid.max()
    if hi == lo:
        return pd.Series(0.5, index=s.index)
    return (s - lo) / (hi - lo)


def compute_raw_echo_score(row: pd.Series) -> float:
    """
    Higher score = more echo-chamber-like.
    Uses topic narrowness (1 - diversity), political polarization, lean concentration.
    """
    topic_narrow = 1.0 - row.get("topic_diversity", np.nan)
    if np.isnan(topic_narrow):
        topic_narrow = row.get("topic_homogeneity", np.nan)

    components = []
    weights = []

    if not np.isnan(topic_narrow):
        components.append(topic_narrow)
        weights.append(config.WEIGHT_TOPIC)

    pol_pol = row.get("mean_political_polarization", np.nan)
    if not np.isnan(pol_pol):
        components.append(pol_pol)
        weights.append(config.WEIGHT_POLITICAL)

    lean_share = row.get("dominant_lean_share", np.nan)
    if not np.isnan(lean_share):
        components.append(lean_share)
        weights.append(config.WEIGHT_LEAN)

    sent_pol = row.get("mean_sentiment_polarization", np.nan)
    if not np.isnan(sent_pol):
        components.append(sent_pol)
        weights.append(config.WEIGHT_SENTIMENT)

    if not components:
        return np.nan

    w_sum = sum(weights)
    return sum(c * w / w_sum for c, w in zip(components, weights))


def add_echo_scores(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["echo_chamber_score_raw"] = out.apply(compute_raw_echo_score, axis=1)
    out["echo_chamber_score"] = _normalize_series(out["echo_chamber_score_raw"])
    median = out["echo_chamber_score"].median()
    out["echo_chamber_score_vs_median"] = out["echo_chamber_score"] - median
    out["echo_chamber_rank"] = out["echo_chamber_score"].rank(ascending=False, method="average")
    return out
