"""Topic homogeneity from LDA document-topic vectors."""
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def topic_homogeneity_from_doc_topics(doc_topic_matrix: np.ndarray) -> float:
    """
    High homogeneity = documents share similar topic mixtures (low diversity).
    Returns value in [0, 1]: 1 = all docs identical topics, 0 = maximally spread.
    """
    n_docs = doc_topic_matrix.shape[0]
    if n_docs < 2:
        return 1.0

    sim = cosine_similarity(doc_topic_matrix)
    # Mean pairwise similarity (exclude diagonal)
    triu_idx = np.triu_indices(n_docs, k=1)
    if len(triu_idx[0]) == 0:
        return 1.0
    mean_sim = float(np.mean(sim[triu_idx]))
    return float(np.clip(mean_sim, 0.0, 1.0))


def topic_diversity_from_doc_topics(doc_topic_matrix: np.ndarray) -> float:
    """Inverse of homogeneity for echo-score merge."""
    return 1.0 - topic_homogeneity_from_doc_topics(doc_topic_matrix)


def topic_homogeneity_across_groups(group_doc_topics: list[np.ndarray]) -> float:
    """
    For subreddit-level: one topic vector per thread (mean of comment-level rows
    or single row per thread doc). Compute homogeneity across thread vectors.
    """
    if not group_doc_topics:
        return np.nan
    stacked = np.vstack([m.mean(axis=0) if m.ndim == 2 and m.shape[0] > 1 else m.reshape(1, -1)[0]
                         for m in group_doc_topics if m.size > 0])
    if stacked.shape[0] < 2:
        return 1.0
    return topic_homogeneity_from_doc_topics(stacked)
