"""LDA topic modeling on document collections."""
from dataclasses import dataclass

import numpy as np
from nltk.tokenize import WhitespaceTokenizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import TfidfVectorizer

import config
from topic_homogeneity import topic_diversity_from_doc_topics, topic_homogeneity_from_doc_topics


@dataclass
class LDAResult:
    doc_topic_matrix: np.ndarray
    top_terms_per_topic: list[list[str]]
    topic_homogeneity: float
    topic_diversity: float


def fit_lda(documents: list[str], num_topics: int | None = None) -> LDAResult | None:
    if len(documents) < config.LDA_MIN_DOCUMENTS:
        return None

    tokenizer = WhitespaceTokenizer()
    tfidf = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 1),
        tokenizer=tokenizer.tokenize,
        max_df=config.TFIDF_MAX_DF,
        min_df=config.TFIDF_MIN_DF,
        max_features=config.TFIDF_MAX_FEATURES,
    )
    try:
        train_data = tfidf.fit_transform(documents)
    except ValueError:
        return None

    if train_data.shape[0] < config.LDA_MIN_DOCUMENTS:
        return None

    k = num_topics or config.LDA_NUM_TOPICS
    k = min(k, max(2, train_data.shape[0] - 1))

    model = LatentDirichletAllocation(
        n_components=k,
        doc_topic_prior=config.LDA_DOC_TOPIC_PRIOR,
        topic_word_prior=config.LDA_TOPIC_WORD_PRIOR,
        max_iter=config.LDA_MAX_ITER,
        random_state=config.RANDOM_SEED,
    )
    doc_topic_matrix = model.fit_transform(train_data)

    terms = tfidf.get_feature_names_out()
    top_terms = []
    for component in model.components_:
        top_idx = component.argsort()[-10:][::-1]
        top_terms.append([terms[i] for i in top_idx])

    homogeneity = topic_homogeneity_from_doc_topics(doc_topic_matrix)
    diversity = topic_diversity_from_doc_topics(doc_topic_matrix)

    return LDAResult(
        doc_topic_matrix=doc_topic_matrix,
        top_terms_per_topic=top_terms,
        topic_homogeneity=homogeneity,
        topic_diversity=diversity,
    )
