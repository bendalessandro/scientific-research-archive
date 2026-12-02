"""BERT sentiment and political-leaning classification."""
from dataclasses import dataclass

import config  # sets cache locations; must come before transformers

import pandas as pd
from tqdm import tqdm
from transformers import pipeline

_sentiment_classifier = None
_political_classifier = None


def variance_polarization_score(left: float, center: float, right: float) -> float:
    return (left + right) - (right - left) ** 2


def _get_sentiment_classifier():
    global _sentiment_classifier
    if _sentiment_classifier is None:
        print("Loading sentiment model...")
        _sentiment_classifier = pipeline(
            "text-classification",
            model=config.SENTIMENT_MODEL,
            truncation=True,
            max_length=512,
            top_k=None,
        )
    return _sentiment_classifier


def _get_political_classifier():
    global _political_classifier
    if _political_classifier is None:
        print("Loading political leaning model...")
        _political_classifier = pipeline(
            "text-classification",
            model=config.POLITICAL_MODEL,
            tokenizer=config.POLITICAL_TOKENIZER,
            truncation=True,
            max_length=512,
            top_k=None,
        )
    return _political_classifier


@dataclass
class CommentClassification:
    text: str
    convo_id: str
    subreddit: str
    dominant_sentiment: str
    positive_probability: float
    neutral_probability: float
    negative_probability: float
    sentiment_spectrum_score: float
    sentiment_polarization_score: float
    dominant_political_leaning: str
    left_probability: float
    center_probability: float
    right_probability: float
    political_spectrum_score: float
    political_polarization_score: float
    variance_political_polarization_score: float


def classify_comment(text: str, convo_id: str, subreddit: str) -> CommentClassification:
    sentiment_out = _get_sentiment_classifier()(text)[0]
    sent_probs = {item["label"].lower(): item["score"] for item in sentiment_out}

    pos = sent_probs.get("positive", 0.0)
    neu = sent_probs.get("neutral", 0.0)
    neg = sent_probs.get("negative", 0.0)
    sent_pol = pos + neg
    dom_sent = max(sent_probs, key=sent_probs.get).capitalize()

    pol_out = _get_political_classifier()(text)[0]
    pol_probs = {item["label"].lower(): item["score"] for item in pol_out}

    left = pol_probs.get("left", pol_probs.get("label_0", 0.0))
    center = pol_probs.get("center", pol_probs.get("label_1", 0.0))
    right = pol_probs.get("right", pol_probs.get("label_2", 0.0))
    pol_pol = left + right
    var_pol = variance_polarization_score(left, center, right)

    if left > right and left > center:
        dom_lean = "Left"
    elif right > left and right > center:
        dom_lean = "Right"
    else:
        dom_lean = "Center"

    return CommentClassification(
        text=text,
        convo_id=convo_id,
        subreddit=subreddit,
        dominant_sentiment=dom_sent,
        positive_probability=round(pos, 4),
        neutral_probability=round(neu, 4),
        negative_probability=round(neg, 4),
        sentiment_spectrum_score=round(pos - neg, 4),
        sentiment_polarization_score=round(sent_pol, 4),
        dominant_political_leaning=dom_lean,
        left_probability=round(left, 4),
        center_probability=round(center, 4),
        right_probability=round(right, 4),
        political_spectrum_score=round(right - left, 4),
        political_polarization_score=round(pol_pol, 4),
        variance_political_polarization_score=round(var_pol, 4),
    )


def classifications_to_dataframe(rows: list[CommentClassification]) -> pd.DataFrame:
    return pd.DataFrame([r.__dict__ for r in rows])


def classify_dataframe(
    utterances_df: pd.DataFrame,
    show_progress: bool | None = None,
) -> pd.DataFrame:
    if show_progress is None:
        show_progress = config.SHOW_PROGRESS

    rows = []
    iterator = utterances_df.itertuples(index=False, name=None)
    if show_progress:
        iterator = tqdm(
            iterator,
            total=len(utterances_df),
            desc="BERT (sentiment + political)",
            unit="comment",
            dynamic_ncols=True,
        )

    for text, convo_id, subreddit in iterator:
        rows.append(classify_comment(text, convo_id, subreddit))

    return classifications_to_dataframe(rows)
