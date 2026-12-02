"""Load ConvoKit corpus and build stratified samples."""
from collections import defaultdict
import random

import config  # sets cache locations; must come before convokit

import pandas as pd
from convokit import Corpus, download

from preprocess import should_keep_utterance
from subreddit_filters import is_nsfw_subreddit


def load_corpus(corpus_name: str | None = None) -> Corpus:
    name = corpus_name or config.CORPUS_NAME
    config.CONVOKIT_DIR.mkdir(parents=True, exist_ok=True)
    return Corpus(filename=download(name, data_dir=str(config.CONVOKIT_DIR)))


def _subreddit_from_convo(convo) -> str:
    meta = convo.meta
    if hasattr(meta, "get"):
        return meta.get("subreddit") or "unknown"
    return getattr(meta, "subreddit", None) or "unknown"


def build_sample_utterances(
    corpus: Corpus | None = None,
    max_subreddits: int | None = None,
    max_threads_per_subreddit: int | None = None,
    max_comments_per_thread: int | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """
    Stratified sample: top subreddits by conversation count, capped threads/comments.
    """
    corpus = corpus or load_corpus()
    rng = random.Random(seed if seed is not None else config.RANDOM_SEED)
    max_sub = max_subreddits or config.MAX_SUBREDDITS
    max_threads = max_threads_per_subreddit or config.MAX_THREADS_PER_SUBREDDIT
    max_comments = max_comments_per_thread or config.MAX_COMMENTS_PER_THREAD

    by_sub: dict[str, list] = defaultdict(list)
    for convo in corpus.iter_conversations():
        sub = _subreddit_from_convo(convo)
        by_sub[sub].append(convo)

    eligible = [s for s in by_sub if not is_nsfw_subreddit(s)]
    excluded = [s for s in by_sub if is_nsfw_subreddit(s)]
    if excluded:
        print(f"Excluded {len(excluded)} NSFW subreddit(s): {', '.join(sorted(excluded))}")

    top_subs = sorted(eligible, key=lambda s: len(by_sub[s]), reverse=True)[:max_sub]
    records = []

    for sub in top_subs:
        convos = by_sub[sub]
        rng.shuffle(convos)
        for convo in convos[:max_threads]:
            convo_id = convo.id
            texts = []
            for utt in convo.iter_utterances():
                speaker_id = None
                if getattr(utt, "speaker", None) is not None:
                    speaker_id = getattr(utt.speaker, "id", None)
                speaker_id = speaker_id or getattr(utt, "speaker_id", None)
                if should_keep_utterance(
                    utt.text,
                    speaker_id,
                    min_word_count=config.MIN_WORD_COUNT,
                ):
                    texts.append(utt.text.strip())
            for text in texts[:max_comments]:
                records.append(
                    {
                        "text": text,
                        "convo_id": convo_id,
                        "subreddit": sub,
                    }
                )

    return pd.DataFrame(records)


def load_or_build_utterances(force_rebuild: bool = False) -> pd.DataFrame:
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = config.UTTERANCES_CACHE
    if path.exists() and not force_rebuild:
        return pd.read_parquet(path)
    df = build_sample_utterances()
    df.to_parquet(path, index=False)
    return df


def get_conversation(corpus: Corpus, convo_id: str):
    return corpus.get_conversation(convo_id)


def thread_documents_from_utterances(utterances_df: pd.DataFrame) -> dict[str, list[str]]:
    """Map convo_id -> list of comment texts for LDA."""
    docs = {}
    for convo_id, group in utterances_df.groupby("convo_id"):
        docs[convo_id] = group["text"].tolist()
    return docs


def subreddit_thread_documents(utterances_df: pd.DataFrame) -> dict[str, dict[str, list[str]]]:
    """subreddit -> {convo_id: [texts]}."""
    nested = defaultdict(dict)
    for (sub, convo_id), group in utterances_df.groupby(["subreddit", "convo_id"]):
        nested[sub][convo_id] = group["text"].tolist()
    return dict(nested)
