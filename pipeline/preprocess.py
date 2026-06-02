"""Text preprocessing for Reddit utterances."""
import re

REMOVED_MARKERS = frozenset({"[removed]", "[deleted]"})
BOT_SPEAKER_PATTERNS = (
    re.compile(r"^automoderator$", re.I),
    re.compile(r"^bot$", re.I),
    re.compile(r"bot$", re.I),
)


def word_count(text: str) -> int:
    return len(text.split())


def is_bot_speaker(speaker_id: str | None) -> bool:
    if not speaker_id:
        return False
    sid = str(speaker_id).strip()
    if sid.lower() in ("[deleted]", "automoderator"):
        return True
    return any(p.search(sid) for p in BOT_SPEAKER_PATTERNS)


def should_keep_utterance(
    text: str,
    speaker_id: str | None = None,
    min_word_count: int = 3,
) -> bool:
    if text is None:
        return False
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.lower() in REMOVED_MARKERS:
        return False
    if is_bot_speaker(speaker_id):
        return False
    if word_count(stripped) < min_word_count:
        return False
    return True


def filter_texts(
    texts: list[str],
    min_word_count: int = 3,
) -> list[str]:
    return [t.strip() for t in texts if should_keep_utterance(t, min_word_count=min_word_count)]
