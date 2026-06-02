"""Exclude NSFW subreddits from sampling (ConvoKit has no over_18 flag)."""
import re

import config

# Known adult subreddits in reddit-corpus-small and common Reddit NSFW names
NSFW_SUBREDDIT_BLOCKLIST = frozenset(
    {
        "gonewild",
        "sex",
        "nsfw",
        "porn",
        "pornvids",
        "realgirls",
        "nsfw_gif",
        "nsfw_gifs",
        "rule34",
        "hentai",
        "adorableporn",
        "nsfw411",
        "dirtypenpals",
        "gonewild30plus",
        "gonewildcurvy",
        "ass",
        "boobs",
        "milf",
        "nsfwcosplay",
        "holdthemoan",
        "workgonewild",
        "amateur",
        "cumsluts",
        "legalteens",
        "pussy",
        "tiktoknsfw",
        "nsfwcyoa",
    }
)

# Subreddit names containing these substrings are treated as NSFW
NSFW_SUBREDDIT_PATTERNS = (
    re.compile(r"gonewild", re.I),
    re.compile(r"^nsfw", re.I),
    re.compile(r"porn", re.I),
    re.compile(r"xxx", re.I),
    re.compile(r"rule34", re.I),
    re.compile(r"hentai", re.I),
    re.compile(r"onlyfans", re.I),
)


def is_nsfw_subreddit(subreddit: str | None) -> bool:
    """Return True if subreddit should be excluded from the analysis sample."""
    if not config.EXCLUDE_NSFW_SUBREDDITS:
        return False
    if not subreddit:
        return False
    name = str(subreddit).strip().lower()
    if name in NSFW_SUBREDDIT_BLOCKLIST:
        return True
    return any(p.search(name) for p in NSFW_SUBREDDIT_PATTERNS)
