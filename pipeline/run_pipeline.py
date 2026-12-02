#!/usr/bin/env python3
"""CLI entry point for echo-chamber pipeline."""
import argparse

import config
from pipeline import run_full_pipeline


def main():
    parser = argparse.ArgumentParser(description="Run echo-chamber analysis pipeline")
    parser.add_argument(
        "--resample",
        action="store_true",
        help="Rebuild stratified utterance sample (utterances.parquet)",
    )
    parser.add_argument(
        "--reclassify",
        action="store_true",
        help="Re-run BERT on sampled utterances (ignores bert_comments cache)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke test (~5 min): 3 subreddits, 5 threads, 20 comments",
    )
    parser.add_argument(
        "--medium",
        action="store_true",
        help="Balanced run (~15–25 min on Apple GPU): 10 subreddits, 12 threads, 15 comments",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bars (percent, ETA)",
    )
    parser.add_argument(
        "--out",
        metavar="DIR",
        help="Write score CSVs here instead of pipeline/output/ (the archived results/ is never written)",
    )
    args = parser.parse_args()

    if args.no_progress:
        config.SHOW_PROGRESS = False

    if args.out:
        try:
            config.set_output_dir(args.out)
        except ValueError as e:
            parser.error(str(e))

    if args.quick and args.medium:
        parser.error("Use only one of --quick or --medium")

    if args.quick:
        config.MAX_SUBREDDITS = config.QUICK_MAX_SUBREDDITS
        config.MAX_THREADS_PER_SUBREDDIT = config.QUICK_MAX_THREADS_PER_SUBREDDIT
        config.MAX_COMMENTS_PER_THREAD = config.QUICK_MAX_COMMENTS_PER_THREAD
    elif args.medium:
        config.MAX_SUBREDDITS = config.MEDIUM_MAX_SUBREDDITS
        config.MAX_THREADS_PER_SUBREDDIT = config.MEDIUM_MAX_THREADS_PER_SUBREDDIT
        config.MAX_COMMENTS_PER_THREAD = config.MEDIUM_MAX_COMMENTS_PER_THREAD

    run_full_pipeline(force_sample=args.resample, force_bert=args.reclassify)


if __name__ == "__main__":
    main()
