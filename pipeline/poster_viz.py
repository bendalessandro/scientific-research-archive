"""Generate poster-ready figures for methods and results."""
from __future__ import annotations

from pathlib import Path

import config  # sets cache locations; must come before matplotlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from scipy import stats

COLORS = {
    "topic": "#4C78A8",
    "political": "#E45756",
    "lean": "#F58518",
    "sentiment": "#72B7B2",
    "accent": "#54A24B",
    "muted": "#9D9D9D",
    "bg": "#FAFAFA",
    "politics": "#B279A2",
    "general": "#4C78A8",
    "positive": "#54A24B",
    "neutral": "#BAB0AC",
    "negative": "#E45756",
    "left": "#4C78A8",
    "center": "#9D9D9D",
    "right": "#E45756",
}

DPI = 300
TOP_N = 12
SQRT3 = np.sqrt(3) / 2


def setup_style():
    sns.set_theme(
        style="whitegrid",
        context="talk",
        font_scale=0.95,
        rc={
            "figure.facecolor": COLORS["bg"],
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "grid.alpha": 0.35,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica Neue"],
        },
    )


def save_fig(fig: plt.Figure, name: str, graphs_dir: Path | None = None) -> Path:
    graphs_dir = graphs_dir or config.GRAPHS_DIR
    graphs_dir.mkdir(parents=True, exist_ok=True)
    path = graphs_dir / f"{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _topic_narrow(df: pd.DataFrame) -> pd.Series:
    if "topic_diversity" in df.columns:
        return 1.0 - df["topic_diversity"]
    return df.get("topic_homogeneity", pd.Series(np.nan, index=df.index))


def _ternary_xy(bottom_left: np.ndarray, bottom_right: np.ndarray, top: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Barycentric coords: corners at (0,0), (1,0), (0.5, sqrt(3)/2)."""
    total = bottom_left + bottom_right + top
    total = np.where(total == 0, 1.0, total)
    bl = bottom_left / total
    br = bottom_right / total
    tp = top / total
    x = br + 0.5 * tp
    y = SQRT3 * tp
    return x, y


def _draw_ternary_grid(ax, corner_labels: tuple[str, str, str]):
    """Draw equilateral triangle and corner labels."""
    verts = np.array([[0, 0], [1, 0], [0.5, SQRT3]])
    tri = Polygon(verts, closed=True, fill=False, edgecolor="#333", linewidth=2)
    ax.add_patch(tri)
    for t in np.linspace(0.1, 0.9, 9):
        a = np.array([1 - t, t, 0])
        b = np.array([0, 1 - t, t])
        xa, ya = _ternary_xy(a[0], a[1], a[2])
        xb, yb = _ternary_xy(b[0], b[1], b[2])
        ax.plot([xa, xb], [ya, yb], color="#ddd", linewidth=0.8, zorder=0)
    ax.text(-0.06, -0.04, corner_labels[0], ha="center", fontsize=11, fontweight="bold")
    ax.text(1.06, -0.04, corner_labels[1], ha="center", fontsize=11, fontweight="bold")
    ax.text(0.5, SQRT3 + 0.05, corner_labels[2], ha="center", fontsize=11, fontweight="bold")
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(-0.1, SQRT3 + 0.14)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_pipeline_flowchart(graphs_dir: Path | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(15, 4.8))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    boxes = [
        (0.1, 1.3, 2.1, 1.35, "Load ConvoKit\nreddit-corpus-small", "#E8E8E8"),
        (2.5, 1.3, 2.4, 1.35, "Sample subreddits\nand preprocess text", "#D4E4F7"),
        (5.2, 1.3, 2.1, 1.35, "Classify each utterance\n(BERT sentiment and lean)", "#F8D4D4"),
        (7.6, 1.3, 2.0, 1.35, "Model topics with LDA\n(thread and subreddit)", "#D8EAD3"),
        (9.9, 1.3, 2.0, 1.35, "Aggregate features\nper thread and subreddit", "#FFF3CD"),
        (12.2, 1.3, 2.5, 1.35, "Merge into echo-chamber\nscore and rank", "#E2D4F0"),
    ]
    for x, y, w, h, text, color in boxes:
        rect = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor=color, edgecolor="#444", linewidth=1.2,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, fontweight="medium", linespacing=1.05)

    for x0, x1 in [(2.2, 2.5), (4.9, 5.2), (7.3, 7.6), (9.6, 9.9), (11.9, 12.2)]:
        ax.add_patch(FancyArrowPatch((x0, 2.0), (x1, 2.0), arrowstyle="-|>", mutation_scale=14, color="#555", lw=1.5))

    ax.text(
        7.5, 3.55,
        "Text-only framework: no user network or produce-vs-consume graph in this version",
        ha="center", fontsize=11, style="italic", color="#555",
    )
    fig.suptitle("Echo-chamber analysis pipeline", fontsize=16, fontweight="bold", y=1.0)
    return save_fig(fig, "01_pipeline_flowchart", graphs_dir)


def plot_score_weights(graphs_dir: Path | None = None) -> Path:
    labels = [
        "Topic narrowness\n(1 minus topic diversity)",
        "Mean political polarization",
        "Dominant political lean share",
        "Mean sentiment polarization",
    ]
    weights = [config.WEIGHT_TOPIC, config.WEIGHT_POLITICAL, config.WEIGHT_LEAN, config.WEIGHT_SENTIMENT]
    colors = [COLORS["topic"], COLORS["political"], COLORS["lean"], COLORS["sentiment"]]

    fig, ax = plt.subplots(figsize=(9, 7))
    wedges, texts, autotexts = ax.pie(
        weights,
        labels=labels,
        colors=colors,
        autopct="%1.0f%%",
        startangle=90,
        counterclock=False,
        pctdistance=0.72,
        labeldistance=1.12,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 11},
    )
    for t in autotexts:
        t.set_fontweight("bold")
        t.set_fontsize(12)
    ax.set_title(
        "How the raw echo-chamber score is weighted across four features",
        fontweight="bold",
        pad=16,
    )
    fig.text(
        0.5, 0.03,
        "Weights are theory-driven defaults (not fitted to labels). See project/final/final_methods.md section 7.1.1.",
        ha="center",
        fontsize=9,
        color="#555",
    )
    return save_fig(fig, "02_score_weights", graphs_dir)


def plot_sampling_schematic(graphs_dir: Path | None = None, thread_df: pd.DataFrame | None = None) -> Path:
    """Vertical funnel. Counts and per-step limits come from the plotted run's thread
    scores (n_comments is the number of utterances kept per thread); without them,
    the limits fall back to the defaults in config.py."""
    if thread_df is not None:
        threads_per_sub = thread_df.groupby("subreddit")["convo_id"].nunique()
        n_subreddits = int(threads_per_sub.size)
        n_threads = int(thread_df["convo_id"].nunique())
        n_utterances = int(thread_df["n_comments"].sum())
        max_threads = int(threads_per_sub.max())
        max_comments = int(thread_df["n_comments"].max())
    else:
        n_subreddits = n_threads = n_utterances = None
        max_threads = config.MAX_THREADS_PER_SUBREDDIT
        max_comments = config.MAX_COMMENTS_PER_THREAD
    top_n = n_subreddits or config.MAX_SUBREDDITS

    steps = [
        ("Cornell ConvoKit corpus\n(reddit-corpus-small, 2018 archive)", "All conversations in the downloaded corpus", None),
        (
            "Exclude certain subreddits",
            "Remove adult communities by blocklist and name patterns before ranking",
            None,
        ),
        (
            f"Select top {top_n} eligible subreddits",
            "Rank remaining subreddits by conversation count and keep the largest",
            f"{top_n} subreddits in sample",
        ),
        (
            f"Up to {max_threads} threads per subreddit",
            f"Shuffle threads with random seed {config.RANDOM_SEED}, then take the first N",
            f"{n_threads or '...'} threads sampled",
        ),
        (
            f"Up to {max_comments} utterances per thread",
            "Keep first N utterances that pass text filters",
            f"{n_utterances or '...'} utterances retained",
        ),
    ]

    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.85, len(steps) + 0.8)
    ax.axis("off")

    y = len(steps)
    widths = [9.5, 8.2, 6.8, 5.4, 4.2]
    palette = sns.color_palette("Blues", len(steps))[::-1]

    for i, (title, detail, count) in enumerate(steps):
        w = widths[i]
        x0 = (10 - w) / 2
        rect = FancyBboxPatch(
            (x0, y - 0.42), w, 1.02, boxstyle="round,pad=0.03,rounding_size=0.06",
            facecolor=palette[i], edgecolor="#2c5f8a", linewidth=1.5, alpha=0.92,
        )
        ax.add_patch(rect)
        on_light = i >= len(steps) - 2
        title_color = "#1a3a52" if on_light else "white"
        detail_color = "#2c5f8a" if on_light else "#eef5fb"
        count_color = "#1a3a52"
        ax.text(5, y + 0.30, title, ha="center", va="center", fontsize=11.5, fontweight="bold", color=title_color)
        ax.text(5, y + 0.08, detail, ha="center", va="center", fontsize=9, color=detail_color)
        if count:
            ax.text(5, y - 0.28, count, ha="center", va="center", fontsize=9.5, fontweight="semibold", color=count_color)
        if i < len(steps) - 1:
            step_gap = 1.28
            next_y = y - step_gap
            ax.annotate(
                "",
                xy=(5, next_y + 0.60),
                xytext=(5, y - 0.42),
                arrowprops=dict(arrowstyle="-|>", color="#555", lw=2.2),
            )
        y -= 1.28

    ax.set_title(
        "How the analysis sample is built from the corpus",
        fontsize=15,
        fontweight="bold",
        pad=8,
        loc="left",
        x=0.02,
    )
    return save_fig(fig, "03_sampling_schematic", graphs_dir)


def plot_subreddit_ranking_raw(sub_df: pd.DataFrame, graphs_dir: Path | None = None) -> Path:
    """Diverging lollipop: distance from median raw score (shows spread clearly)."""
    sub_df = sub_df.copy()
    median = sub_df["echo_chamber_score_raw"].median()
    sub_df["vs_median"] = sub_df["echo_chamber_score_raw"] - median
    sub_df = sub_df.sort_values("vs_median", ascending=True)

    fig, ax = plt.subplots(figsize=(11, 9))
    y = np.arange(len(sub_df))
    colors = [COLORS["political"] if v >= 0 else COLORS["topic"] for v in sub_df["vs_median"]]

    ax.hlines(y, 0, sub_df["vs_median"], color=colors, alpha=0.45, linewidth=2.5)
    ax.scatter(sub_df["vs_median"], y, c=colors, s=70, zorder=3, edgecolors="white", linewidth=0.8)
    ax.axvline(0, color="#333", linewidth=1.5, linestyle="-")
    ax.axvline(sub_df["vs_median"].max(), color="#999", linewidth=0.8, linestyle=":")

    ax.set_yticks(y)
    ax.set_yticklabels([f"r/{s}" for s in sub_df["subreddit"]], fontsize=9)
    ax.set_xlabel("Raw echo-chamber score minus the sample median")
    ax.set_title(
        "All sampled subreddits ranked by deviation from the median raw score",
        fontweight="bold",
        pad=14,
    )
    ax.text(
        0.98, 0.02,
        f"Median raw score = {median:.3f}. Bars to the right score above median.",
        transform=ax.transAxes,
        ha="right",
        fontsize=10,
        color="#555",
    )
    fig.tight_layout()
    return save_fig(fig, "04_subreddit_ranking_raw", graphs_dir)


def plot_score_distributions(sub_df: pd.DataFrame, thread_df: pd.DataFrame, graphs_dir: Path | None = None) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    sns.histplot(
        sub_df["echo_chamber_score_raw"], ax=axes[0], color=COLORS["topic"],
        kde=True, bins=14, edgecolor="white",
    )
    axes[0].axvline(sub_df["echo_chamber_score_raw"].median(), color=COLORS["political"], ls="--", lw=2)
    axes[0].set_title("Raw weighted index", fontweight="bold", fontsize=11)
    axes[0].set_xlabel("Raw echo-chamber score")

    sns.histplot(
        sub_df["echo_chamber_score"], ax=axes[1], color=COLORS["political"],
        kde=True, bins=14, edgecolor="white",
    )
    axes[1].axvline(1.0, color="#333", ls="--", lw=1.2, alpha=0.7)
    axes[1].set_title("After within-run normalization", fontweight="bold", fontsize=11)
    axes[1].set_xlabel("Normalized score (rank only)")
    fig.suptitle("Subreddit-level score distributions", fontweight="bold", fontsize=13)
    fig.subplots_adjust(top=0.86, wspace=0.3)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    return save_fig(fig, "05_score_distributions", graphs_dir)


def plot_scatter_diversity_political(sub_df: pd.DataFrame, graphs_dir: Path | None = None) -> Path:
    political = {"politics", "worldnews", "Libertarian", "POLITIC", "conspiracy", "Christianity"}
    sub_df = sub_df.copy()
    sub_df["group"] = sub_df["subreddit"].apply(
        lambda s: "Political or news subreddit" if s in political else "Other sampled subreddits"
    )

    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    for grp, color in [("Political or news subreddit", COLORS["politics"]), ("Other sampled subreddits", COLORS["general"])]:
        d = sub_df[sub_df["group"] == grp]
        sizes = 100 + 400 * d["echo_chamber_score_raw"]
        ax.scatter(
            d["topic_diversity"], d["mean_political_polarization"], s=sizes, alpha=0.65,
            c=color, edgecolors="white", linewidth=0.7, label=grp,
        )

    x = sub_df["topic_diversity"].values
    y = sub_df["mean_political_polarization"].values
    slope, intercept, r, _, _ = stats.linregress(x, y)
    x_line = np.linspace(x.min(), x.max(), 100)
    ax.plot(
        x_line, slope * x_line + intercept, color="#333", linewidth=2.5, linestyle="--",
        label=f"Linear trend (r = {r:.2f})",
    )

    for _, row in sub_df.nlargest(5, "echo_chamber_score_raw").iterrows():
        ax.annotate(
            f"r/{row['subreddit']}",
            (row["topic_diversity"], row["mean_political_polarization"]),
            fontsize=9, xytext=(5, 5), textcoords="offset points",
        )

    ax.set_xlabel("Topic diversity from LDA\n(higher = more thematic spread)")
    ax.set_ylabel(
        "Mean political polarization\n(P(left) + P(right) from BERT)",
        labelpad=10,
    )
    ax.set_title(
        "Topic diversity versus ideological extremity across sampled subreddits",
        fontweight="bold",
        pad=14,
    )
    ax.legend(frameon=True, loc="lower right", fontsize=10)
    ax.text(
        0.02, 0.02,
        "Marker size reflects the raw echo-chamber score for that subreddit.",
        transform=ax.transAxes,
        fontsize=10,
        color="#555",
    )
    fig.subplots_adjust(left=0.16, right=0.96, top=0.90, bottom=0.14)
    return save_fig(fig, "06_scatter_diversity_political", graphs_dir)


def plot_component_breakdown(sub_df: pd.DataFrame, graphs_dir: Path | None = None) -> Path:
    """Stacked bars: each segment is that feature's weighted contribution to the raw score."""
    sub_df = sub_df.copy()
    sub_df["topic_narrow"] = _topic_narrow(sub_df)

    parts = [
        ("Topic narrowness", config.WEIGHT_TOPIC, "topic_narrow", COLORS["topic"]),
        ("Political polarization", config.WEIGHT_POLITICAL, "mean_political_polarization", COLORS["political"]),
        ("Dominant lean share", config.WEIGHT_LEAN, "dominant_lean_share", COLORS["lean"]),
        ("Sentiment polarization", config.WEIGHT_SENTIMENT, "mean_sentiment_polarization", COLORS["sentiment"]),
    ]

    examples = pd.concat([
        sub_df.nlargest(4, "echo_chamber_score_raw").assign(group="Highest raw scores"),
        sub_df.nsmallest(4, "echo_chamber_score_raw").assign(group="Lowest raw scores"),
    ])

    fig, ax = plt.subplots(figsize=(12, 7))
    y_labels = [f"r/{r['subreddit']} ({r['group']})" for _, r in examples.iterrows()]
    y = np.arange(len(examples))
    left = np.zeros(len(examples))

    for label, weight, col, color in parts:
        values = weight * examples[col].values
        ax.barh(y, values, left=left, label=label, color=color, edgecolor="white", height=0.72)
        left += values

    ax.set_yticks(y)
    ax.set_yticklabels(y_labels, fontsize=10)
    ax.set_xlabel(
        "Weighted contribution to raw score\n(segments sum to the raw total)",
        fontsize=10,
    )
    ax.legend(loc="lower right", frameon=True, fontsize=9, title="Score components")
    fig.suptitle(
        "Weighted feature contributions for the highest- and lowest-scoring subreddits",
        fontweight="bold",
        fontsize=12,
        y=0.98,
    )
    fig.text(
        0.5,
        0.02,
        "Each horizontal bar is one subreddit. Colored segments show how much each input feature adds to the raw score.",
        ha="center",
        fontsize=9.5,
        color="#555",
    )
    fig.subplots_adjust(bottom=0.20, top=0.88, left=0.24, right=0.88)
    return save_fig(fig, "07_component_breakdown", graphs_dir)


def plot_correlation_heatmap(sub_df: pd.DataFrame, graphs_dir: Path | None = None) -> Path:
    sub_df = sub_df.copy()
    sub_df["topic_narrow"] = _topic_narrow(sub_df)
    cols = [
        "echo_chamber_score_raw",
        "topic_narrow",
        "topic_diversity",
        "mean_political_polarization",
        "dominant_lean_share",
        "mean_sentiment_polarization",
    ]
    nice = [
        "Raw echo score",
        "Topic narrowness",
        "Topic diversity",
        "Political polarization",
        "Dominant lean share",
        "Sentiment polarization",
    ]
    corr = sub_df[cols].corr()
    corr.index = nice
    corr.columns = nice

    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        square=True, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8, "label": "Correlation"},
    )
    ax.set_title("How subreddit-level features correlate with each other", fontweight="bold", pad=14)
    fig.tight_layout()
    return save_fig(fig, "08_correlation_heatmap", graphs_dir)


def plot_thread_distribution(thread_df: pd.DataFrame, graphs_dir: Path | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.histplot(
        thread_df["echo_chamber_score_raw"], ax=ax, color=COLORS["lean"],
        kde=True, bins=30, edgecolor="white",
    )
    ax.set_xlabel("Raw echo-chamber score at the thread level")
    ax.set_title(
        f"Distribution of thread-level raw scores ({len(thread_df):,} sampled threads)",
        fontweight="bold",
    )
    med = thread_df["echo_chamber_score_raw"].median()
    ax.axvline(med, color=COLORS["political"], ls="--", lw=2, label=f"Median = {med:.3f}")
    ax.legend()
    fig.tight_layout()
    return save_fig(fig, "09_thread_score_distribution", graphs_dir)


def plot_case_study_subreddit_comparison(sub_df: pd.DataFrame, graphs_dir: Path | None = None) -> Path:
    """Compare highest vs lowest subreddit on the four input features (not normalized score)."""
    sub_df = sub_df.copy()
    sub_df["topic_narrow"] = _topic_narrow(sub_df)
    high = sub_df.loc[sub_df["echo_chamber_score_raw"].idxmax()]
    low = sub_df.loc[sub_df["echo_chamber_score_raw"].idxmin()]

    metrics = [
        ("Topic narrowness", "topic_narrow", COLORS["topic"]),
        ("Political polarization", "mean_political_polarization", COLORS["political"]),
        ("Dominant lean share", "dominant_lean_share", COLORS["lean"]),
        ("Sentiment polarization", "mean_sentiment_polarization", COLORS["sentiment"]),
    ]
    labels = [m[0] for m in metrics]
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width / 2, [high[c] for _, c, _ in metrics], width, label=f"Highest: r/{high['subreddit']}", color=COLORS["political"], alpha=0.9)
    ax.bar(x + width / 2, [low[c] for _, c, _ in metrics], width, label=f"Lowest: r/{low['subreddit']}", color=COLORS["topic"], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Feature value (0 to 1)")
    ax.set_title(
        "Case study: input features for the highest- and lowest-ranking subreddits in the sample",
        fontweight="bold",
        fontsize=11,
        pad=12,
    )
    ax.legend(loc="upper right", fontsize=10)
    ax.text(
        0.5,
        0.02,
        f"Raw echo-chamber scores: {high['echo_chamber_score_raw']:.3f} vs {low['echo_chamber_score_raw']:.3f} "
        "(same narrow numeric range across all subreddits).",
        transform=ax.transAxes,
        ha="center",
        fontsize=9.5,
        color="#555",
    )
    fig.subplots_adjust(bottom=0.22)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    return save_fig(fig, "10_case_study_subreddit_comparison", graphs_dir)


def plot_bert_feature_ranges(sub_df: pd.DataFrame, graphs_dir: Path | None = None) -> Path:
    melt_cols = [
        "mean_political_polarization", "dominant_lean_share",
        "mean_sentiment_polarization", "topic_diversity",
    ]
    nice = {
        "mean_political_polarization": "Political polarization",
        "dominant_lean_share": "Dominant lean share",
        "mean_sentiment_polarization": "Sentiment polarization",
        "topic_diversity": "Topic diversity",
    }
    long = sub_df[melt_cols].rename(columns=nice).melt(var_name="Feature", value_name="Value")

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    sns.violinplot(
        data=long, x="Feature", y="Value", hue="Feature", palette="Set2", ax=ax,
        inner="quartile", linewidth=1, legend=False,
    )
    ax.set_title(
        f"How much each input feature varies across the {len(sub_df)} sampled subreddits",
        fontweight="bold",
        pad=14,
    )
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("")
    plt.setp(ax.get_xticklabels(), rotation=12, ha="right")
    fig.tight_layout()
    return save_fig(fig, "11_bert_lda_feature_ranges", graphs_dir)


def _pick_example_thread(bert_df: pd.DataFrame, thread_df: pd.DataFrame, min_comments: int = 12) -> pd.Series:
    """One high-scoring thread with enough comments for a readable ternary."""
    counts = bert_df.groupby("convo_id").size()
    candidates = thread_df[thread_df["echo_chamber_score_raw"] >= thread_df["echo_chamber_score_raw"].quantile(0.75)]
    best_id = None
    best_n = 0
    for convo_id in candidates["convo_id"]:
        n = int(counts.get(convo_id, 0))
        if n >= min_comments and n > best_n:
            best_n = n
            best_id = convo_id
    if best_id is None:
        best_id = counts.idxmax()
    return thread_df.loc[thread_df["convo_id"] == best_id].iloc[0]


def _plot_thread_ternary(
    bert_df: pd.DataFrame,
    thread_row: pd.Series,
    corner_labels: tuple[str, str, str],
    prob_cols: tuple[str, str, str],
    title: str,
    filename: str,
    graphs_dir: Path | None,
) -> Path:
    convo_id = thread_row["convo_id"]
    comments = bert_df.loc[bert_df["convo_id"] == convo_id].copy()
    x, y = _ternary_xy(
        comments[prob_cols[0]].values,
        comments[prob_cols[1]].values,
        comments[prob_cols[2]].values,
    )

    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    _draw_ternary_grid(ax, corner_labels)
    ax.scatter(x, y, c=COLORS["general"], s=45, alpha=0.55, edgecolors="white", linewidth=0.4, zorder=5)

    mean_x, mean_y = _ternary_xy(
        np.array([comments[prob_cols[0]].mean()]),
        np.array([comments[prob_cols[1]].mean()]),
        np.array([comments[prob_cols[2]].mean()]),
    )
    ax.scatter(mean_x, mean_y, c=COLORS["political"], s=220, marker="*", edgecolors="#333", linewidth=1, zorder=6,
               label="Thread mean mixture")

    ax.legend(loc="upper right", fontsize=9, frameon=True)
    fig.suptitle(title, fontweight="bold", fontsize=11, y=0.98)
    fig.text(
        0.5,
        0.02,
        f"Example thread in r/{thread_row['subreddit']} ({len(comments)} comments, "
        f"raw thread score = {thread_row['echo_chamber_score_raw']:.3f}). "
        "Each dot is one comment; the star is the average mixture for this thread.",
        ha="center",
        fontsize=9,
        color="#555",
    )
    fig.subplots_adjust(bottom=0.12, top=0.9)
    return save_fig(fig, filename, graphs_dir)


def plot_sentiment_ternary_thread_example(
    bert_df: pd.DataFrame, thread_df: pd.DataFrame, graphs_dir: Path | None = None
) -> Path:
    thread_row = _pick_example_thread(bert_df, thread_df)
    return _plot_thread_ternary(
        bert_df,
        thread_row,
        ("Positive", "Negative", "Neutral"),
        ("positive_probability", "negative_probability", "neutral_probability"),
        "BERT sentiment probabilities for one example thread (comment-level)",
        "12_sentiment_ternary_thread_example",
        graphs_dir,
    )


def plot_political_ternary_thread_example(
    bert_df: pd.DataFrame, thread_df: pd.DataFrame, graphs_dir: Path | None = None
) -> Path:
    thread_row = _pick_example_thread(bert_df, thread_df)
    return _plot_thread_ternary(
        bert_df,
        thread_row,
        ("Left", "Right", "Center"),
        ("left_probability", "right_probability", "center_probability"),
        "BERT political-lean probabilities for one example thread (comment-level)",
        "13_political_ternary_thread_example",
        graphs_dir,
    )


def _load_matching_cache(path: Path, thread_df: pd.DataFrame, what: str) -> pd.DataFrame | None:
    """Read a comment-level cache only if it covers exactly the threads in thread_df.

    The caches hold whichever run happened last, which may not be the run whose
    scores are being plotted (for example, when plotting the archived results).
    """
    if not path.exists():
        print(f"Note: {path} not found; {what}.")
        return None
    df = pd.read_parquet(path)
    if set(df["convo_id"].astype(str)) != set(thread_df["convo_id"].astype(str)):
        print(f"Note: {path} is from a different run than these scores; {what}.")
        return None
    return df


def generate_all(
    thread_path: Path | None = None,
    sub_path: Path | None = None,
    bert_path: Path | None = None,
    graphs_dir: Path | None = None,
) -> list[Path]:
    """Build the poster figures. Reads the latest run's scores (or the archived results
    if there is no run yet) and writes to config.GRAPHS_DIR unless graphs_dir is given."""
    setup_style()
    graphs_dir = graphs_dir or config.GRAPHS_DIR
    graphs_dir.mkdir(parents=True, exist_ok=True)

    default_thread, default_sub = config.scores_csvs()
    thread_path = Path(thread_path or default_thread)
    sub_path = Path(sub_path or default_sub)
    print(f"Reading scores from {thread_path.parent}/")
    thread_df = pd.read_csv(thread_path)
    sub_df = pd.read_csv(sub_path)

    bert_df = _load_matching_cache(
        Path(bert_path or config.BERT_COMMENTS_CACHE),
        thread_df,
        "skipping figures 12 and 13 (any existing copies in graphs/ are from an earlier run)",
    )

    paths = [
        plot_pipeline_flowchart(graphs_dir),
        plot_score_weights(graphs_dir),
        plot_sampling_schematic(graphs_dir, thread_df),
        plot_subreddit_ranking_raw(sub_df, graphs_dir),
        plot_score_distributions(sub_df, thread_df, graphs_dir),
        plot_scatter_diversity_political(sub_df, graphs_dir),
        plot_component_breakdown(sub_df, graphs_dir),
        plot_correlation_heatmap(sub_df, graphs_dir),
        plot_thread_distribution(thread_df, graphs_dir),
        plot_case_study_subreddit_comparison(sub_df, graphs_dir),
        plot_bert_feature_ranges(sub_df, graphs_dir),
    ]
    if bert_df is not None:
        paths += [
            plot_sentiment_ternary_thread_example(bert_df, thread_df, graphs_dir),
            plot_political_ternary_thread_example(bert_df, thread_df, graphs_dir),
        ]
    return paths


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Rebuild the poster figures")
    parser.add_argument(
        "--out",
        metavar="DIR",
        help="Run directory to read scores from and write graphs/ into (default: pipeline/output/)",
    )
    args = parser.parse_args()
    if args.out:
        try:
            config.set_output_dir(args.out)
        except ValueError as e:
            parser.error(str(e))
        # An explicit run directory must hold that run's scores; don't fall back to the archive.
        if not (config.THREAD_SCORES_CSV.exists() and config.SUBREDDIT_SCORES_CSV.exists()):
            parser.error(f"{config.OUTPUT_DIR} has no thread_scores.csv / subreddit_scores.csv")

    saved = generate_all()
    print(f"Wrote {len(saved)} figures to {config.GRAPHS_DIR}/")
    for p in saved:
        print(f"  {p.name}")
