from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def topic_bar(topic_scores: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plot_df = topic_scores.sort_values("exposure", ascending=True).tail(12)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(plot_df["topic"], plot_df["exposure"], color="#2f6f73")
    ax.set_xlabel("Seed-term mentions per sentence")
    ax.set_ylabel("")
    ax.set_title("SEC Item 1A Topic Exposure Smoke Check")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
