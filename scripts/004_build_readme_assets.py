from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "docs" / "assets" / "tables"
FIG_DIR = ROOT / "docs" / "figures"


def _read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLE_DIR / name)


def _pretty_topic(value: str) -> str:
    text = str(value).replace("_", " ").title()
    return text.replace("Fx", "FX")


def build_headline_figure() -> Path:
    exposures = _read_csv("topic_exposure_by_year.csv")
    rank_ic = _read_csv("rank_ic_summary.csv").sort_values("t_stat_naive")
    ret3m = _read_csv("ret3m_topic_decile_spread_summary.csv").sort_values("t_stat_naive")
    daily = _read_csv("daily_event_study_summary.csv")

    topic_cols = [c for c in exposures.columns if c != "year"]
    exposure_avg = exposures[topic_cols].mean(axis=1)
    final_topics = exposures.iloc[-1][topic_cols].sort_values(ascending=False).head(5).index.tolist()

    event_heat = daily.pivot(index="topic", columns="horizon_days", values="t_stat_naive").fillna(0)
    event_heat = event_heat.reindex(index=event_heat.abs().max(axis=1).sort_values(ascending=False).index)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )
    fig = plt.figure(figsize=(14, 9), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1])

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(exposures["year"], exposure_avg, color="#24495a", linewidth=2.8, label="Average topic exposure")
    for topic in final_topics:
        ax1.plot(
            exposures["year"],
            exposures[topic],
            linewidth=1.4,
            alpha=0.72,
            label=_pretty_topic(topic),
        )
    ax1.set_title("Disclosure Intensity Rises Across Macro Topics", pad=10, weight="bold")
    ax1.set_xlabel("Filing year")
    ax1.set_ylabel("Mean active exposure")
    ax1.grid(alpha=0.22)
    ax1.legend(loc="upper left", ncols=2, frameon=False, fontsize=8)

    ax2 = fig.add_subplot(gs[0, 1])
    rank_focus = pd.concat([rank_ic.head(4), rank_ic.tail(4)]).drop_duplicates("topic")
    colors = np.where(rank_focus["t_stat_naive"] >= 0, "#2f6f73", "#9b4d4d")
    ax2.barh(rank_focus["topic"].map(_pretty_topic), rank_focus["t_stat_naive"], color=colors)
    ax2.axvline(0, color="#333333", linewidth=0.9)
    ax2.axvline(1.96, color="#9c9c9c", linestyle="--", linewidth=0.8)
    ax2.axvline(-1.96, color="#9c9c9c", linestyle="--", linewidth=0.8)
    ax2.set_title("One-Month Rank Signals Are Topic-Specific", pad=10, weight="bold")
    ax2.set_xlabel("Naive t-statistic")
    ax2.grid(axis="x", alpha=0.22)

    ax3 = fig.add_subplot(gs[1, 0])
    ret_focus = pd.concat([ret3m.head(4), ret3m.tail(4)]).drop_duplicates("topic")
    colors = np.where(ret_focus["t_stat_naive"] >= 0, "#2f6f73", "#9b4d4d")
    ax3.barh(ret_focus["topic"].map(_pretty_topic), ret_focus["t_stat_naive"], color=colors)
    ax3.axvline(0, color="#333333", linewidth=0.9)
    ax3.axvline(1.96, color="#9c9c9c", linestyle="--", linewidth=0.8)
    ax3.axvline(-1.96, color="#9c9c9c", linestyle="--", linewidth=0.8)
    ax3.set_title("Three-Month Spreads Reveal Reversal Pressure", pad=10, weight="bold")
    ax3.set_xlabel("Naive t-statistic")
    ax3.grid(axis="x", alpha=0.22)

    ax4 = fig.add_subplot(gs[1, 1])
    vmax = max(2.5, float(np.nanmax(np.abs(event_heat.to_numpy()))))
    im = ax4.imshow(event_heat.to_numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax4.set_xticks(range(len(event_heat.columns)))
    ax4.set_xticklabels([f"{int(c)}d" for c in event_heat.columns])
    ax4.set_yticks(range(len(event_heat.index)))
    ax4.set_yticklabels([_pretty_topic(topic) for topic in event_heat.index])
    ax4.set_title("Daily Event Windows Are Sharper Than Monthly Averages", pad=10, weight="bold")
    ax4.set_xlabel("Days after macro release")
    cbar = fig.colorbar(im, ax=ax4, shrink=0.86)
    cbar.set_label("Naive t-statistic", fontsize=9)

    fig.suptitle("SEC Item 1A Macro Risk Signals: What the Full Run Finds", fontsize=16, weight="bold")
    out = FIG_DIR / "headline_macro_risk_evidence.png"
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(build_headline_figure())
