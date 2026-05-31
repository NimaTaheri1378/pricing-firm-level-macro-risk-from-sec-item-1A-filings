from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    panel = pd.read_csv(ROOT / "demo" / "synthetic_panel.csv", parse_dates=["date"])
    panel = panel.sort_values(["topic", "exposure"])
    rows = []
    for topic, group in panel.groupby("topic"):
        work = group.copy()
        work["exposure_bucket"] = pd.qcut(work["exposure"], 3, labels=False, duplicates="drop")
        low = work.loc[work["exposure_bucket"] == work["exposure_bucket"].min(), "ret_fwd_1m"].mean()
        high = work.loc[work["exposure_bucket"] == work["exposure_bucket"].max(), "ret_fwd_1m"].mean()
        rows.append({"topic": topic, "high_minus_low": high - low})
    spread = pd.DataFrame(rows).sort_values("topic")

    out_dir = ROOT / "artifacts" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    spread.to_csv(out_dir / "synthetic_topic_spreads.csv", index=False)

    fig_dir = ROOT / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(spread["topic"], spread["high_minus_low"], color="#2f6f73")
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_title("Synthetic Topic Exposure Spread")
    ax.set_xlabel("Topic")
    ax.set_ylabel("High minus low next-month return")
    fig.tight_layout()
    fig.savefig(fig_dir / "public_demo_synthetic_topic_spread.png", dpi=180)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
