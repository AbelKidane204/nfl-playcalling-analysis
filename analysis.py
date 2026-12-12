"""Situational 4th-down analysis and chart generation for NFL pass plays."""

from pathlib import Path
import pandas as pd
import plotly.express as px
from data_processing import (
    DATA_PATH,
    compute_down_efficiency,
    compute_fourth_down_trends,
    load_and_clean_data,
)


OUTPUT_DIR = Path("outputs")


def bucket_ydstogo(ydstogo: float) -> str:
    """Categorize distance-to-go into short, medium, or long yardage."""
    if ydstogo <= 2:
        return "Short (1-2 yds)"
    if ydstogo <= 6:
        return "Medium (3-6 yds)"
    return "Long (7+ yds)"


def compute_fourth_down_by_distance(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize 4th-down passing plays and conversion rates by ydstogo."""
    fourth_down = df[df["down"] == 4].copy()
    fourth_down["distance_bucket"] = fourth_down["ydstogo"].apply(
        bucket_ydstogo
    )
    grouped = (
        fourth_down.groupby("distance_bucket", as_index=False)
        .agg(
            pass_plays=("yards_gained", "count"),
            mean_yards=("yards_gained", "mean"),
            median_yards=("yards_gained", "median"),
            first_down_rate=("first_down", "mean"),
        )
    )
    order = [
        "Short (1-2 yds)",
        "Medium (3-6 yds)",
        "Long (7+ yds)",
    ]
    grouped["distance_bucket"] = pd.Categorical(
        grouped["distance_bucket"], categories=order, ordered=True
    )
    return grouped.sort_values("distance_bucket").reset_index(drop=True)


def compute_fourth_down_by_score_state(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize 4th-down pass plays by score differential when available."""
    fourth_down = df[df["down"] == 4].copy()
    if "score_differential" not in fourth_down.columns:
        return pd.DataFrame(
            columns=[
                "score_state",
                "pass_plays",
                "mean_yards",
                "first_down_rate",
            ]
        )

    valid_score = fourth_down.dropna(subset=["score_differential"]).copy()

    def classify_score(diff: float) -> str:
        if diff < 0:
            return "Trailing (< 0)"
        if diff == 0:
            return "Tied (0)"
        return "Leading (> 0)"

    valid_score["score_state"] = valid_score["score_differential"].apply(
        classify_score
    )
    grouped = (
        valid_score.groupby("score_state", as_index=False)
        .agg(
            pass_plays=("yards_gained", "count"),
            mean_yards=("yards_gained", "mean"),
            first_down_rate=("first_down", "mean"),
        )
    )
    order = ["Trailing (< 0)", "Tied (0)", "Leading (> 0)"]
    grouped["score_state"] = pd.Categorical(
        grouped["score_state"], categories=order, ordered=True
    )
    return grouped.sort_values("score_state").reset_index(drop=True)


def create_charts(
    down_df: pd.DataFrame,
    fourth_df: pd.DataFrame,
    dist_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Generate and save HTML charts for down and 4th-down trends."""
    output_dir.mkdir(parents=True, exist_ok=True)

    fig_down = px.bar(
        down_df,
        x="down",
        y="mean_yards",
        title=(
            "Mean Yards Gained on Passing Plays by Down (2015-2025)"
        ),
        labels={"down": "Down", "mean_yards": "Mean Yards Gained"},
    )
    fig_down.write_html(str(output_dir / "passing_efficiency_by_down.html"))

    fig_fourth = px.line(
        fourth_df,
        x="season",
        y="first_down_rate",
        markers=True,
        title="4th-Down Pass First-Down Conversion Rate by Season",
        labels={"season": "Season", "first_down_rate": "First-Down Rate"},
    )
    fig_fourth.write_html(
        str(output_dir / "fourth_down_conversion_by_season.html")
    )

    fig_dist = px.bar(
        dist_df,
        x="distance_bucket",
        y="first_down_rate",
        title="4th-Down Pass Conversion Rate by Distance to Go",
        labels={
            "distance_bucket": "Distance to Go Bucket",
            "first_down_rate": "First-Down Conversion Rate",
        },
    )
    fig_dist.write_html(
        str(output_dir / "fourth_down_conversion_by_distance.html")
    )


def main() -> None:
    """Execute full analysis pipeline and output summary tables and charts."""
    df = load_and_clean_data(DATA_PATH)
    down_summary = compute_down_efficiency(df)
    fourth_summary = compute_fourth_down_trends(df)
    dist_summary = compute_fourth_down_by_distance(df)
    score_summary = compute_fourth_down_by_score_state(df)

    print("Down Efficiency:")
    print(down_summary.to_string(index=False))
    print("\nSeasonal 4th-Down Trends:")
    print(fourth_summary.to_string(index=False))
    print("\n4th-Down by Distance Bucket:")
    print(dist_summary.to_string(index=False))

    if not score_summary.empty:
        print("\n4th-Down by Score Differential:")
        print(score_summary.to_string(index=False))

    create_charts(down_summary, fourth_summary, dist_summary, OUTPUT_DIR)


if __name__ == "__main__":
    main()
