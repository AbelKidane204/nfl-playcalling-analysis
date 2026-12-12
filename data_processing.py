"""Data loading, cleaning, and core aggregations for NFL passing plays."""

import pandas as pd


DATA_PATH = "nfl_plays.parquet"
REQUIRED_COLS = [
    "play_type",
    "down",
    "ydstogo",
    "yards_gained",
    "first_down",
    "season",
]


def load_and_clean_data(file_path: str = DATA_PATH) -> pd.DataFrame:
    """Load passing play data and filter to valid down and yardage rows."""
    df = pd.read_parquet(file_path)
    valid_rows = (
        df["play_type"].notna()
        & df["down"].isin([1.0, 2.0, 3.0, 4.0])
        & df["ydstogo"].notna()
        & df["yards_gained"].notna()
        & df["first_down"].notna()
    )
    cleaned = df[valid_rows].copy()
    cleaned["down"] = cleaned["down"].astype(int)
    cleaned["first_down"] = cleaned["first_down"].astype(float)
    return cleaned


def compute_down_efficiency(df: pd.DataFrame) -> pd.DataFrame:
    """Compute passing counts, yardage stats, and first-down rate by down."""
    grouped = (
        df.groupby("down", as_index=False)
        .agg(
            play_count=("yards_gained", "count"),
            mean_yards=("yards_gained", "mean"),
            median_yards=("yards_gained", "median"),
            first_down_rate=("first_down", "mean"),
        )
        .sort_values("down")
        .reset_index(drop=True)
    )
    return grouped


def compute_fourth_down_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Compute seasonal 4th-down pass volume, yards, and conversion rate."""
    fourth_down = df[df["down"] == 4]
    trends = (
        fourth_down.groupby("season", as_index=False)
        .agg(
            fourth_down_plays=("yards_gained", "count"),
            mean_yards=("yards_gained", "mean"),
            first_down_rate=("first_down", "mean"),
        )
        .sort_values("season")
        .reset_index(drop=True)
    )
    return trends


def main() -> None:
    """Run data cleaning and print baseline down and season summaries."""
    cleaned = load_and_clean_data(DATA_PATH)
    print("Cleaned shape:", cleaned.shape)
    print("\nPassing Efficiency by Down:")
    print(compute_down_efficiency(cleaned).to_string(index=False))
    print("\n4th-Down Passing Trends by Season:")
    print(compute_fourth_down_trends(cleaned).to_string(index=False))


if __name__ == "__main__":
    main()
