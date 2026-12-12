"""Unit tests for data_processing.py and analysis.py."""

import pandas as pd
from analysis import (
    bucket_ydstogo,
    compute_fourth_down_by_distance,
    compute_fourth_down_by_score_state,
)
from data_processing import compute_down_efficiency, compute_fourth_down_trends


def test_compute_down_efficiency() -> None:
    """Verify down-level aggregation outputs expected columns and values."""
    sample = pd.DataFrame({
        "down": [1.0, 1.0, 3.0, 4.0],
        "yards_gained": [8.0, 2.0, 12.0, 4.0],
        "first_down": [1.0, 0.0, 1.0, 1.0],
    })
    result = compute_down_efficiency(sample)

    assert list(result["down"]) == [1, 3, 4]
    first_down_row = result[result["down"] == 1].iloc[0]
    assert first_down_row["play_count"] == 2
    assert first_down_row["mean_yards"] == 5.0
    assert first_down_row["first_down_rate"] == 0.5


def test_compute_fourth_down_trends() -> None:
    """Verify 4th-down seasonal summary filters and aggregates accurately."""
    sample = pd.DataFrame({
        "season": [2020, 2020, 2021, 2021],
        "down": [4, 3, 4, 4],
        "yards_gained": [5.0, 15.0, 0.0, 6.0],
        "first_down": [1.0, 1.0, 0.0, 1.0],
    })
    result = compute_fourth_down_trends(sample)

    assert list(result["season"]) == [2020, 2021]
    row_2020 = result[result["season"] == 2020].iloc[0]
    assert row_2020["fourth_down_plays"] == 1
    assert row_2020["first_down_rate"] == 1.0

    row_2021 = result[result["season"] == 2021].iloc[0]
    assert row_2021["fourth_down_plays"] == 2
    assert row_2021["first_down_rate"] == 0.5


def test_fourth_down_situational_helpers() -> None:
    """Verify distance bucketing and score-state aggregation on 4th down."""
    assert bucket_ydstogo(1) == "Short (1-2 yds)"
    assert bucket_ydstogo(4) == "Medium (3-6 yds)"
    assert bucket_ydstogo(10) == "Long (7+ yds)"

    sample = pd.DataFrame({
        "down": [4, 4, 4, 2],
        "ydstogo": [1.0, 4.0, 8.0, 10.0],
        "yards_gained": [2.0, 0.0, 12.0, 7.0],
        "first_down": [1.0, 0.0, 1.0, 0.0],
        "score_differential": [-3.0, 0.0, 7.0, -7.0],
    })

    dist_res = compute_fourth_down_by_distance(sample)
    short_row = dist_res[
        dist_res["distance_bucket"] == "Short (1-2 yds)"
    ].iloc[0]
    assert short_row["pass_plays"] == 1
    assert short_row["first_down_rate"] == 1.0

    score_res = compute_fourth_down_by_score_state(sample)
    trailing_row = score_res[
        score_res["score_state"] == "Trailing (< 0)"
    ].iloc[0]
    assert trailing_row["pass_plays"] == 1
    assert trailing_row["first_down_rate"] == 1.0


def main() -> None:
    """Run all unit tests."""
    test_compute_down_efficiency()
    test_compute_fourth_down_trends()
    test_fourth_down_situational_helpers()
    print("All tests passed!")


if __name__ == "__main__":
    main()
