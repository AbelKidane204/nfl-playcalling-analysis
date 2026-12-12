# NFL Passing Efficiency & 4th-Down Trends (2015–2025)

**Author:** Abel Kidane  
**Course:** CSE 163 — Intermediate Data Programming  

## Overview
This project analyzes 221,045 NFL passing plays from the 2015 through 2025 seasons (`nfl_plays.parquet`) to evaluate how passing efficiency changes across downs 1–4 and how 4th-down passing volume and conversion rates vary over time and by game situation (distance to go and score differential).

## Repository Structure
* `data_processing.py` — Loads `nfl_plays.parquet`, validates and cleans down/yardage fields, and computes baseline down-by-down passing efficiency and seasonal 4th-down summary tables.
* `analysis.py` — Imports `data_processing.py`, computes situational 4th-down breakdowns by distance-to-go bucket (`ydstogo`) and score differential (`score_differential`), prints summary tables, and saves interactive Plotly HTML visualizations to `outputs/`.
* `test_eda.py` — Unit tests verifying data aggregation, filtering, distance bucketing, and score-state classification logic on small, hand-verifiable sample DataFrames.
* `README.md` — Project overview, setup instructions, and commands to reproduce all results.

## Setup & Installation
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/AbelKidane204/nfl-playcalling-analysis.git](https://github.com/AbelKidane204/nfl-playcalling-analysis.git)
   cd nfl-playcalling-analysis