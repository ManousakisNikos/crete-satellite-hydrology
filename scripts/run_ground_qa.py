import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crete_hydro.ground.quality import screen_ground, summarize_ground, yearly_coverage
from crete_hydro.storage import atomic_write_csv


def main():
    source = ROOT / "data/processed/spatial/hydrological_measurements_api_spatial.csv"
    output = ROOT / "outputs/reports/ground_qa"
    data = pd.read_csv(source, low_memory=False)
    report = screen_ground(data)
    summary = summarize_ground(report)
    coverage = yearly_coverage(report)
    flagged = report.loc[report["qa_status"].isin(["review", "invalid_numeric"])]

    atomic_write_csv(summary, output / "ground_qa_summary.csv")
    atomic_write_csv(flagged, output / "ground_qa_flagged.csv")
    atomic_write_csv(coverage, output / "ground_qa_yearly_coverage.csv")

    print("Ground records:", len(data))
    print("Stations:", data["station_id"].nunique())
    print("\nVARIABLE QA COUNTS")
    print(summary.groupby("variable")[["missing", "invalid_numeric", "review", "no_flag"]].sum().to_string())
    print("\nFLAGGED VALUES:", len(flagged))
    print("\n2026 COVERAGE")
    print(coverage.loc[coverage["year"].eq(2026), ["station_name", "recorded_days", "days_with_values", "last_numeric_date"]].to_string(index=False))
    print("\nReports:", output)
    print("Original data unchanged")


if __name__ == "__main__":
    main()
