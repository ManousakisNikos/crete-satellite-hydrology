import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crete_hydro.ground.refresh import collect_refresh


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True)
    args = parser.parse_args()
    report, folder = collect_refresh(ROOT, args.batch)
    print("\nGROUND REFRESH STATUS")
    columns = ["station_name", "status", "checkpoint", "old_rows", "downloaded_rows", "new_days", "removed_days", "lost_values", "candidate_rows"]
    print(report.reindex(columns=columns).to_string(index=False))
    print("\n", report["status"].value_counts().to_string(), sep="")
    print("Reports:", folder)
    print("Original datasets unchanged. Candidate only; not published.")


if __name__ == "__main__":
    main()
