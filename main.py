import argparse
import sys
from pathlib import Path

import pandas as pd
import subprocess
from datetime import date, datetime, timezone


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from crete_hydro.ground.acquisition import (
    load_sources,
    create_session,
    download_station
)
from crete_hydro.ground.harmonization import clean_station_data
from crete_hydro.spatial.coordinates import main as coordinates_main
from crete_hydro.spatial.bboxes import main as bboxes_main
from crete_hydro.spatial.points import main as points_main


def run_api(test_station=None, save=False):
    source_file = ROOT / "data" / "reference" / "api_sources.csv"
    _, selected = load_sources(source_file)

    if test_station:
        selected = selected[
            selected["station_name"] == test_station
        ]

        if selected.empty:
            raise ValueError("Station not found or not selected")

    datasets = []
    reports = []

    with create_session() as session:
        for row in selected.itertuples(index=False):
            print("Processing:", row.station_name)

            raw = download_station(
                row.resource_id,
                session=session,
                max_pages=1 if test_station else None
            )

            clean, raw_rows, invalid, duplicates = clean_station_data(
                raw,
                row.station_name,
                row.resource_id
            )

            datasets.append(clean)

            reports.append({
                "station_name": row.station_name,
                "resource_id": row.resource_id,
                "raw_rows": raw_rows,
                "final_rows": len(clean),
                "invalid_datetime": invalid,
                "duplicates_removed": duplicates,
                "first_date": clean["datetime"].min(),
                "last_date": clean["datetime"].max()
            })

    measurements = pd.concat(
        datasets,
        ignore_index=True
    )

    measurements = measurements.sort_values(
        ["station_name", "datetime"]
    ).reset_index(drop=True)

    report = pd.DataFrame(reports)

    if measurements["datetime"].isna().any():
        raise ValueError("Invalid dates found")

    if measurements.duplicated(
        ["station_name", "datetime"]
    ).any():
        raise ValueError("Duplicate measurements found")

    if measurements["station_name"].nunique() != len(selected):
        raise ValueError("Some stations have no measurements")

    print()
    print("Records:", len(measurements))
    print("Stations:", measurements["station_name"].nunique())
    print()
    print(report.to_string(index=False))

    if save:
        output_dir = ROOT / "data" / "processed"
        reports_dir = ROOT / "outputs" / "reports"

        output_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)

        measurements.to_csv(
            output_dir / "hydrological_measurements_api.csv",
            index=False,
            encoding="utf-8-sig",
            date_format="%Y-%m-%d %H:%M:%S"
        )

        report.to_csv(
            reports_dir / "api_harmonization_report.csv",
            index=False,
            encoding="utf-8-sig"
        )

        print()
        print("API datasets saved successfully")


def run_spatial():
    print()
    print("Preparing station coordinates...")
    coordinates_main()

    print()
    print("Generating station bounding boxes...")
    bboxes_main()

    print()
    print("Creating station GeoJSON...")
    points_main()

    print()
    print("Spatial pipeline completed successfully")



def run_script(script, *arguments):
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / script),
            *arguments
        ],
        cwd=ROOT,
        check=True
    )


def run_history(start, end, mode):
    dates = [
        "--start", start.isoformat(),
        "--end", end.isoformat()
    ]

    if mode != "build":
        for sensor in ["s1", "s2", "s3"]:
            print(
                f"\n===== {sensor.upper()} | {mode} =====",
                flush=True
            )

            run_script(
                f"run_{sensor}_periods.py",
                *dates,
                "--mode", mode
            )

    if mode in {"build", "download"}:
        print(
            "\n===== HISTORICAL MASTER =====",
            flush=True
        )

        run_script(
            "build_historical_master.py",
            *dates
        )



def run_dashboard():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(ROOT / "dashboard.py"),
            "--server.address",
            "127.0.0.1"
        ],
        cwd=ROOT,
        check=True
    )


ML_STAGES = {
    "prepare": ("prepare_ml_features.py",),
    "baselines": ("run_ml_baselines.py",),
    "nonlinear": ("run_ml_nonlinear.py",),
    "tune": ("run_ml_tuning.py",),
    "fusion": ("run_ml_fusion.py",),
    "development": (
        "run_ml_baselines.py",
        "run_ml_nonlinear.py",
        "run_ml_tuning.py",
        "run_ml_fusion.py"
    ),
    "evaluate": ("run_ml_final_evaluation.py",),
    "errors": ("run_ml_error_analysis.py",)
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        description="Crete Satellite Hydrology: ground data, satellite history, GIS and research experiments.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py --ground-pipeline\n"
            "  python main.py --history --start 2018-01-01 --end 2018-01-31 --mode plan\n"
            "  python main.py --training-readiness --start 2018-01-01 --end 2018-12-31\n"
            "  python main.py --ml prepare\n"
            "  python main.py --ml development\n"
            "  python main.py --ml evaluate\n"
            "  python main.py --ml errors\n\n"
            "ML stages reproduce the fixed 2018 / Jan-Nov 2026 water-level study.\n"
            "Run ground QA and readiness reports for both periods before ML prepare.\n"
            "Evaluation is separate from development; do not tune on test results."
        )
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument("--test-station", type=str, help="Fetch one page for a named ground station without saving")
    group.add_argument("--all", action="store_true", help="Download and save ground data")
    group.add_argument("--spatial", action="store_true", help="Rebuild spatial ground tables and bounding boxes")
    group.add_argument("--ground-pipeline", action="store_true", help="Download ground data and rebuild spatial tables")
    group.add_argument("--ground-refresh", metavar="BATCH", help="Create a checkpointed ground refresh candidate; does not publish it")
    group.add_argument("--ground-audit", action="store_true", help="Report historical ground coverage")
    group.add_argument("--ground-qa", action="store_true", help="Generate ground quality reports")
    group.add_argument("--history", action="store_true", help="Run the historical satellite pipeline")
    group.add_argument("--training-readiness", action="store_true", help="Audit targets for an existing historical master")
    group.add_argument("--ml", choices=tuple(ML_STAGES), help="Run a reproducible water-level ML stage")
    group.add_argument("--dashboard", action="store_true", help="Launch the local GIS dashboard (default)")

    parser.add_argument("--start", type=date.fromisoformat, help="Inclusive start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=date.fromisoformat, help="Inclusive end date (YYYY-MM-DD)")
    parser.add_argument("--mode", choices=["plan", "discover", "download", "build"], help="Historical pipeline mode (default: build)")

    args = parser.parse_args(argv)
    date_options = args.start is not None or args.end is not None
    if args.dashboard or not argv:
        if date_options or args.mode:
            parser.error("History options cannot be used with dashboard mode")
        try:
            run_dashboard()
        except KeyboardInterrupt:
            pass
        except subprocess.CalledProcessError as error:
            raise SystemExit(error.returncode)
        return

    non_history = (
        args.test_station is not None or args.all or args.spatial
        or args.ground_pipeline or args.ground_refresh is not None
        or args.ground_audit or args.ground_qa or args.ml is not None
    )
    if non_history and (date_options or args.mode):
        parser.error("Date and history mode options cannot be used with ground or ML commands")

    if args.training_readiness:
        if args.mode:
            parser.error("--mode is only for the historical pipeline")
        if args.start is None or args.end is None:
            parser.error("Training readiness requires --start and --end")
        if args.start > args.end:
            parser.error("--start must not be after --end")

    try:
        if args.ground_refresh is not None:
            run_script("refresh_ground_checkpoints.py", "--batch", args.ground_refresh)
            return
        if args.ground_audit:
            run_script("audit_ground_history.py")
            return
        if args.ground_qa:
            run_script("run_ground_qa.py")
            return
        if args.training_readiness:
            run_script("audit_training_readiness.py", "--start", args.start.isoformat(), "--end", args.end.isoformat())
            return
        if args.ml is not None:
            for script in ML_STAGES[args.ml]:
                print(f"\n===== {script} =====", flush=True)
                run_script(script)
            return
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode)

    if args.test_station is not None:
        run_api(test_station=args.test_station)

    elif args.all:
        run_api(save=True)

    elif args.spatial:
        run_spatial()

    elif args.ground_pipeline:
        run_api(save=True)
        run_spatial()

        print(
            "\nGround Data Pipeline completed successfully"
        )

    else:
        mode = args.mode or "build"

        if (args.start is None) != (args.end is None):
            parser.error("Provide both --start and --end")

        if mode in {"discover", "download"} and args.start is None:
            parser.error(
                "Provide an explicit date range for discover or download"
            )

        start = args.start or date(2018, 6, 1)
        end = args.end or date(2018, 7, 31)

        if start > end:
            parser.error("--start must not be after --end")

        if mode in {"discover", "download"} and end >= datetime.now(timezone.utc).date():
            parser.error("Discovery and download require a closed UTC date range")

        try:
            run_history(start, end, mode)

        except subprocess.CalledProcessError as error:
            raise SystemExit(error.returncode)


if __name__ == "__main__":
    main()
