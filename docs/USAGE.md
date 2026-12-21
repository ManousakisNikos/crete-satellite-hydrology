# Usage

All commands are run from the project root with the Python environment activated. Dates use `YYYY-MM-DD` and are inclusive.

## Main CLI

```cmd
python main.py --help
```

| Option | Function |
|---|---|
| No arguments or `--dashboard` | Launch local GIS dashboard |
| `--test-station NAME` | Retrieve one ground API page without saving |
| `--all` | Retrieve and save ground data |
| `--spatial` | Rebuild spatial tables from saved ground measurements |
| `--ground-pipeline` | Ground retrieval and spatial processing |
| `--ground-refresh BATCH` | Create checkpointed refresh candidate; does not publish |
| `--ground-audit` | Report historical ground coverage |
| `--ground-qa` | Generate ground quality reports |
| `--history --start DATE --end DATE --mode MODE` | Historical satellite workflow |
| `--training-readiness --start DATE --end DATE` | Audit existing historical master targets |
| `--ml STAGE` | Fixed water-level research workflow |

ML stages: `prepare`, `baselines`, `nonlinear`, `tune`, `fusion`, `development`, `evaluate`, `errors`. `development` runs the four development experiment stages, never the final evaluation. See [the reproduction guide](MACHINE_LEARNING.md).

## Historical modes

| Mode | Behavior |
|---|---|
| `plan` | Report period cache presence without satellite requests |
| `discover` | Query or reuse STAC reports, not imagery |
| `download` | Discover, retrieve station chips, extract features, validate and build historical master |
| `build` | Rebuild historical master from completed monthly records and current spatial ground tables; no new imagery |

Always supply explicit dates. Internally, periods are split by calendar month, including partial boundary months. Discovery/download reject current or future UTC days. A closed period is not a guarantee of upstream publication completeness. Prefer month-aligned periods for reproducibility and reuse. Downloads may consume API quota; first test a single month and monitor the CDSE dashboard. Re-running completed periods can reuse validated local output. Preserve cache and manifests to resume interrupted runs.

```cmd
python main.py --history --start 2018-06-01 --end 2018-07-31 --mode download
python main.py --history --start 2018-06-01 --end 2018-07-31 --mode build
```

Use the second command only when a rebuild is needed. The builder checks duplicate keys, period coverage and referenced files. It refreshes ground joins and QA without re-downloading satellite chips. Do not mix partial period caches with different boundaries and assume they are identical. `scripts/run_stac_period.py --refresh` supports explicit cache refresh, with a guard against replacing discovery for existing satellite history; do not bypass that guard to alter a research snapshot.

## Safe ground refresh (existing baseline only)

A new installation should use `--ground-pipeline` first. For an existing research dataset, prefer checkpoints to an unconditional overwrite:

```cmd
python main.py --ground-refresh refresh_01
```

Inspect `outputs/ground_refresh/refresh_01/refresh_report.csv` and `candidate_ground.csv`. Failed or regressive station retrievals retain the old station data. A batch is tied to the baseline and source configuration; use a new name after either changes. Preserve original raw and spatial data and the reports before approving a replacement. Only after manual review, in Windows CMD:

```cmd
copy /-Y outputs\ground_refresh\refresh_01\candidate_ground.csv data\processed\hydrological_measurements_api.csv
python main.py --spatial
python main.py --ground-qa
```

Rebuild historical masters deliberately if the updated ground snapshot should be used. Rebuilding can change target values or coverage and therefore previously reported ML results. Never overwrite the frozen experiment without retaining the old files.

## Dashboard

Run `python main.py`, select a generated historical period, and choose a sensor, station and date. The timeline supports step navigation and playback. Map controls show station and bbox layers, local pixel data and selectable raster layers. Larger bbox images are fetched only on explicit request (not during playback), subject to credentials and quota. Cache management reports cached files and offers export controls. Hydrological comparison uses same-day paired summaries and exploratory correlations; it is not a causal or forecasting tool.

![Radar imagery example](images/sentinel1.png)

![OLCI imagery example](images/sentinel3.png)

![Hydrological comparison example](images/comparison.png)

These are development-phase screenshots illustrating the interface rather than a live view of a fresh installation.
