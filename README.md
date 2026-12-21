# Crete Satellite Hydrology

Explore how water levels recorded at hydrological stations in Crete relate to satellite observations on the same day. This Python project brings together ground measurements, Sentinel-1 radar, Sentinel-2 multispectral imagery and Sentinel-3 ocean and land colour observations.

[Installation](docs/INSTALLATION.md) · [Dashboard and CLI](docs/USAGE.md) · [Data quality](docs/DATA_AND_QA.md) · [Architecture](docs/ARCHITECTURE.md) · [ML experiment](docs/MACHINE_LEARNING.md) · [Results](docs/RESULTS.md)

![Sentinel-3 OLCI Oa08 radiance with hydrological stations in Crete on the dashboard map](docs/images/sentinel3-olci-oa08.png)

*The local dashboard lets you choose a station and acquisition date, inspect a pixel and compare satellite features with ground measurements. The image above shows an example from the study.*

## Quick start

The commands below use Windows Command Prompt with Git and Conda. If you downloaded a ZIP, extract it and open the project folder instead of running the first two lines.

```cmd
git clone https://github.com/ManousakisNikos/crete-satellite-hydrology.git
cd crete-satellite-hydrology
conda create -n crete-hydro python=3.11 -y
conda activate crete-hydro
python -m pip install -r requirements-dev.txt -r requirements-ml.txt
python -m pip check
python main.py --help
```

Check the installation with `python -m pytest tests -q`. In the Windows source-only check, 95 tests passed and three skipped because the spatial tables had not yet been generated. See [installation and troubleshooting](docs/INSTALLATION.md) for details.

### 1. Explore station data without credentials

Run these commands in a fresh checkout. They retrieve public measurements, generate station coordinates and search the satellite catalogue for June 2018. They require internet access and do not download imagery.

```cmd
python main.py --ground-pipeline
python main.py --ground-qa
python main.py --history --start 2018-06-01 --end 2018-06-30 --mode discover
```

Check the station points in `data/processed/spatial/` and the quality reports in `outputs/reports/ground_qa/`. The study covered ten active stations in five search regions. For an existing dataset, use the [checkpoint refresh workflow](docs/USAGE.md#safe-ground-refresh-existing-baseline-only) to review new readings before replacing the old ones.

### 2. Load a month in the dashboard

The repository includes source code and reference tables. Satellite images and historical datasets are generated locally. Without a completed historical period the dashboard opens in an empty state.

Create a [Copernicus Data Space OAuth client](docs/INSTALLATION.md#credentials). If you have no local `.env` file, run `copy .env.example .env` and fill in `CDSE_CLIENT_ID` and `CDSE_CLIENT_SECRET`. Keep your credentials private. The optional CARTO key is unnecessary for OpenStreetMap.

**The download uses Copernicus processing quota.** It also builds the historical dataset for the selected period.

```cmd
python main.py --history --start 2018-06-01 --end 2018-06-30 --mode download
python main.py
```

Open the local address printed in the terminal. Select June 2018, choose a station and step through the available dates. Stop the server with Ctrl+C. To reopen the dashboard later, activate the environment and run `python main.py`.

## Water-level study

Does satellite imagery improve same-day estimates at known stations? The [experiment](docs/MACHINE_LEARNING.md) used 2018 for development and January–November 2026 for evaluation. All three comparisons below use the same 1,569 station-days at seven stations.

| Model | Mean of station MAEs (m) |
|---|---:|
| Historical mean for each station | 3.3548 |
| Station and season | 3.6518 |
| Station, season and three satellite sensors | 3.6103 |

Fusion reduced the seasonal model's error by 1.14%. The historical station mean achieved the lowest error. [Full results](docs/RESULTS.md) include sensor coverage, quality checks and limitations. Fresh API responses can differ from the study snapshot.

## Project layout

| Path | Contents |
|---|---|
| `main.py` | Command-line entry point and dashboard launcher |
| `dashboard*.py` | Streamlit interface, maps, timeline and comparisons |
| `src/crete_hydro/` | Acquisition, spatial processing, sensor features and matching |
| `data/reference/` | Station metadata, spatial bounds, units and API resource IDs |
| `scripts/` | Processing stages and research experiments |
| `tests/` | Automated checks |
| `docs/` | Guides, screenshots and recorded results |

Ground observations come from the Directorate of Water of the Decentralized Administration of Crete. Satellite data come from the Copernicus Data Space Ecosystem. See [sources, attribution and data limitations](docs/DATA_AND_QA.md). Credentials, generated datasets, caches and backups stay local.
