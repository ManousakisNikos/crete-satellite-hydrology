# Installation

## Requirements

Use Python 3.11, an internet connection for data retrieval and map tiles, sufficient local disk space, and an account with Copernicus Data Space Ecosystem (CDSE) for Process API calls. The reference development environment used Python 3.11.15 on Windows with Conda. The pinned direct dependencies reflect that working environment; they are not a complete platform-independent dependency lock. A separate Windows Conda environment with Python 3.11.18 was tested successfully on 15 December 2026. Other operating systems and a complete fresh live API acquisition have not been independently verified.

From the repository root:

```cmd
conda create -n crete-hydro python=3.11 -y
conda activate crete-hydro
python -m pip install -r requirements-dev.txt -r requirements-ml.txt
python -m pip check
python -m pytest tests -q
python main.py --help
```

For data collection/dashboard only, `python -m pip install -r requirements.txt` is sufficient in principle; install both additional requirement files for the full research workflow and test suite. Do not modify the original research environment just to test a clean installation.

The full local suite recorded 98 passing tests in the new environment. The source-only release candidate recorded 95 passing tests and 3 expected skips, with no broken requirements reported by pip check. Three integration tests depend on generated spatial files. The dashboard also opened without historical datasets and displayed its expected empty state. The tests are not a substitute for checking a live API request or opening the dashboard. The observed `PytestRemovedIn10Warning` from the anyio plugin did not cause test failures.

## Credentials

Create a CDSE account at <https://dataspace.copernicus.eu/> and an OAuth client through the Sentinel Hub dashboard at <https://shapps.dataspace.copernicus.eu/dashboard/>. Consult [Sentinel Hub authentication](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Overview/Authentication.html) for the provider's instructions.

Copy the template in Windows CMD:

```cmd
copy .env.example .env
```

On a POSIX shell use `cp .env.example .env`. Edit the local `.env` with your own values:

```dotenv
CDSE_CLIENT_ID=
CDSE_CLIENT_SECRET=
CARTO_API_KEY=
```

The first two are needed for the Process API, not public STAC discovery or ground retrieval. CARTO credentials are optional for the corresponding basemaps; use OpenStreetMap without a CARTO key. Never send or publish the filled `.env`, tokens or private keys. Revoke and replace any exposed secret.

## First run

```cmd
python main.py --ground-pipeline
python main.py --history --start 2018-06-01 --end 2018-06-30 --mode plan
python main.py --history --start 2018-06-01 --end 2018-06-30 --mode discover
python main.py --history --start 2018-06-01 --end 2018-06-30 --mode download
python main.py
```

The ground pipeline generates spatial tables needed by discovery and the dashboard. Download mode creates the historical master automatically. The application does not include a bundled demonstration dataset; launching it before the pipeline may show “No historical datasets found”.

## Troubleshooting

| Symptom | Action |
|---|---|
| Missing module | Activate the new environment and install the relevant requirements; run `python -m pip check`. |
| Missing Copernicus OAuth credentials | Verify local `.env` variable names and your client configuration without printing secrets. |
| HTTP 401/403 | Check credentials, account access and API endpoint. |
| HTTP 429 or server error | Check account quota and retry guidance; resume the same period rather than deleting completed files. |
| Ground API datastore lock | Retry or use the checkpoint refresh workflow on an existing baseline. |
| No historical datasets | Run the ground pipeline and historical download first. |
| Missing raster | Keep the downloaded raster/metadata tree with its master; use the original root or regenerate outputs. |
| Changed API results | Preserve the original research snapshot and document differences in regenerated data. |

The dashboard binds to localhost by default; do not expose it publicly without reviewing authentication, privacy and deployment security. No external STAC repository is required by the active code.
