# System architecture

The repository separates source data configuration, acquisition, spatial processing, sensor-specific feature extraction, data fusion, visualization and research experiments. `main.py` is the public CLI; internal scripts remain separately executable for diagnostics and reproducibility.

```mermaid
flowchart TD
  A[Ground open-data API] --> B[Acquisition and harmonization]
  R[Reference station tables] --> C[Spatial processing]
  B --> C
  C --> D[Station registry and bboxes]
  D --> E[CDSE STAC discovery]
  E --> F[Sentinel Hub Process API]
  F --> G[Sensor-specific features and QA]
  C --> H[Daily ground-satellite join]
  G --> H
  H --> I[Historical master datasets]
  I --> J[GIS dashboard]
  I --> K[Training readiness and features]
  B --> L[Ground QA]
  L --> K
  K --> M[2018 development and selection]
  M --> N[2026 frozen evaluation]
  K --> N
  N --> O[Error analysis]
```

## Components

| Path | Responsibility |
|---|---|
| `src/crete_hydro/ground/` | API acquisition, harmonization, QA and checkpoint refresh |
| `src/crete_hydro/spatial/` | Coordinate transformation, station registry, bboxes and GeoJSON |
| `src/crete_hydro/satellite/` | Catalog and Process clients, per-sensor extraction, history validation |
| `src/crete_hydro/fusion.py` | Station/date joins |
| `src/crete_hydro/history_fusion.py` | Refresh ground joins and preliminary QA |
| `scripts/run_*_periods.py` | Monthly sensor orchestration |
| `scripts/build_historical_master.py` | Checked multi-period assembly |
| `dashboard.py`, `dashboard_*.py` | Streamlit, raster display, comparison, timeline and cache |
| `scripts/prepare_ml_features.py`, `scripts/run_ml_*.py` | Fixed experimental stages |
| `tests/` | Unit and optional local integration tests |

## Generated data layout

```text
data/processed/
  hydrological_measurements_api.csv
  spatial/
    station_registry.csv
    station_bboxes.csv
    hydrological_measurements_api_spatial.csv
  historical/<start>_<end>/
    satellite_ground_master.csv
    dataset_summary.csv
  ml_features/water_level_v1/
outputs/
  api_pilot/history_s1/<period>/
  api_pilot/history_s2/<period>/
  api_pilot/history_s3/<period>/
  ground_refresh/<batch>/
  reports/stac_periods/<period>/
  reports/ground_qa/
  reports/training_readiness/<period>/
  reports/ml_baselines/validation_2018/
  reports/ml_nonlinear/validation_2018/
  reports/ml_tuning/validation_2018/
  reports/ml_fusion/validation_2018/
  reports/ml_final_evaluation/test_2026/
  reports/ml_error_analysis/test_2026/
```

The list shows important paths, not every generated file. Maintain the local raster and metadata paths referenced by master tables. Generated datasets, large binary outputs and credentials are excluded from Git. The source-only repository can regenerate data using provider APIs but does not guarantee byte-for-byte regeneration of mutable external datasets.

## Resilience and integrity

STAC discovery uses pagination and bounded retries. The active standalone client was compared with the legacy client across five bboxes for January–March 2026: 967 acquisition rows each, identical sorted tables. This validates the tested period, not every possible API response. Process requests reuse OAuth tokens and retry selected transient errors. The ground checkpoint workflow preserves previously available values when a download fails or loses data. Historical assembly validates completeness and key uniqueness; invalid observations are retained with explicit QA statuses rather than silently treated as valid measurements.
