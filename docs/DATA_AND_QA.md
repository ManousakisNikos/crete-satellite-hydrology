# Data sources and quality assurance

## Sources and spatial domain

Ground data are retrieved through the [Decentralized Administration of Crete open-data portal](https://data.apdkritis.gov.gr/) datastore API. Credit: Directorate of Water, Decentralized Administration of Crete (Διεύθυνση Υδάτων Αποκεντρωμένης Διοίκησης Κρήτης). The [Almyros hydrological dataset](https://data.apdkritis.gov.gr/dataset/ydrologika-dedomena-ydrologikoy-stathmoy-almyros) explicitly specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); verify the individual source terms and the provenance of the station-coordinate reference tables before redistribution. `data/reference/api_sources.csv` selects resources; `station_coordinates.csv` and the other reference tables define the study area. The registry includes 14 stations, ten active in the research snapshot. Coordinates are transformed from Greek Grid (EPSG:2100) to WGS 84 (EPSG:4326), using explicit longitude/latitude ordering. Five approximately 24 km bounding boxes group nearby active stations for catalog discovery.

Satellite discovery uses the [CDSE STAC API](https://documentation.dataspace.copernicus.eu/APIs/STAC.html), and imagery is extracted using the [Sentinel Hub Process API](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Process.html). The active code queries `sentinel-1-grd`, `sentinel-2-l1c` and `sentinel-3-olci-l1b`. Consult the [CDSE terms and conditions](https://dataspace.copernicus.eu/terms-and-conditions) and the [Sentinel Hub data documentation](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/S3OLCIL2.html) for data provenance, access and reuse. Published processed Sentinel imagery should carry the applicable Copernicus/Sentinel Hub credit, including the actual acquisition year(s). Preserve basemap attribution in screenshots and verify the corresponding provider terms. Code licensing is separate from the terms governing source data and imagery. The original external STAC project was used during development; its exact upstream attribution/license remains to be verified before publication. The active catalog implementation no longer requires that project.

## Sensor processing

| Sensor | Local chip | Observations | Interpretation limits |
|---|---|---|---|
| S1 GRD | 5 × 5 pixels, nominal 10 m grid, 50 m extent | VV/VH gamma-nought terrain-corrected backscatter, dB, incidence angle, orbit, shadow/data mask | Sensitive to geometry, roughness and moisture; not a direct water-level measurement |
| S2 L1C | 5 × 5, nominal 10 m grid, 50 m extent | TOA spectral reflectance, NDVI, cloud mask/probability, data mask and product identity | Not surface reflectance; resampling does not increase native resolution; CLM/CLP are coarse (160 m) products |
| S3 OLCI L1B | 3 × 3, nominal 300 m grid, 900 m extent | 21 radiance bands and OLCI quality flags | Mixed land/water pixels, glint and atmospheric effects; radiance is not land-surface temperature |

The chips are sampled around station locations; they need not represent the exact physical water surface or the contributing catchment. Larger imagery shown in the dashboard is an on-demand visualization product, not the training chip dataset.

NDVI = (B08 − B04) / (B08 + B04), subject to finite valid reflectance and nonzero denominator. Radar dB conversion uses 10 log10 of positive linear backscatter. VV−VH in dB is a derived contrast feature.

## Temporal matching and QA

The master joins station IDs and calendar dates, using the UTC satellite acquisition day and the recorded ground date. This is a same-day association, not proof of simultaneous measurements; exact time-of-day alignment and ground timezone metadata remain limitations. Multiple acquisitions can share the same ground target. The key contains bbox, sensor, image/product context and station ID; dates and identity are checked. Missing ground rows and missing ground values are distinguished.

Preliminary QA requires a valid basic pair and matching STAC product; additional rules are sensor-specific:

- S1: valid radar QA and `valid_radar` status.
- S2: valid spectral and NDVI values plus `preliminary_clear` (cloud probability below 0.20 and applicable cloud/data checks).
- S3: OLCI QA and `preliminary_valid` status. Bright-flagged rows are retained at this stage and excluded in the primary ML feature policy.

These are screening criteria, not a guarantee of cloud-free, physically representative or calibrated hydrological observations.

Ground QA records missing/non-numeric values and review flags such as implausible signs or temperature, zero readings and isolated abrupt changes. Review flags are not automatic proof of measurement error. The retrospective temporal checks can use subsequent measurements and must not serve as operational model predictors. Unit metadata are documented in `ground_units.csv`: water level (m), water temperature (°C), conductivity (µS/cm) and precipitation (mm) where source documentation confirms them. Water depth, absolute level and dam volume units are not universally verified; station vertical reference/datum is unresolved. Do not infer units or convert without documentation.

## Coverage and provenance

The December 2026 ground refresh snapshot contained 37,679 rows (2015-01-27 to 2026-12-13), with nine stations refreshed and Tympaki A3 retained from an older successful retrieval after the API lock failure. Data completeness varies by station and date. Preserve source identifiers, retrieval metadata, ground refresh reports, STAC manifests, local files and QA reports for the original experiment. Current API downloads may differ from the recorded snapshot. December satellite data are outside the completed fixed ML experiment.
