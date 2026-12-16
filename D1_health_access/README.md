# D1 – Health-facility access in Burkina Faso (Topic 07)

S5 IIAA · GPU Parallel Computing with CUDA. Straight-line distance from every
populated WorldPop cell to the nearest mapped health facility, on the GPU.
Proposal: [docs/S5_D1_Proposal_Topic07_Health_Access.pdf](docs/S5_D1_Proposal_Topic07_Health_Access.pdf).
Team's google drive: https://drive.google.com/drive/folders/1Yb_laREbQgIhLUXbwqcr2uPwxRIXlD91?dmr=1&ec=wgc-drive-globalnav-goto

## Layout

| Path | What | In git |
|---|---|---|
| `prepare.py` | Step 1 (CPU): keep populated cells, project cells + facilities to TM 1.5° W, write `.npz` | yes |
| `prepared/` | Output of `prepare.py` (`prepared_1km.npz` 6.6 MB, `prepared_100m.npz` 656 MB) | no, rebuild |
| `worldpop_bfa_2020/` | WorldPop 2020 `bfa_ppp_2020.tif` (100 m) and `bfa_ppp_2020_1km_Aggregated.tif` | no, download |
| `hotosm_bfa_health_facilities/` | OSM facilities: `facilities_all_20261204.csv` (962 points, the kernel input), `facilities_osm_20261204.gpkg`, original HOT export | yes |
| `hotosm_bfa_health_facilities/cross_border/` | Border (geoBoundaries) and the Overpass queries + responses, snapshot 2026-12-04 | yes |
| `Health facility access.qgz` | QGIS project with all the layers | yes |
| `docs/` | Proposal (.docx, .pdf) | yes |

## Setup

```powershell
uv sync
```

Download the two WorldPop rasters into `worldpop_bfa_2020/`:

- https://data.worldpop.org/GIS/Population/Global_2000_2020/2020/BFA/bfa_ppp_2020.tif
- https://data.worldpop.org/GIS/Population/Global_2000_2020_1km/2020/BFA/bfa_ppp_2020_1km_Aggregated.tif

Then build the prepared grids:

```powershell
uv run python prepare.py --grid 1km
uv run python prepare.py --grid 100m
```

## Data

- Population: WorldPop 2020, DOI 10.5258/SOTON/WP00645, CC BY 4.0.
- Facilities: © OpenStreetMap contributors, ODbL. Overpass snapshot 2026-12-04;
  amenity = hospital, clinic or healthcare = hospital, clinic, centre;
  same-name objects closer than 50 m merged; 891 in Burkina Faso + 71 within 20 km of the border.
