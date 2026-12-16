# Health-facility access in Burkina Faso, on the GPU

S5 IIAA · GPU Parallel Computing with CUDA · Topic 07.
For every populated WorldPop cell (1 km for development, 100 m for the full run) we compute the straight-line distance to the nearest mapped health facility on the GPU, then the share of the population within 5, 10 and 20 km of care, and where k new facilities would cover the most people.
Proposal: [report/S5_D1_Proposal_Topic07_Health_Access.pdf](report/S5_D1_Proposal_Topic07_Health_Access.pdf).
Team's Google Drive (large data): https://drive.google.com/drive/folders/1Yb_laREbQgIhLUXbwqcr2uPwxRIXlD91

## Who owns what

| File | Owner | Reviewer |
|---|---|---|
| `src/prepare.py` (data prep: WorldPop, OSM, projection) | Rayan | Esther |
| `src/distance_kernels.py` (naive + tiled distance, min-reduction, timing table) | Esther | Cédric |
| `src/optimisation.py` (placement of new facilities, MCLP greedy on GPU) | Cédric | Fatim |
| `src/histogram.py` (histogram, sum, scan, access curve) | Fatim | Ramzi |
| `src/baselines.py` (NumPy, cKDTree) | Ramzi | Rayan |
| `src/checks.py` (GPU vs CPU checks) | Ramzi | Rayan |
| `report/` (D2 report, maps) | Fatim | all |

## Layout

| Path | What |
|---|---|
| `src/` | All code, one file per owner |
| `data/` | Inputs and prepared grids, see [data/README.md](data/README.md) |
| `data/extra/` | Extra datasets (e.g. `BFA_population_v1_1_gridded.tif`) |
| `docs/` | Proposal sources, QGIS projects in `docs/qgis/` |
| `notebooks/` | Colab / Kaggle notebooks for the GPU runs (T4) |
| `report/` | Deliverables (PDF) |

## How to run

```bash
pip install -e .                              # or: uv sync
python src/prepare.py --grid 1km              # data/prepared/prepared_1km.npz is already in the repo
python src/prepare.py --grid 100m             # needs data/worldpop/bfa_ppp_2020.tif (Drive)
python src/distance_kernels.py                # kernel self tests
python src/distance_kernels.py --grid 1km     # distances + timing table (GPU)
```

## How we work

- One branch per person (`esther`, `rayan`, `cedric`, `fatim`, `ramzi`). Nobody pushes to `main`.
- Every change goes to `main` through a pull request, approved by the reviewer in the table above.
- First milestone: the whole pipeline on the 1 km grid, checked against NumPy, before the 100 m run.

## Data

- Population: WorldPop 2020, DOI 10.5258/SOTON/WP00645, CC BY 4.0.
- Facilities: © OpenStreetMap contributors, ODbL. Overpass snapshot 2026-12-04; 891 in Burkina Faso + 71 within 20 km of the border.
