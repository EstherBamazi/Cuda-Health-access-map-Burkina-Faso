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
| `src/distance_kernels_grid_stride.py` (comparison implementation; capped grid-stride loops) | Esther | Cédric |
| `src/optimisation.py` (placement of new facilities, MCLP greedy on GPU) | Cédric | Fatim |
| `src/histogram.py` (histogram, sum, scan, access curve, maps) | Fatim | Ramzi |
| `D1_health_access/cpu_baselines.py` (NumPy brute force, cKDTree) | Ramzi | Rayan |
| `src/checks.py` (GPU vs CPU checks, `python -m src.checks`): MCLP checks by Cédric; distance and histogram checks and `run_all` by Esther | Ramzi (planned) | Rayan |
| `src/top_areas.py` (top 10 provinces and communes beyond 10 km) | Esther | all |
| `report/` (D2 report) | Esther | all |

The CPU baselines are in `D1_health_access/cpu_baselines.py`; `src/baselines.py` loads them so code in `src/` can import them (`from src.baselines import kdtree_nearest`).

## Layout

| Path | What |
|---|---|
| `src/` | All code, one file per owner |
| `data/` | Inputs and prepared grids, see [data/README.md](data/README.md) |
| `data/extra/` | Extra datasets (e.g. `BFA_population_v1_1_gridded.tif`) |
| `docs/` | Proposal sources, QGIS projects in `docs/qgis/` |
| `notebooks/` | Colab notebooks for the GPU runs: `D2_timing_T4.ipynb` (1 km and 100 m timing and checks on a T4) |
| `report/` | Deliverables: D2 report (`.md`, `.docx`, `.pdf`), the three 100 m figures used in the report, `final_results/` (MCLP tables and maps from Cédric's run, top 10 tables from step 6), `results_100m/` and `results_100m_gpu.txt` (100 m run logs) |

## How to run

In order, from the repository root. Steps 3 to 6 need an NVIDIA GPU (Colab T4 works).

```bash
uv sync --frozen                                    # exact versions from uv.lock; or: pip install -e .
# 1. prepare (skip it: prepared_1km.npz is in the repo; both rasters are on the Drive)
python src/prepare.py --grid 1km                    # needs data/worldpop/bfa_ppp_2020_1km_Aggregated.tif (Drive)
python src/prepare.py --grid 100m                   # needs data/worldpop/bfa_ppp_2020.tif (Drive)
# 2. CPU baselines (NumPy brute force, cKDTree)
python D1_health_access/cpu_baselines.py --prepared data/prepared/prepared_1km.npz
# 3. distances on the GPU: self tests, then distances + timing table
python src/distance_kernels.py
python src/distance_kernels_grid_stride.py --self-test # capped grid-stride implementation; forces thread reuse
python src/distance_kernels.py --grid 1km           # writes data/prepared/distances_1km.npy
# 4. histogram, scan, access curve, accessibility CSV and distance map (writes to report/results/, not committed)
python src/histogram.py --grid 1km --backend gpu
python src/histogram.py --self-test                 # CPU and CUDA checks, including 887 bins
# 5. MCLP greedy, 50 new sites
python -c "from src.optimisation import *; d = load_prepared_data('data/prepared/prepared_1km.npz'); dist, cov = calculate_initial_coverage(d['cell_x'], d['cell_y'], d['fac_x'], d['fac_y']); _, cand = prepare_candidates(dist, d['cell_row'], d['cell_col']); r = greedy_gpu(d['cell_x'], d['cell_y'], d['cell_pop'], cov, d['cell_x'][cand], d['cell_y'][cand], k=50); print(r['coverage_rate'])"
# 6. top 10 provinces and communes beyond 10 km (needs data/boundaries/, see Data)
python src/top_areas.py
# 7. every GPU vs CPU check at once: distances vs cKDTree, histogram vs NumPy, MCLP
python -m src.checks                                # add --grid 100m for the 100 m grid (MCLP skipped)
```

For the 100 m grid, download `prepared_100m.npz` from the Drive into `data/prepared/` (or, without Drive access, download `bfa_ppp_2020.tif` from WorldPop, link in [data/README.md](data/README.md), and run `python src/prepare.py --grid 100m`; check it against the SHA-256 below). Then run `python src/distance_kernels.py --grid 100m`, `python -m src.checks --grid 100m`, and `python src/histogram.py --grid 100m --backend both --bin-width 0.1`. The checks cover the full distance array and the D1-promised non-square CPU-reference crop. The CPU baseline command accepts `--runs 1` for the 100 m grid (brute force takes about 4 minutes). The distance command writes `distances_100m.npy` (131 MB, not in the repo). The histogram needs 888 bins; the GPU histogram supports up to 1,024 (`MAX_BINS`). It also draws `distance_map_100m.png`. The three 100 m figures in the report (`histogram_100m.png`, `accessibility_curve_100m.png`, `distance_map_100m.png`) are copies of this run's output, moved from `report/results/` to `report/`.

The alternate grid-stride kernel can also process a saved grid with `python src/distance_kernels_grid_stride.py --grid 100m --max-blocks 128`; it writes a separate `distances_100m_grid_stride.npy` so it does not overwrite the report's baseline result. Use a small `--max-blocks` value to force more cells through each thread; this is useful for teaching and correctness checks, not necessarily faster than a launch with enough blocks.

## Where each number in the report comes from

| Report | Numbers | Saved output in the repo | Command |
|---|---|---|---|
| Table 2 | GPU vs CPU checks, including the non-square 100 m crop; shares 38.24 / 52.86 / 72.31 % (1 km), 38.23 / 52.88 / 72.34 % (100 m) | `report/logs/checks_100m_rtx4060.log`, `report/benchmark_cpu_gpu_1km.md`, `report/results_100m/` (README and `accessibility_100m.csv`), `report/results_100m_gpu.txt` | `python -m src.checks` (add `--grid 100m`) |
| Table 3 | 1 km, RTX 4060 Laptop | `report/logs/distances_1km_rtx4060.log` (rerun of 2026-12-18: GPU rows identical, CPU rows 4–15 % faster than in the table) | `python src/distance_kernels.py --grid 1km`, `python D1_health_access/cpu_baselines.py --prepared data/prepared/prepared_1km.npz` |
| Tables 4 and 5 | 1 km and 100 m, Tesla T4 | saved cell outputs of `notebooks/D2_timing_T4.ipynb` (cells 5, 6, 10, 11) | run the notebook on Colab |
| Table 6 | histogram end to end, Tesla T4 | `report/benchmark_cpu_gpu_1km.md` | see that file |
| Table 7 | MCLP 362.4 s vs 0.81 s, 446× | `report/logs/mclp_timing_rtx4060.log` | `python src/time_mclp.py` (about 20 minutes, mostly the CPU runs) |
| Tables 8 to 11, Figures 1 to 4 | shares, top 10 areas, coverage with k new sites | `report/final_results/*.csv`, `report/*.png`, `report/final_results/*.png` | steps 4 to 6 above |

The 4.39 ms "with copies" run mentioned under Table 4 was not saved; the report says so and does not use it.

`src/time_mclp.py` times the complete `greedy_cpu` and `greedy_gpu` calls (best of 3), with candidate generation outside both timers. The GPU call includes its host-to-device copies, device allocations, per-iteration gains copies to the CPU for `argmax`, coverage updates, and final result copy. A GPU warm-up call, including JIT compilation, is excluded; `cuda.synchronize()` brackets every timed GPU call. This is an end-to-end algorithm comparison on the same machine, not a kernel-only speed-up.

## Tested environments

`pyproject.toml` pins `numba==0.68.1`, the version the code was tested with (the tiled kernel avoids `min()`, which Numba 0.68 fails to type inside it), and needs Python 3.12 or later (rasterio 1.5.2 does). `uv.lock` fixes every package version; `uv sync --frozen` from it was checked on 2026-12-18 (RTX 4060 Laptop, distance and histogram self-tests pass). Three setups were run:

| Where | Python | Numba | CUDA target | NumPy | Status |
|---|---|---|---|---|---|
| Fresh venv from `uv.lock` (`uv sync --frozen`), RTX 4060 Laptop | 3.13 | 0.68.1 | `numba-cuda` 0.30.4 | 2.4.6 | all self-tests pass |
| Local machine used for the report timings, RTX 4060 Laptop | 3.13 | 0.68.1 | built-in `numba.cuda` | 2.5.3 | all self-tests and runs pass |
| Colab T4, Colab's preinstalled packages (checked 2026-12-18) | 3.13.18 | 0.64.0 | `numba-cuda` 0.28.2 | 2.4.6 | self-tests, 1 km and 100 m runs pass (100 m histogram: 888 bins, matches NumPy) |

Keep `numpy<2.5` with `numba-cuda`: `numba-cuda` 0.30.4 imports `np.row_stack`, which NumPy 2.5 removed.

## How we worked

The plan was one branch per person, every change to `main` through a pull request approved by the reviewer in the table above, and the whole pipeline on the 1 km grid, checked against NumPy, before the 100 m run.

What happened: the 1 km pipeline was checked before the 100 m run, but reviews were mostly done in the team chat, not recorded on GitHub. The pull requests show no formal reviews, and some work was committed directly to `main`.

| Member (GitHub) | Pull requests | Work that reached the repository |
|---|---|---|
| Esther (`EstherBamazi`) | branch `esther` (not yet merged) | repo layout, distance kernels, report, T4 notebook, top 10 areas, timing logs, the distance and histogram parts of `src/checks.py`; merged #6 |
| Rayan (`RayanLoue`) | none (files committed to `main`) | `src/prepare.py`, prepared 1 km grid, facility data |
| Cédric (`Cedric-devlab`) | #7 (open: MCLP notebook, regional boundaries) | `src/optimisation.py`, MCLP checks in `src/checks.py`, `report/final_results/` (committed to `main`) |
| Fatoumata (`fatoumatadiabate2489`, commits as `FatimDbt`) | #1–#5 | `src/histogram.py`, `report/benchmark_cpu_gpu_1km.md`, `report/results_100m/` |
| Ramzi (`Nikara2`) | #6 (commit `c0dfb7a`, recorded as "Your Name" in git) | `D1_health_access/cpu_baselines.py` |

## Data

- Population: WorldPop 2020, DOI 10.5258/SOTON/WP00645, CC BY 4.0.
- Facilities: © OpenStreetMap contributors, ODbL. Overpass snapshot 2026-12-04; 891 in Burkina Faso + 71 within 20 km of the border.
- Administrative boundaries (for `src/top_areas.py`): OCHA COD-AB Burkina Faso, Humanitarian Data Exchange (`bfa_admin_boundaries.geojson.zip`), unzipped into `data/boundaries/`. Not committed (about 75 MB).
- In the repo: `data/prepared/prepared_1km.npz` and `distances_1km.npy`. On the team Drive only (too large for git): the WorldPop rasters `bfa_ppp_2020.tif` and `bfa_ppp_2020_1km_Aggregated.tif`, and `prepared_100m.npz` (656 MB). Check a Drive copy against these SHA-256 sums (`Get-FileHash` in PowerShell, `sha256sum` elsewhere):

| File | Bytes | SHA-256 |
|---|---|---|
| `data/prepared/prepared_100m.npz` | 656,153,980 | `7e99cfa53be417e21b5ab5bd219ed3c60d9772f77f67d9649dfcf580c937dc56` |
| `data/worldpop/bfa_ppp_2020.tif` | 149,495,680 | `88a0fbbfbbfc53060694a36801aedd07fc8a35e1d51c3e5bc11a736bff2d7260` |
| `data/worldpop/bfa_ppp_2020_1km_Aggregated.tif` | 1,558,897 | `1126f07b5f1b12872d4b20e58dcdf2cef27c1453c682ebdd3109804624c10a3b` |
| `data/boundaries/bfa_admin_boundaries.geojson.zip` | 17,865,134 | `89b5d28de4ffd74629d2ae5ca4fcf087bc79e3cae83ea9298d5496c4bbae6754` |

If the Drive is not reachable, `prepared_100m.npz` can be rebuilt from `bfa_ppp_2020.tif` (WorldPop, DOI above) with `python src/prepare.py --grid 100m`.
