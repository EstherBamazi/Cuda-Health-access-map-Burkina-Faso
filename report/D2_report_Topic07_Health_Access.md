# Health-facility access in Burkina Faso, on the GPU

S5 IIAA · GPU Parallel Computing with CUDA · Topic 07 · D2 report

**Team (5):** BAMAZI Yesuwaba Esther, LOUE Rayan, KABORE Cédric, DIABATE Fatoumata, NIKIEMA Ramzi Archad

Code: https://github.com/EstherBamazi/Cuda-Health-access-map-Burkina-Faso

## 1. Introduction

National averages hide local access. In 71 of 189 countries there is less than one doctor per 1,000 people; Niger, next door, has 0.04, Germany 4.5 (World Bank, WHO data, latest year 2015 to 2023). Burkina Faso had 0.148 physicians per 1,000 people in 2022, roughly one doctor for every 6,800 inhabitants. The figure has risen steadily, from 0.044 in 2010 and 0.091 in 2019 (World Bank indicator SH.MED.PHYS.ZS, via Our World in Data). A country average says nothing about who lives 20 km from the nearest health centre. Distance adds to the shortage: our 1 km analysis finds that 10.75 million people, 47.1 % of the population, live more than 10 km (straight line) from the nearest mapped health facility.

This project computes that, cell by cell. For every populated cell of Burkina Faso we compute the straight-line distance to the nearest mapped health facility, then the share of the population living within 5, 10 and 20 km of care. On top of this, we look for the places where k new facilities would bring the most people within 10 km (optimisation step requested by the lecturer).

In rural Burkina Faso most people reach care on foot, by bicycle or by motorbike, and long distances delay treatment of malaria, childbirth complications and child illness.

Why a GPU: at 100 m there are 32.8 million populated cells and 962 facilities, so about 3.2 × 10<sup>10</sup> distances. Every cell is independent of the others.

**Scope.** We measure geographical proximity only. In the framework of Penchansky & Thomas (1981), we model mainly one of the 5 A’s of access: geographical Accessibility. A mapped point does not show Availability (enough staff and services for the people around it), and Affordability, Acceptability and Accommodation need survey and facility-level data that are not in WorldPop or OSM (see section 8).

## 2. Data

| **Data** | **Source** | **Size used** |
|----|----|----|
| Population 2020, 1 km | WorldPop `bfa_ppp_2020_1km_Aggregated.tif`, CC BY 4.0 | 328,699 populated cells, 22,811,078 people |
| Population 2020, 100 m | WorldPop `bfa_ppp_2020.tif`, CC BY 4.0 | 32,804,004 populated cells, 22,832,359 people |
| Health facilities | OpenStreetMap (Overpass snapshot 2026-12-04), ODbL | 962 points: 891 in Burkina Faso + 71 within 20 km of the border |

**Table 1. Data sources**

- Only cells with population \> 0 are kept, and each cell is represented by its centre, without resampling. The population total is unchanged.
- Facilities: `amenity` = hospital, clinic; `healthcare` = hospital, clinic, centre. Polygons become centroids, same-name objects closer than 50 m are merged. Facilities just across the border are kept because people living near the border can use them.
- Cells and facilities are projected to a Transverse Mercator centred on 1.5° W (metres, float32). The country spans UTM zones 30N and 31N; this projection keeps the scale error under about 0.2 %, against 0.4 % for UTM 30N.
- The 1 km grid is used for development and checks, the 100 m grid for the full run.
- The 1 km prepared grid (`data/prepared/prepared_1km.npz`) is in the repository. The large inputs, the two WorldPop rasters and the 100 m prepared grid (`prepared_100m.npz`, 656 MB), are in the team Google Drive folder, not in the repository.

## 3. Method and GPU patterns

### 3.1 Nearest-facility distance (owner: Esther)

`src/distance_kernels.py`, Numba CUDA, one thread per cell.

- **Naive kernel:** each thread loops over all facilities, read from global memory, and keeps the smallest squared distance.
- **Tiled kernel (Tutorial 2):** blocks of 256 threads. Each block loads 256 facilities into shared memory (`cuda.shared.array`), `cuda.syncthreads()`, each thread updates its minimum over the tile, `cuda.syncthreads()` again before the next tile is loaded. All threads help load the tile, even threads with no cell (last block), so the tile is always complete.
- **Min-reduction per thread:** we compare squared distances and take `sqrt` only once at the end, then convert to km.
- **Batching:** the host function takes an optional `batch` size so the 100 m grid can be processed in pieces if it does not fit in GPU memory. For 32.8 M cells, the three float32 arrays (x, y, result) take about 0.4 GB, which fits both GPUs we used. The 100 m run on the T4 needed no batching.

### 3.2 Histogram, sum and scan (owner: Fatoumata)

`src/histogram.py`.

- **Population per distance band (1 km bands on the 1 km grid).** Each block builds its own histogram in shared memory with `cuda.atomic.add`, then adds it to the global histogram. This reduces contention on global memory.
- **Inclusive scan (prefix sum)** over the bands gives the cumulative population, from which:

``` math
\text{Share}_{d} = 100 \times \frac{\sum_{i = 1}^{N}p_{i}\,\mathbf{1}(D_{i} \leq d)}{\sum_{i = 1}^{N}p_{i}}
```

with *p<sub>i</sub>* the population of cell i and *D<sub>i</sub>* its distance to the nearest mapped facility.

- **Limit:** the first CUDA version supported at most 256 bands, so the 100 m histogram (888 bands of 0.1 km) was first computed on the CPU. `MAX_BINS` is now 1,024 (4 KB of shared memory per block); the scan runs in one block with one thread per band, and 1,024 is the most threads a block can have. The GPU histogram now matches NumPy on the 100 m grid as well, with the same shares. The histogram self-test uses synthetic distances up to exactly 88.7 km, which need 887 bands; the real 100 m grid reaches 88.746 km, so it needs 888.

### 3.3 Where to put new facilities: MCLP (owner: Cédric)

`src/optimisation.py`, details in `docs/MCLP_OPTIMIZATION.md`.

- **Problem:** Maximal Covering Location Problem. Choose k sites so that the population within 10 km of a facility (existing or new) is as large as possible.
- **Candidates:** populated 1 km cells more than 10 km from any facility, reduced to one candidate per 10 × 10 cell block (the one nearest the block centre).
- **Greedy:** at each step, compute for every candidate the uncovered population it would bring within 10 km, keep the best, mark those people as covered, repeat.
- **GPU pattern:** candidates × uncovered cells is the same pairwise distance computation as 3.1, followed by a weighted sum per candidate (shared-memory reduction). The argmax over candidates is done on the CPU.
- **Coverage is submodular**, so greedy reaches at least (1 − 1/e) ≈ 63 % of the optimal coverage, for the reduced candidate set.

### 3.4 CPU baselines and checks (owner: Ramzi)

`D1_health_access/cpu_baselines.py`, `src/checks.py`.

- **NumPy brute force:** the same algorithm, vectorised, chunks of 10,000 cells, `min` over facilities. NumPy vs GPU shows what parallelism gives on the same algorithm.
- `scipy.spatial.cKDTree` **(**`workers=-1`**):** the best CPU algorithm. cKDTree vs GPU compares with a smarter algorithm, not only with the same one.

## 4. Correctness checks

| **Check** | **Result** |
|----|----|
| Kernel self-tests: N = 3,001 and M = 517 (not multiples of 256), N = 5 \< block size, M = 1, a facility exactly on a cell gives 0 km, batched vs not batched | Pass (naive and tiled) |
| GPU tiled vs CPU NumPy brute force on the real 1 km grid (Tesla T4) | Pass, max abs difference 1.5 cm |
| GPU tiled vs CPU cKDTree on the real 1 km grid (RTX 4060 Laptop), `np.allclose(rtol=1e-5)` | Pass, max abs difference 7.6 mm |
| NumPy brute force vs cKDTree, real 1 km grid | Pass, max abs difference 7.8 mm |
| GPU histogram and scan vs NumPy, 1 km grid (Tesla T4) | Pass; differences at the 1-person level due to float32 atomics |
| 1 km shares, CPU vs GPU | Identical: 38.24 % / 52.86 % / 72.31 % |
| GPU tiled vs CPU cKDTree on the full 100 m grid, 32.8 M cells (Tesla T4) | Pass, max abs difference 1.5 cm |
| GPU tiled vs CPU NumPy brute force on a non-square 100 m crop, 777 rows × 1,233 columns, 953,281 populated cells (RTX 4060 Laptop, as planned in D1) | Pass, max abs difference 1.9 mm |
| 100 m shares, GPU distances vs Fatoumata’s CPU run | Identical: 38.23 % / 52.88 % / 72.34 % |

**Table 2. Correctness checks**

Float32 precision: projected coordinates stay below 2 × 10<sup>6</sup> m, which keeps about 0.1 m precision, far below the 1 km and 100 m cell sizes.

## 5. Performance

### 5.1 Timing protocol (Lab 2 rules)

Warm-up launch first (this includes the Numba JIT compilation), `cuda.synchronize()` before and after every measure, best of 3. Kernel time is measured without copies; one extra row includes the host ↔ device copies. CPU times are the best of 3.

### 5.2 Distance kernel, 1 km grid (328,699 cells × 962 facilities = 3.16 × 10<sup>8</sup> distances)

**Machine A: NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB** (local, Windows 11, Python 3.13, Numba 0.68.1). CPU: Intel Core i7-14650HX, 24 logical cores (cKDTree uses all of them, `workers=-1`).

| **Method** | **Time (ms)** | **Distances / s** | **Speedup vs NumPy** | **Speedup vs cKDTree** |
|----|---:|---:|---:|---:|
| NumPy brute force (CPU) | 2,707 | 1.17 × 10<sup>8</sup> | 1× | 0.014× |
| cKDTree (CPU) | 38.3 | 8.26 × 10<sup>9</sup> \* | 71× | 1× |
| GPU naive (global memory) | 2.31 | 1.37 × 10<sup>11</sup> | ≈ 1,170× | ≈ 17× |
| GPU tiled (shared memory) | 1.39 | 2.28 × 10<sup>11</sup> | ≈ 1,950× | ≈ 28× |
| GPU tiled, with copies | 4.33 | 7.31 × 10<sup>10</sup> | ≈ 625× | ≈ 9× |

**Table 3. Distance kernel, 1 km grid, Machine A (RTX 4060 Laptop)**

Two more timing runs of the GPU rows gave 2.33–2.38 ms (naive), 1.41–1.43 ms (tiled) and 4.77–5.21 ms (with copies). The kernel times are stable; the copy times vary more on the laptop.

**Machine B: NVIDIA Tesla T4, 16 GB** (Google Colab, notebook `notebooks/D2_timing_T4.ipynb`, copy in the team Drive folder).

| **Method** | **Time (ms)** | **Distances / s** | **Speedup vs NumPy** | **Speedup vs cKDTree** |
|----|---:|---:|---:|---:|
| NumPy brute force (CPU) | 2,530 | 1.25 × 10<sup>8</sup> | 1× | 0.07× |
| cKDTree (CPU) | 178 | 1.78 × 10<sup>9</sup> \* | 14× | 1× |
| GPU naive (global memory) | 3.04 | 1.04 × 10<sup>11</sup> | ≈ 830× | ≈ 59× |
| GPU tiled (shared memory) | 1.84 | 1.72 × 10<sup>11</sup> | ≈ 1,375× | ≈ 97× |
| GPU tiled, with copies | 4.19 | 7.54 × 10<sup>10</sup> | ≈ 604× | ≈ 43× |

**Table 4. Distance kernel, 1 km grid, Machine B (Tesla T4)**

\* cKDTree does not compute every pair; this is the equivalent rate (3.16 × 10<sup>8</sup> pairs / time), given for comparison only.

An earlier run of the same cell gave 4.39 ms for the “with copies” row (≈ 576× vs NumPy, ≈ 41× vs cKDTree) with identical kernel times; copy times vary by a few percent between runs, so we report the run saved in the notebook.

Speedups are computed within one machine only (GPU vs the CPU of the same machine). The two machines have different GPUs and different CPUs, so their milliseconds should not be compared directly.

Distances per second = number of cell–facility pairs (328,699 × 962 = 3.16 × 10<sup>8</sup>) / time.

What the T4 run shows:

- **Shared memory cut the kernel time by about 40 %** (3.04 → 1.84 ms). Each facility is read from global memory once per block instead of once per thread.
- **The copies cost more than the kernel itself.** With copies, the tiled version takes 4.19 ms, so about 2.35 ms go to moving cell coordinates to the GPU and distances back, against 1.84 ms of computation. At this size the transfer, not the arithmetic, is the bottleneck.
- **The GPU beats the best CPU algorithm too.** Brute force on the GPU is about 97× faster than cKDTree (about 43× with copies), even though cKDTree does far fewer distance computations.

The RTX 4060 Laptop shows the same pattern:

- **Shared memory again cuts the kernel time by about 40 %** (2.31 → 1.39 ms).
- **Copies again cost more than the kernel:** about 2.9 ms of transfers against 1.39 ms of computation.
- **The gap with cKDTree is smaller** (about 28× for the kernel, 9× with copies), because cKDTree runs on 24 CPU threads here, while a standard Colab machine usually has 2 vCPUs. The choice of CPU baseline changes the speedup as much as the choice of GPU.

### 5.3 Distance kernel, 100 m grid, the full run (32,804,004 cells × 962 facilities = 3.16 × 10<sup>10</sup> distances)

**Tesla T4, 16 GB** (Google Colab, same notebook). The whole grid fits on the GPU: no batching was needed.

| **Method** | **Time** | **Distances / s** | **Speedup vs NumPy** | **Speedup vs cKDTree** |
|----|---:|---:|---:|---:|
| NumPy brute force (CPU) | 263.0 s | 1.20 × 10<sup>8</sup> | 1× | 0.07× |
| cKDTree (CPU) | 19.45 s | 1.62 × 10<sup>9</sup> \* | 13.5× | 1× |
| GPU naive (global memory) | 220.3 ms | 1.43 × 10<sup>11</sup> | ≈ 1,194× | ≈ 88× |
| GPU tiled (shared memory) | 134.4 ms | 2.35 × 10<sup>11</sup> | ≈ 1,957× | ≈ 145× |
| GPU tiled, with copies | 244.3 ms | 1.29 × 10<sup>11</sup> | ≈ 1,077× | ≈ 80× |

**Table 5. Distance kernel, 100 m grid (Tesla T4)**

\* Equivalent rate, as above. The CPU rows are a **single run** each (`--runs 1`; brute force alone takes more than 4 minutes). The GPU rows follow the protocol of 5.1 (warm-up, best of 3).

What changes from 1 km to 100 m:

- **The copies stop dominating.** On 1 km, the copies (about 2.35 ms) took longer than the kernel (1.84 ms). On 100 m it is the reverse: about 110 ms of copies against 134 ms of kernel. The data to move grows with the number of cells, but the computation grows with cells × facilities.
- **So the bigger the grid, the more the GPU pays off.** Tiled with copies goes from about 43× faster than cKDTree on 1 km to about 80× on 100 m.
- **The GPU is better used.** The tiled kernel reaches 2.35 × 10<sup>11</sup> distances/s on 100 m against 1.72 × 10<sup>11</sup> on 1 km: with 100 times more cells there are enough blocks to keep the whole GPU busy.
- **Shared memory still cuts the kernel time by about 40 %** (220.3 → 134.4 ms).

### 5.4 Histogram and scan, end to end (Tesla T4, Colab, 1 km grid)

Measured by Fatoumata: whole program as a subprocess, including Python start-up, CUDA initialisation, transfers and writing the plots and CSV.

| **Run** | **CPU (s)** | **GPU (s)** |
|--------:|------------:|------------:|
|       1 |       6.015 |      10.233 |
|       2 |       7.637 |       9.647 |
|       3 |       6.040 |       8.418 |
|    Mean |       6.564 |       9.433 |

**Table 6. Histogram and scan, end-to-end times (Tesla T4, 1 km grid)**

At 1 km the histogram has only 328,699 values to sort into fewer than 90 bands. This is too little work to hide the fixed costs of the GPU (CUDA context, JIT, copies), so the GPU program is about 44 % slower end to end. This is not a kernel-only measurement.

### 5.5 MCLP greedy

k = 50 sites on the 1 km grid, 2,925 candidates (one per 10 × 10 km block, out of 234,673 uncovered cells), RTX 4060 Laptop machine:

| **Version** | **Time (s)** | **Coverage within 10 km** |
|----|---:|---:|
| CPU greedy (NumPy) | 362.4 (best of 3) | 61.378 % |
| GPU greedy (CUDA gains + shared-memory reduction, CPU argmax) | 0.81 (best of 3, after warm-up) | 61.378 % |

**Table 7. MCLP greedy, CPU vs GPU (k = 50)**

- The GPU version is about **446× faster** (362.4 s vs 0.81 s) and picks **the same 50 sites in the same order**, with identical gains.
- Both times cover the whole greedy call, from the prepared arrays to the 50 sites. For the GPU this includes copying the cell and candidate arrays to the GPU, allocating the gains array, copying the 2,925 gains back after each of the 50 steps for the argmax on the CPU, and copying the coverage mask back at the end. It excludes JIT compilation (a warm-up run comes first) and the candidate preparation, which both versions share.
- Each step evaluates 2,925 candidates against all 328,699 cells, about 9.6 × 10<sup>8</sup> distance tests per step, which is the same pattern as the distance kernel.
- Both times are the best of 3 runs on the same laptop with nothing else running (CPU: 362.4, 396.4 and 457.8 s; GPU: 0.812 to 0.813 s). Earlier measurements are not used for the speed-up because they mix machines or load: a single CPU run of 481.4 s with other jobs running; Cédric’s best of 3 CPU runs on his own laptop, 368.3 s; and his first run, 230.2 s on another machine (`report/final_results/optimization_summary.csv`). The GPU was not timed on those machines.

## 6. Results: access to care

| **Population within** |     **1 km grid** |    **100 m grid** |
|-----------------------|------------------:|------------------:|
| 5 km                  |  8.72 M (38.24 %) |  8.73 M (38.23 %) |
| 10 km                 | 12.06 M (52.86 %) | 12.07 M (52.88 %) |
| 20 km                 | 16.49 M (72.31 %) | 16.52 M (72.34 %) |
| Maximum distance      |           87.8 km |           88.7 km |

**Table 8. Population within 5, 10 and 20 km of a mapped facility**

- About **one person in two lives more than 10 km** (straight line) from the nearest mapped health facility, and more than one in four lives more than 20 km away.
- The 1 km and 100 m grids give the same shares within 0.03 percentage points. For national shares, the 1 km grid is enough; the 100 m grid matters for the map and for local decisions.

![Figure 1. Distance to the nearest mapped health facility, 100 m grid (km).](distance_map_100m.png)

*Figure 1. Distance to the nearest mapped health facility, 100 m grid (km).*

![Figure 2. Share of the population within d km of a mapped facility, 100 m grid.](accessibility_curve_100m.png)

*Figure 2. Share of the population within d km of a mapped facility, 100 m grid.*

### 6.1 Where the people beyond 10 km live

`src/top_areas.py`. Each 1 km cell centre is placed in its province and commune using the OCHA administrative boundaries (HDX COD-AB, 17 regions, 47 provinces, 351 communes). 4,166 border cells whose centre falls just outside every polygon are given to the nearest one, so all 10.75 M people beyond 10 km are counted.

| **\#** | **Province** | **Region** | **People \> 10 km** | **Population** | **Share \> 10 km** |
|---:|----|----|---:|---:|---:|
| 1 | Houet | Guiriko | 820,040 | 1,609,501 | 50.9 % |
| 2 | Comoé | Tannounyan | 689,128 | 944,216 | 73.0 % |
| 3 | Gnagna | Sirba | 618,003 | 626,011 | 98.7 % |
| 4 | Sandbondtenga | Koulsé | 447,369 | 864,289 | 51.8 % |
| 5 | Kénédougou | Guiriko | 441,555 | 488,206 | 90.4 % |
| 6 | Gourma | Goulmou | 370,119 | 496,852 | 74.5 % |
| 7 | Banwa | Bankui | 361,537 | 372,322 | 97.1 % |
| 8 | Boulgou | Nakambé | 341,251 | 804,896 | 42.4 % |
| 9 | Séno | Liptako | 338,235 | 399,160 | 84.7 % |
| 10 | Tuy | Guiriko | 327,380 | 378,400 | 86.5 % |

**Table 9. Top 10 provinces by people beyond 10 km**

These 10 provinces hold 4.75 M people, 44 % of everyone beyond 10 km.

| **\#** | **Commune** | **Province** | **People \> 10 km** | **Population** | **Share \> 10 km** |
|---:|----|----|---:|---:|---:|
| 1 | Bobo-Dioulasso | Houet | 223,053 | 991,678 | 22.5 % |
| 2 | Sidéradougou | Comoé | 188,714 | 242,912 | 77.7 % |
| 3 | Solenzo | Banwa | 174,626 | 174,626 | 100.0 % |
| 4 | Gorom-Gorom | Oudalan | 172,882 | 178,156 | 97.0 % |
| 5 | Fada N’Gourma | Gourma | 151,808 | 221,423 | 68.6 % |
| 6 | Bilanga | Gnagna | 143,840 | 151,848 | 94.7 % |
| 7 | Karangasso-Vigué | Houet | 133,848 | 143,977 | 93.0 % |
| 8 | Bogandé | Gnagna | 127,534 | 127,534 | 100.0 % |
| 9 | Barsalogho | Sandbondtenga | 127,511 | 128,085 | 99.6 % |
| 10 | Mani | Gnagna | 126,049 | 126,049 | 100.0 % |

**Table 10. Top 10 communes by people beyond 10 km**

**Read with care.** Several of these figures reflect missing OSM data more than real distance. The clearest case is Bobo-Dioulasso, the second city of the country: 223,000 people beyond 10 km in a commune of almost 1 million most likely means facilities missing from OSM, not real distance. Bogandé, Fada N’Gourma and Gorom-Gorom are provincial or regional capitals and have health centres, but OSM has no facility in Bogandé, Solenzo or Gorom-Gorom and only 4 in Fada N’Gourma. Our 962 facilities are OSM points tagged as hospitals, clinics or health centres; most primary health centres (CSPS) are not mapped. In these communes the true share beyond 10 km is lower than shown. The table is better read as “where the facility map is most incomplete or access is worst”, and it is a list of places to check with Ministry of Health data, not a ranking of need.

## 7. Results: new facilities (MCLP)

| **k new facilities** | **Population within 10 km** |
|---------------------:|----------------------------:|
|            0 (today) |                     52.86 % |
|                    5 |                     54.25 % |
|                   10 |                     55.27 % |
|                   20 |                     57.03 % |
|                   50 |                     61.38 % |

**Table 11. Population within 10 km as new facilities are added**

- 50 well-placed new facilities would bring 1.94 M more people within 10 km of a facility (+8.5 percentage points), under the straight-line assumption.
- The first sites bring the most: the first one covers about 75,000 people, and the gain per site keeps falling (submodularity).
- Coordinates of the 50 sites: `report/final_results/selected_health_centres_k50.csv`.

These are candidate locations for a planner to look at, not recommendations: real siting also depends on roads, land, staff and cost.

![Figure 3. Existing facilities (green) and the first 20 proposed sites (red), 10 km circles.](final_results/optimization_map_k20.png)

*Figure 3. Existing facilities (green) and the first 20 proposed sites (red), 10 km circles.*

![Figure 4. Share of the population within 10 km as new facilities are added (k = 0 to 50).](final_results/coverage_curve_k1_k50.png)

*Figure 4. Share of the population within 10 km as new facilities are added (k = 0 to 50).*

## 8. Limits

- **Missing facilities.** OSM is incomplete, and a mapped point does not prove a facility is open, staffed or supplied. Missing facilities make distances too large. Our 962 points are OSM hospitals, clinics and health centres (for the 881 whose tags are in the HOT export of 2 November 2026: 693 amenity=hospital, 179 amenity=clinic, 8 healthcare=centre, 1 doctor’s practice; the other 81 are not in that export: 68 lie across the border, which it covers only partly, and 13 inside Burkina Faso, most of them mapped after that date); most CSPS are not in OSM, and some provincial capitals (Bogandé, Gorom-Gorom) have no mapped facility at all (section 6.1). This is the largest source of error in our results; a facility list from the Ministry of Health (DHIS2 or the national health map) would fix it without changing the code.
- **Straight lines.** Roads, rivers and seasonal flooding make real journeys longer. Straight lines make distances too small. The two biases pull in opposite directions, so our numbers are neither an upper nor a lower bound. Travel time also changes with the season: in the Nouna area of Burkina Faso, Schoeps et al. (2011) measured walking time to the nearest facility separately for the dry and the rainy season and found it linked to child mortality. One straight-line distance cannot show this.
- **1 of the 5 A’s.** We do not measure whether a facility has enough staff, beds and services for the people around it (Availability), whether people can pay (Affordability), whether they trust and choose modern care rather than self-treatment at the pharmacy or traditional medicine (Acceptability), or opening hours and waiting times (Accommodation).
- **MCLP:** greedy is an approximation, and keeping one candidate per 10 × 10 km block may drop the best location. It also treats every facility as equal: a two-step floating catchment area index (2SFCA, Luo & Wang, 2003) would weigh each facility’s capacity (staff, beds) against the population around it.
- **Population grid.** We use one dataset, WorldPop 2020. Hierink et al. (2022) compared six gridded population datasets across sub-Saharan Africa and found that the choice changes coverage estimates, more at subnational than at national level, so our province and commune figures carry this uncertainty too.
- **GPU histogram:** at most 1,024 bands (one scan block); a finer histogram would need a multi-block scan.

Data that could fill some of these gaps: DHS Burkina Faso (EDS 2021) for an asset-based wealth index and reported barriers to care; Meta’s Relative Wealth Index; the Malaria Atlas Project travel-time grids (Weiss et al., 2020), to compare with our straight-line distances.

## 9. Perspective: rivers as barriers (link with Topic 05)

*This section is a perspective, not a result of this project.*

Our main limit is straight-line distance. During the rainy season, a river without a bridge can turn a health centre 5 km away into a much longer trip, or make it unreachable. Topic 05, *Watershed flow accumulation* (T. Traore), computes flow accumulation on a DEM tile of central Burkina Faso; the cells above an accumulation threshold give a map of the streams. After resampling the 30 m stream mask to our grid, it could mark the cells that rivers cut off, and the distance could then be computed around them instead of in a straight line. Topic 02 (rainy-season onset and dry spells) could then tell when in the year these barriers appear, giving a seasonal access map.

The two projects share the same GPU patterns: one value per raster cell, histograms with atomics, reductions in shared memory. The next step for us, a cost distance over terrain with rivers as barriers, is a shortest-path problem (Dijkstra). The depression filling used in Topic 05 (priority-flood with a heap, run on the CPU) is very close to the same algorithm. For the facilities we mapped, a path around an obstacle is never shorter than a straight line, so barriers can only lower our shares, never raise them. We have not measured by how much.

The literature also suggests an order for these extensions. First, a complete facility list, since missing facilities are our largest error (section 8). Second, travel time instead of straight-line distance, with a friction surface of roads, land cover and barriers as in Weiss et al. (2020); Topic 05 covers only a tile of central Burkina Faso, so the river barriers could first be tested on that area. Third, seasonal access with Topic 02, then facility capacity (2SFCA). Each step should be compared with our straight-line baseline rather than assumed to be better: in 12 sub-Saharan countries, Bihin et al. (2022) found that more data-hungry accessibility models did not always match people’s perceived access better than simple ones.

## 10. Conclusion

Our model measures one thing well: the straight-line distance from every populated cell to the nearest mapped facility, fast enough on the GPU to cover the 100 m grid in about a quarter of a second. How close it comes to reality depends on what it leaves out, and several other S5 IIAA topics compute exactly those missing layers on the same kind of raster grid. Topic 05 (watershed flow accumulation) gives the rivers that cut straight-line paths, and Topic 02 (rainy-season onset and dry spells) tells when in the year they cut them, so access would become a seasonal map instead of a single number. Topic 10 (urban growth from night lights) shows where towns have grown since the 2020 WorldPop grid we use. Topic 06 (heatwave detector) could mark the periods when a long walk to care is itself a health risk, and Topic 04 (solar site screening) could check that a site proposed by our MCLP step can be powered, which a health centre needs for light, a vaccine cold chain and a laboratory. Topic 01 (malaria cell screener) points to the other side of access: in our model a mapped point counts as care even if it cannot diagnose malaria. Most of these layers correct a limit of section 8 rather than add a new indicator: rivers and seasons can only lower our access shares, while growth around towns, where most facilities are, would probably raise them. We have not measured any of these effects; together they show how far the same GPU pipeline could go towards a map a health planner could use.

## 11. Work split

Each member owned one part and was named reviewer of another (Table 12). Reviews were mostly done in the team chat, not recorded on GitHub: the pull requests (#1–#7) show no formal reviews, and some work was committed directly to `main`. NIKIEMA Ramzi wrote the CPU baselines (PR #6); the combined GPU vs CPU check script (`src/checks.py`, `python -m src.checks`) was completed by BAMAZI Esther before the deadline.

| **Member** | **Owns** | **Reviews** |
|----|----|----|
| BAMAZI Yesuwaba Esther | Distance kernels (naive, tiled), min-reduction, timing table, report | Data pipeline |
| LOUE Rayan | Data: WorldPop, OSM download and cleaning, projection | CPU baselines |
| KABORE Cédric | Optimisation: MCLP greedy on GPU | Distance kernels |
| DIABATE Fatoumata | Histogram, sum, scan; access curve, maps | Optimisation |
| NIKIEMA Ramzi Archad | CPU baselines (NumPy, cKDTree), GPU checks | Histogram |

**Table 12. Work split**

## Sources

- WorldPop (2020). *Burkina Faso population grids, 2020*. DOI 10.5258/SOTON/WP00645. CC BY 4.0.
- OpenStreetMap contributors (2026). *OpenStreetMap data*, Overpass API snapshot 2026-12-04. ODbL.
- World Bank (2026). Physicians (per 1,000 people), SH.MED.PHYS.ZS. *World Development Indicators* (WHO Global Health Workforce Statistics), retrieved via Our World in Data.
- OCHA (2026). *Burkina Faso Subnational Administrative Boundaries (COD-AB)*. Humanitarian Data Exchange, downloaded 2026-12-18.
- Penchansky R., Thomas J. W. (1981). The concept of access. *Medical Care*, 19(2), 127–140.
- Weiss D. J. et al. (2020). Global maps of travel time to healthcare facilities. *Nature Medicine*, 26, 1835–1838.
- Church R., ReVelle C. (1974). The maximal covering location problem. *Papers of the Regional Science Association*, 32, 101–118.
- Luo W., Wang F. (2003). Measures of spatial accessibility to health care in a GIS environment: synthesis and a case study in the Chicago region. *Environment and Planning B*, 30(6), 865–884.
- Schoeps A., Gabrysch S., Niamba L., Sié A., Becher H. (2011). The effect of distance to health-care facilities on childhood mortality in rural Burkina Faso. *American Journal of Epidemiology*, 173(5), 492–498.
- Hierink F. et al. (2022). Differences between gridded population data impact measures of geographic access to healthcare in sub-Saharan Africa. *Communications Medicine*, 2, 117.
- Bihin J., De Longueville F., Linard C. (2022). Spatial accessibility to health facilities in Sub-Saharan Africa: comparing existing models with survey-based perceived accessibility. *International Journal of Health Geographics*, 21, 18.
- Traore T. (2026). *Watershed flow accumulation*. S5 IIAA project, Topic 05 (perspective, section 9).
- S5 IIAA (2026). Topics 01, 02, 04, 06 and 10, student projects (perspective, sections 9 and 10).
