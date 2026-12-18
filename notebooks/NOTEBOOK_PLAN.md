# Notebook Plan

All notebook markdown, chart titles, axis labels, legends, and printed
messages intended for submission must be written in English.

## 1. `optimisation_mclp.ipynb`

Purpose: run and validate the MCLP optimization.

Suggested sections:

1. **Environment and Imports**
2. **Load Prepared Dataset**
3. **Initial Coverage Calculation**
4. **Candidate Generation and Spatial Reduction**
5. **CPU Greedy Optimization**
6. **GPU Greedy Optimization**
7. **CPU/GPU Correctness Validation**
8. **CPU/GPU Performance Benchmark**
9. **Coverage Progression for K = 0 to 20**
10. **Export Results**

Keep exploratory diagnostics concise and label all units.

## 2. `visualisation_resultats.ipynb`

Purpose: create the final project figures.

Suggested sections:

1. **Load Prepared Data and Optimization Results**
2. **Administrative Boundaries: 17 Regions**
3. **Map of Existing and Proposed Health Facilities**
4. **Population Coverage Map**
5. **Coverage Rate versus Number of New Facilities**
6. **Export Figures and Tables**

Use the current 17-region HDX/OCHA administrative dataset. Do not use the
older 13-region GeoBoundaries layer for the final map.

## Output files

Save final artifacts under `report/`, for example:

- `carte_finale_17_regions_Burkina.png`
- `courbe_couverture_k.png`
- `resultats_optimisation.csv`
- `benchmark_cpu_gpu.csv`
