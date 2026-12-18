# data/

Not in git, except the facilities and `prepared/prepared_1km.npz`. Get the rest from the team Drive or rebuild it:

| Path | What | In git |
|---|---|---|
| `worldpop/bfa_ppp_2020.tif` | WorldPop 2020, 100 m, 149.5 MB | no ([download](https://data.worldpop.org/GIS/Population/Global_2000_2020/2020/BFA/bfa_ppp_2020.tif)) |
| `worldpop/bfa_ppp_2020_1km_Aggregated.tif` | WorldPop 2020, 1 km, 1.6 MB | no ([download](https://data.worldpop.org/GIS/Population/Global_2000_2020_1km/2020/BFA/bfa_ppp_2020_1km_Aggregated.tif)) |
| `facilities/facilities_all_20261204.csv` | 962 OSM facilities (891 in BFA + 71 within 20 km of the border), the kernel input | yes |
| `facilities/cross_border/` | Border (geoBoundaries) and Overpass queries + responses, snapshot 2026-12-04 | yes |
| `prepared/prepared_1km.npz` | 1 km grid ready for the kernels, 6.6 MB | yes |
| `prepared/prepared_100m.npz` | 100 m grid, 656 MB | no: team Drive, or `python src/prepare.py --grid 100m` from the WorldPop raster above |
| `prepared/distances_100m.npy` | nearest-facility distances on the 100 m grid, 131 MB | no, `python src/distance_kernels.py --grid 100m` |
| `boundaries/` | OCHA COD-AB admin boundaries for `src/top_areas.py`, about 75 MB unzipped | no (OCHA COD-AB, Humanitarian Data Exchange), except `bfa_admin1.geojson` (the 17 regions, used for the MCLP maps) |

SHA-256 sums of the files we used are in the main [README](../README.md#data).

Sources: WorldPop, DOI 10.5258/SOTON/WP00645, CC BY 4.0. © OpenStreetMap contributors, ODbL.

### Running the MCLP optimization

From the project root, run the greedy MCLP optimization using:

```bash
# Select 5 new health facilities (CPU)
python src/optimisation.py --k 5

# Select 20 new health facilities (CPU)
python src/optimisation.py --k 20
```

The default backend is CPU.

To use a CUDA-compatible GPU:

```bash
python src/optimisation.py --k 5 --backend gpu
```

GPU execution requires a compatible CUDA environment.
