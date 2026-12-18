# 100 m grid results

This page gives the results of the CPU analysis run on the Burkina Faso 100 m grid data.

## Distance map

- PNG preview: [distance_map_100m.png](../distance_map_100m.png) (in the repository; English version made with `src/histogram.py`, see below).
- Full GeoTIFF: [view / download on Google Drive](https://drive.google.com/file/d/1b867E5n1SJOMQp1TcNuw1KheDfDPk6U5/view?usp=sharing).

The GeoTIFF keeps the distances in kilometres and the geographic metadata:
- Size: 9,509 columns × 6,818 rows.
- CRS: EPSG:4326.
- NoData value: -9999.
- Type: Float32, DEFLATE compression.

## Data and map checks

- 32,804,004 cells and 32,804,004 distances, in the same order.
- Coordinates and distances are finite: no NaN values.
- Row and column indices are inside the grid.
- The distances were put back into the raster with `cell_row` and `cell_col` from `prepared_100m.npz`.
- Smallest distance: 0.002127 km.
- Largest distance: 88.74585 km.

## Population-weighted indicators

| Indicator | Population | Share |
|---|---:|---:|
| Within 5 km | 8,728,861.23 | 38.23% |
| Within 10 km | 12,073,324.82 | 52.88% |
| Within 20 km | 16,516,253.80 | 72.34% |

Total population used: 22,832,358.65.

## Reproducing the 100 m analysis

The CPU analysis ran successfully in Google Colab on the real data, with 0.1 km bins. To reproduce it, use the paths of your own copies of the data files:

```bash
python src/histogram.py --grid 100m --backend cpu --bin-width 0.1 \
  --prepared /path/to/prepared_100m.npz \
  --distances /path/to/distances_100m.npy \
  --output-dir /path/to/results_100m --no-map
```

The `--prepared`, `--distances`, `--output-dir` and `--no-map` options are available in `src/histogram.py`. `--no-map` skips the distance map.

Results of the real run:
- CPU histogram and cumulative sum: completed.
- Number of cells: 32,804,004.
- Total population: 22,832,358.65.
- Largest distance: 88.746 km.
- Population within 5 km: 38.23%.
- Population within 10 km: 52.88%.
- Population within 20 km: 72.34%.

The run writes three files. All three are in the repository:
- [`accessibility_100m.csv`](accessibility_100m.csv), in this folder: population per 0.1 km band and the cumulative share, 888 bands (regenerated on 2026-12-18 with `--backend both`, same shares as above);
- [`histogram_100m.png`](../histogram_100m.png) and [`accessibility_curve_100m.png`](../accessibility_curve_100m.png), in `report/`, used in the D2 report.

A first copy of these files was also kept in the Google Drive folder `resultats_100m_repro`.

## GPU histogram at 100 m (update)

The first CUDA version of the histogram and scan was limited to 256 bins, so the CPU path was the validated one at 100 m (888 bins of 0.1 km). `MAX_BINS` is now 1,024 and the scan runs one thread per bin, so the GPU path also runs at 100 m:

```bash
python src/histogram.py --grid 100m --backend both --bin-width 0.1
```

On the RTX 4060 Laptop this prints `GPU histogram and prefix scan: PASS (compared with NumPy)` with the same shares as above (38.23 / 52.88 / 72.34%). Without `--no-map` it also writes `distance_map_100m.png` as an image on the WorldPop grid (longitude/latitude); the copy in `report/` was made this way.

The full GeoTIFF is kept on Google Drive so that a large file is not added to the Git repository.
