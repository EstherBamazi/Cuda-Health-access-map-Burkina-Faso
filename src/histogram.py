"""Population-weighted distance histogram and health-access indicators.

Owner: Fatim | Reviewer: Ramzi

Inputs
------
- data/prepared/prepared_<grid>.npz: cell_pop, cell_x, cell_y
- data/prepared/distances_<grid>.npy: nearest-facility distance in km, same cell order

This module provides:
- a NumPy reference implementation for validation;
- a CUDA shared-memory weighted histogram;
- an inclusive CUDA prefix scan over histogram bins;
- population shares within 5, 10 and 20 km;
- reproducible CSV and PNG outputs.

Run from the repository root:
    python src/histogram.py --grid 1km --backend cpu
    python src/histogram.py --grid 1km --backend gpu
    python src/histogram.py --grid 1km --backend both
    python src/histogram.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

BLOCK_SIZE = 256
# 1,024 bins = 4 KB of float32 shared memory per block (limit 48 KB), and the
# single-block scan needs one thread per bin: 1,024 is the maximum number of
# threads per block on every CUDA GPU we use (T4, RTX 4060). Going further
# would need a multi-block scan. The 100 m run uses 888 bins of 0.1 km.
MAX_BINS = 1024
DEFAULT_THRESHOLDS_KM = (5.0, 10.0, 20.0)


def _validate_inputs(distances_km, population):
    """Return validated, contiguous float32 arrays."""
    distances = np.asarray(distances_km, dtype=np.float32).reshape(-1)
    pop = np.asarray(population, dtype=np.float32).reshape(-1)
    if distances.size == 0:
        raise ValueError("The distance array is empty.")
    if distances.size != pop.size:
        raise ValueError(
            f"Distances and population must have the same length "
            f"({distances.size} != {pop.size})."
        )
    if not np.all(np.isfinite(distances)):
        raise ValueError("Distances contain NaN or infinite values.")
    if not np.all(np.isfinite(pop)):
        raise ValueError("Population contains NaN or infinite values.")
    if np.any(distances < 0):
        raise ValueError("Distances cannot be negative.")
    if np.any(pop < 0):
        raise ValueError("Population weights cannot be negative.")
    if float(pop.sum(dtype=np.float64)) <= 0:
        raise ValueError("Total population must be strictly positive.")
    return np.ascontiguousarray(distances), np.ascontiguousarray(pop)


def make_bin_edges(distances_km, bin_width_km=1.0):
    """Create 0-based, fixed-width bins that include the largest distance."""
    if not np.isfinite(bin_width_km) or bin_width_km <= 0:
        raise ValueError("bin_width_km must be a positive finite number.")
    maximum = float(np.max(distances_km))
    n_bins = max(1, int(math.ceil(maximum / bin_width_km)))
    # A small extra bin avoids dropping a value due to float rounding at the edge.
    if maximum >= n_bins * bin_width_km:
        n_bins += 1
    return np.arange(n_bins + 1, dtype=np.float64) * bin_width_km


def weighted_histogram_numpy(distances_km, population, bin_width_km=1.0):
    """Reference weighted histogram; returns (edges_km, population_per_bin)."""
    distances, pop = _validate_inputs(distances_km, population)
    edges = make_bin_edges(distances, bin_width_km)
    hist, _ = np.histogram(
        distances.astype(np.float64),
        bins=edges,
        weights=pop.astype(np.float64),
    )
    return edges, hist.astype(np.float64)


def inclusive_scan_numpy(values):
    """Inclusive prefix sum used as the CPU reference for the CUDA scan."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    return np.cumsum(values, dtype=np.float64)


def population_shares(distances_km, population, thresholds_km=DEFAULT_THRESHOLDS_KM):
    """Exact population shares at requested distance thresholds."""
    distances, pop = _validate_inputs(distances_km, population)
    total = float(pop.sum(dtype=np.float64))
    results = {}
    for threshold in thresholds_km:
        threshold = float(threshold)
        if threshold < 0 or not np.isfinite(threshold):
            raise ValueError("Thresholds must be non-negative and finite.")
        covered = float(pop[distances <= threshold].sum(dtype=np.float64))
        results[threshold] = {
            "population": covered,
            "percentage": 100.0 * covered / total,
        }
    return results


def accessibility_curve(edges_km, cumulative_population, total_population):
    """Return x/y values for the cumulative accessibility curve."""
    edges = np.asarray(edges_km, dtype=np.float64)
    cumulative = np.asarray(cumulative_population, dtype=np.float64)
    if edges.size != cumulative.size + 1:
        raise ValueError("There must be exactly one more edge than histogram bins.")
    if total_population <= 0:
        raise ValueError("total_population must be positive.")
    return edges[1:], 100.0 * cumulative / float(total_population)


def _cuda_available():
    try:
        from numba import cuda
        return bool(cuda.is_available())
    except Exception:
        return False


def weighted_histogram_cuda(distances_km, population, bin_width_km=1.0):
    """GPU weighted histogram using one shared histogram per CUDA block.

    The block-local histograms reduce global atomic contention. The result is
    float32 because CUDA shared-memory atomic additions are performed in float32.
    """
    from numba import cuda, float32, float64

    distances, pop = _validate_inputs(distances_km, population)
    edges = make_bin_edges(distances, bin_width_km)
    n_bins = len(edges) - 1
    if n_bins > MAX_BINS:
        raise ValueError(
            f"The distance range needs {n_bins} bins; this implementation "
            f"supports at most {MAX_BINS}. Increase MAX_BINS and shared memory."
        )
    if not cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Run the GPU version on a CUDA-enabled "
            "machine (for example, the team's Kaggle T4 runtime)."
        )

    @cuda.jit
    def _histogram_kernel(d_dist, d_pop, d_hist, bins, width, count):
        local_hist = cuda.shared.array(shape=MAX_BINS, dtype=float32)
        tid = cuda.threadIdx.x

        # Every thread participates in initialization and synchronization.
        for b in range(tid, bins, cuda.blockDim.x):
            local_hist[b] = 0.0
        cuda.syncthreads()

        i = cuda.grid(1)
        if i < count:
            distance = float64(d_dist[i])
            bin_id = int(distance / width)
            if bin_id >= bins:
                bin_id = bins - 1
            # Same bin as np.histogram with float64 edges k * width: the
            # division can land one bin off for distances on an edge
            # (142 of 32.8 M cells with 0.1 km bins on the 100 m grid).
            if bin_id > 0 and distance < bin_id * width:
                bin_id -= 1
            elif bin_id < bins - 1 and distance >= (bin_id + 1) * width:
                bin_id += 1
            cuda.atomic.add(local_hist, bin_id, d_pop[i])
        cuda.syncthreads()

        for b in range(tid, bins, cuda.blockDim.x):
            cuda.atomic.add(d_hist, b, local_hist[b])

    @cuda.jit
    def _inclusive_scan_kernel(source, destination, bins):
        a = cuda.shared.array(shape=MAX_BINS, dtype=float32)
        b = cuda.shared.array(shape=MAX_BINS, dtype=float32)
        tid = cuda.threadIdx.x

        if tid < bins:
            a[tid] = source[tid]
        cuda.syncthreads()

        use_a = True
        offset = 1
        while offset < bins:
            if use_a:
                if tid < bins:
                    value = a[tid]
                    if tid >= offset:
                        value += a[tid - offset]
                    b[tid] = value
            else:
                if tid < bins:
                    value = b[tid]
                    if tid >= offset:
                        value += b[tid - offset]
                    a[tid] = value
            cuda.syncthreads()
            use_a = not use_a
            offset *= 2

        if tid < bins:
            destination[tid] = a[tid] if use_a else b[tid]

    d_dist = cuda.to_device(distances)
    d_pop = cuda.to_device(pop)
    d_hist = cuda.to_device(np.zeros(n_bins, dtype=np.float32))
    blocks = (distances.size + BLOCK_SIZE - 1) // BLOCK_SIZE
    _histogram_kernel[blocks, BLOCK_SIZE](
        d_dist, d_pop, d_hist, n_bins, np.float64(bin_width_km), distances.size
    )
    cuda.synchronize()
    return edges, d_hist.copy_to_host().astype(np.float64)


def inclusive_scan_cuda(values):
    """Inclusive prefix sum on the GPU for up to MAX_BINS values."""
    from numba import cuda

    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if values.size == 0:
        return values.astype(np.float64)
    if values.size > MAX_BINS:
        raise ValueError(f"CUDA scan supports at most {MAX_BINS} values.")
    if not cuda.is_available():
        raise RuntimeError("CUDA is not available for the prefix-sum operation.")

    @cuda.jit
    def _scan_kernel(source, destination, count):
        a = cuda.shared.array(shape=MAX_BINS, dtype=np.float32)
        b = cuda.shared.array(shape=MAX_BINS, dtype=np.float32)
        tid = cuda.threadIdx.x
        if tid < count:
            a[tid] = source[tid]
        cuda.syncthreads()

        use_a = True
        offset = 1
        while offset < count:
            if use_a:
                if tid < count:
                    value = a[tid]
                    if tid >= offset:
                        value += a[tid - offset]
                    b[tid] = value
            else:
                if tid < count:
                    value = b[tid]
                    if tid >= offset:
                        value += b[tid - offset]
                    a[tid] = value
            cuda.syncthreads()
            use_a = not use_a
            offset *= 2

        if tid < count:
            destination[tid] = a[tid] if use_a else b[tid]

    d_values = cuda.to_device(values)
    d_result = cuda.device_array(values.size, dtype=np.float32)
    # One thread per value, rounded up to a whole warp (at most MAX_BINS = 1024).
    threads = ((values.size + 31) // 32) * 32
    _scan_kernel[1, threads](d_values, d_result, values.size)
    cuda.synchronize()
    return d_result.copy_to_host().astype(np.float64)


def _save_csv(path, edges, histogram, cumulative):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["distance_from_km", "distance_to_km", "population_in_band",
             "cumulative_population", "cumulative_percentage"]
        )
        total = float(cumulative[-1]) if len(cumulative) else 0.0
        for i, value in enumerate(histogram):
            percentage = 100.0 * cumulative[i] / total if total else 0.0
            writer.writerow(
                [float(edges[i]), float(edges[i + 1]), float(value),
                 float(cumulative[i]), float(percentage)]
            )


def _save_plots(output_dir, grid, edges, histogram, cumulative,
                total_population, cell_x=None, cell_y=None, distances=None,
                raster=None):
    """Save the histogram, the accessibility curve and the distance map.

    raster = (cell_row, cell_col, grid_shape, grid_transform) from the prepared
    .npz draws the map as an image on the WorldPop grid (lon/lat, EPSG:4326);
    without it the map falls back to a scatter of cell centres.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    x, y = accessibility_curve(edges, cumulative, total_population)
    label = grid.replace("km", " km").replace("100m", "100 m")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(edges[:-1], histogram, width=np.diff(edges), align="edge",
           edgecolor="black", linewidth=0.35)
    ax.set(title=f"Population by distance band — {label} grid",
           xlabel="Distance to nearest health facility (km)",
           ylabel="Population")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / f"histogram_{grid}.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, y, linewidth=2, label="Cumulative population")
    ax.set(title=f"Health-facility accessibility — {label} grid",
           xlabel="Maximum distance to nearest facility (km)",
           ylabel="Population within distance (%)",
           xlim=(0, float(edges[-1])), ylim=(0, 100))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"accessibility_curve_{grid}.png", dpi=180)
    plt.close(fig)

    if raster is not None and distances is not None:
        rows, cols, shape, t = raster
        image = np.full((int(shape[0]), int(shape[1])), np.nan, dtype=np.float32)
        image[rows, cols] = distances
        extent = (t[2], t[2] + shape[1] * t[0], t[5] + shape[0] * t[4], t[5])
        vmax = 10.0 * math.ceil(float(np.max(distances)) / 10.0)
        fig, ax = plt.subplots(figsize=(11, 7.5))
        im = ax.imshow(image, extent=extent, cmap="viridis", vmin=0, vmax=vmax,
                       interpolation="nearest")
        fig.colorbar(im, ax=ax, shrink=0.8,
                     label="Distance to nearest mapped health facility (km)")
        ax.set(title=f"Distance to the nearest mapped health facility — {label} grid",
               xlabel="Longitude (°)", ylabel="Latitude (°)")
        fig.tight_layout()
        fig.savefig(output_dir / f"distance_map_{grid}.png", dpi=220)
        plt.close(fig)
    elif cell_x is not None and cell_y is not None and distances is not None:
        fig, ax = plt.subplots(figsize=(8, 8))
        points = ax.scatter(cell_x, cell_y, c=distances, s=1,
                            cmap="viridis", rasterized=True)
        fig.colorbar(points, ax=ax, label="Distance to nearest facility (km)")
        ax.set(title=f"Nearest-facility distance map — {grid}",
               xlabel="Projected easting (m)", ylabel="Projected northing (m)",
               aspect="equal")
        ax.grid(alpha=0.15)
        fig.tight_layout()
        fig.savefig(output_dir / f"distance_map_{grid}.png", dpi=220)
        plt.close(fig)


def run(grid="1km", backend="both", bin_width_km=1.0, root=None,
        distances_path=None, output_dir=None, prepared_path=None,
        make_map=True):
    """Run histogram/scan, report threshold shares, and save deliverables."""
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    prepared_path = Path(prepared_path) if prepared_path else (
        root / "data" / "prepared" / f"prepared_{grid}.npz"
    )
    distance_file = Path(distances_path) if distances_path else (
        root / "data" / "prepared" / f"distances_{grid}.npy"
    )
    output_dir = Path(output_dir) if output_dir else root / "report" / "results"

    if not prepared_path.exists():
        raise FileNotFoundError(f"Prepared data not found: {prepared_path}")
    if not distance_file.exists():
        raise FileNotFoundError(
            f"Distance results not found: {distance_file}. "
            f"Run src/distance_kernels.py --grid {grid} on a CUDA GPU first."
        )

    with np.load(prepared_path) as data:
        population = np.asarray(data["cell_pop"], dtype=np.float32)
        cell_x = np.asarray(data["cell_x"], dtype=np.float32) if "cell_x" in data else None
        cell_y = np.asarray(data["cell_y"], dtype=np.float32) if "cell_y" in data else None
        raster = None
        if make_map and all(k in data for k in
                            ("cell_row", "cell_col", "grid_shape", "grid_transform")):
            raster = (data["cell_row"], data["cell_col"],
                      data["grid_shape"], data["grid_transform"])
    distances = np.load(distance_file, mmap_mode="r")
    distances, population = _validate_inputs(distances, population)

    edges, hist_cpu = weighted_histogram_numpy(distances, population, bin_width_km)
    cumulative_cpu = inclusive_scan_numpy(hist_cpu)
    total = float(population.sum(dtype=np.float64))
    exact_shares = population_shares(distances, population)

    if backend in ("gpu", "both"):
        edges_gpu, hist_gpu = weighted_histogram_cuda(
            distances, population, bin_width_km
        )
        cumulative_gpu = inclusive_scan_cuda(hist_gpu)
        if not np.allclose(hist_gpu, hist_cpu, rtol=2e-4, atol=1e-2):
            raise AssertionError("GPU histogram does not match the NumPy reference.")
        if not np.allclose(cumulative_gpu, cumulative_cpu, rtol=2e-4, atol=1e-2):
            raise AssertionError("GPU prefix scan does not match the NumPy reference.")
        edges, histogram, cumulative = edges_gpu, hist_gpu, cumulative_gpu
        print("GPU histogram and prefix scan: PASS (compared with NumPy)")
    else:
        histogram, cumulative = hist_cpu, cumulative_cpu
        print("CPU histogram and prefix scan: completed")

    _save_csv(output_dir / f"accessibility_{grid}.csv",
              edges, histogram, cumulative)
    _save_plots(output_dir, grid, edges, histogram, cumulative,
                total, cell_x if make_map else None,
                cell_y if make_map else None,
                distances if make_map else None, raster=raster)

    print(f"Grid: {grid}")
    print(f"Populated cells: {len(population):,}")
    print(f"Total population: {total:,.2f}")
    print(f"Maximum distance: {float(np.max(distances)):.3f} km")
    print("Population access (exact distance comparisons):")
    for threshold, values in exact_shares.items():
        print(f"  <= {threshold:g} km: {values['population']:,.2f} "
              f"({values['percentage']:.2f}%)")
    print(f"Outputs written to: {output_dir}")
    return {
        "edges_km": edges,
        "histogram": histogram,
        "cumulative_population": cumulative,
        "total_population": total,
        "shares": exact_shares,
        "output_dir": output_dir,
    }


def self_test():
    """Small deterministic CPU checks; CUDA checks run when CUDA is available."""
    distances = np.array([0.2, 0.9, 1.0, 1.8, 4.9, 5.0, 9.9, 10.0, 20.0],
                         dtype=np.float32)
    population = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.float32)
    edges, hist = weighted_histogram_numpy(distances, population)
    cumulative = inclusive_scan_numpy(hist)
    assert np.isclose(hist.sum(), population.sum())
    assert np.all(np.diff(cumulative) >= 0)
    assert np.isclose(cumulative[-1], population.sum())
    shares = population_shares(distances, population)
    assert np.isclose(shares[5.0]["population"], 21.0)
    assert np.isclose(shares[10.0]["population"], 36.0)
    assert np.isclose(shares[20.0]["population"], 45.0)
    print("NumPy histogram, inclusive scan and access thresholds: PASS")

    # The CPU reference must also handle the 100 m workload: 0.1 km bins up
    # to 88.7 km, more than the 256 bins of the first GPU version.
    dense_distances = np.linspace(0.0, 88.7, 1000, dtype=np.float32)
    dense_population = np.ones(dense_distances.size, dtype=np.float32)
    dense_edges, dense_hist = weighted_histogram_numpy(
        dense_distances, dense_population, bin_width_km=0.1
    )
    assert len(dense_hist) > 256
    assert np.isclose(dense_hist.sum(), dense_population.sum())
    dense_scan = inclusive_scan_numpy(dense_hist)
    assert np.isclose(dense_scan[-1], dense_population.sum())
    print(f"CPU histogram and scan with {len(dense_hist)} bins (100 m mode): PASS")

    if _cuda_available():
        edges_gpu, hist_gpu = weighted_histogram_cuda(distances, population)
        scan_gpu = inclusive_scan_cuda(hist_gpu)
        assert np.allclose(hist_gpu, hist, rtol=2e-4, atol=1e-2)
        assert np.allclose(scan_gpu, cumulative, rtol=2e-4, atol=1e-2)
        print("CUDA histogram and inclusive scan: PASS")

        # 100 m mode on the GPU: up to MAX_BINS bins, one scan thread per bin.
        _, dense_gpu = weighted_histogram_cuda(
            dense_distances, dense_population, bin_width_km=0.1
        )
        assert np.allclose(dense_gpu, dense_hist, rtol=2e-4, atol=1e-2)
        assert np.allclose(inclusive_scan_cuda(dense_gpu), dense_scan,
                           rtol=2e-4, atol=1e-2)
        print(f"CUDA histogram and scan with {len(dense_hist)} bins: PASS")

        # High-contention atomic case: every input contributes to one bin.
        collision_distances = np.full(100_000, 5.25, dtype=np.float32)
        collision_population = np.ones(collision_distances.size, dtype=np.float32)
        _, collision_hist = weighted_histogram_cuda(
            collision_distances, collision_population, bin_width_km=1.0
        )
        assert collision_hist[5] == collision_population.size
        assert float(collision_hist.sum()) == collision_population.size
        print("CUDA high-contention shared histogram (100,000 updates to one bin): PASS")

        # Exercise the one-block scan at one value and around warp/block edges,
        # including a non-power-of-two count and the maximum supported length.
        for scan_size in (1, 31, 32, 33, 255, 256, 257, MAX_BINS):
            scan_input = np.ones(scan_size, dtype=np.float32)
            scan_result = inclusive_scan_cuda(scan_input)
            assert np.array_equal(scan_result, np.arange(1, scan_size + 1,
                                                         dtype=np.float64))
        print("CUDA scan lengths 1/31/32/33/255/256/257/1024: PASS")

        # Distances exactly on a 0.1 km edge go to the same bin as np.histogram.
        on_edges = (np.arange(1, 888, dtype=np.float64) * 0.1).astype(np.float32)
        weights = np.ones(on_edges.size, dtype=np.float32)
        _, ref_edges = weighted_histogram_numpy(on_edges, weights, 0.1)
        _, gpu_edges = weighted_histogram_cuda(on_edges, weights, 0.1)
        assert np.array_equal(gpu_edges, ref_edges)
        print("CUDA bin assignment on bin edges matches np.histogram: PASS")

        # More bins than MAX_BINS must still be refused, not silently wrong.
        try:
            weighted_histogram_cuda(np.array([0.0, 120.0], np.float32),
                                    np.ones(2, np.float32), 0.1)
        except ValueError:
            print(f"More than {MAX_BINS} bins refused: PASS")
        else:
            raise AssertionError("weighted_histogram_cuda accepted too many bins")
    else:
        print("CUDA tests skipped: no CUDA device/runtime detected.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", choices=("1km", "100m"), default="1km")
    parser.add_argument("--backend", choices=("cpu", "gpu", "both"), default="both")
    parser.add_argument("--bin-width", type=float, default=1.0,
                        help="Histogram bin width in kilometres (default: 1).")
    parser.add_argument("--distances", type=Path, default=None,
                        help="Optional .npy file containing distances in km.")
    parser.add_argument("--prepared", type=Path, default=None,
                        help="Optional prepared .npz file (useful for large grids stored outside the repo).")
    parser.add_argument("--no-map", action="store_true",
                        help="Skip the scatter-map plot; still write histogram, curve and CSV.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
    else:
        run(grid=args.grid, backend=args.backend, bin_width_km=args.bin_width,
            distances_path=args.distances, output_dir=args.output_dir,
            prepared_path=args.prepared, make_map=not args.no_map)


if __name__ == "__main__":
    main()
