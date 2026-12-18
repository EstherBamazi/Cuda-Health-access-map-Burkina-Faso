"""D2 Topic 07 - CPU baselines and verification for nearest health-facility distance.

Provides:
- brute-force nearest distance (NumPy, chunked broadcasting)
- cKDTree nearest distance (SciPy)
- timing helper (best of N runs)
- verification helper (np.allclose)

Coordinates are expected in projected metres (float32), as produced by prepare.py.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def brute_force_nearest(
    cell_x: np.ndarray,
    cell_y: np.ndarray,
    fac_x: np.ndarray,
    fac_y: np.ndarray,
    chunk_size: int = 10_000,
) -> np.ndarray:
    """Return nearest-facility distance (m) for each cell, brute force.

    Cells are processed in chunks to bound memory. For each chunk:
    squared distances to all facilities are computed by broadcasting,
    then min over facilities, then sqrt.
    """
    cell_x = np.asarray(cell_x)
    cell_y = np.asarray(cell_y)
    fac_x = np.asarray(fac_x)
    fac_y = np.asarray(fac_y)
    if cell_x.shape != cell_y.shape:
        raise ValueError("cell_x and cell_y must have the same shape")
    if fac_x.shape != fac_y.shape:
        raise ValueError("fac_x and fac_y must have the same shape")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    n = cell_x.shape[0]
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        dx = cell_x[start:end, None] - fac_x[None, :]
        dy = cell_y[start:end, None] - fac_y[None, :]
        dist2 = dx * dx + dy * dy
        out[start:end] = np.sqrt(dist2.min(axis=1)).astype(np.float32)
    return out


def kdtree_nearest(
    cell_x: np.ndarray,
    cell_y: np.ndarray,
    fac_x: np.ndarray,
    fac_y: np.ndarray,
) -> np.ndarray:
    """Return nearest-facility distance (m) for each cell using scipy.cKDTree."""
    from scipy.spatial import cKDTree

    cell_points = np.column_stack((np.asarray(cell_x), np.asarray(cell_y)))
    fac_points = np.column_stack((np.asarray(fac_x), np.asarray(fac_y)))
    tree = cKDTree(fac_points)
    dist, _ = tree.query(cell_points, k=1, workers=-1)
    return np.asarray(dist, dtype=np.float32)


def best_time_seconds(fn, runs: int = 3) -> tuple[float, object]:
    """Run fn() `runs` times and return (best_seconds, last_result)."""
    if runs <= 0:
        raise ValueError("runs must be positive")
    best = float("inf")
    result = None
    for _ in range(runs):
        start = time.perf_counter()
        result = fn()
        elapsed = time.perf_counter() - start
        if elapsed < best:
            best = elapsed
    return best, result


def verify_nearest(gpu_dist: np.ndarray, cpu_dist: np.ndarray, rtol: float = 1e-5) -> bool:
    """Check GPU distances against CPU reference."""
    return bool(np.allclose(gpu_dist, cpu_dist, rtol=rtol))


def population_within_km(
    distances_m: np.ndarray,
    population: np.ndarray,
    thresholds_km: tuple[float, ...] = (5.0, 10.0, 20.0),
) -> dict[float, float]:
    """Return percent of total population within each distance threshold."""
    distances_m = np.asarray(distances_m)
    population = np.asarray(population)
    total = float(population.sum())
    if total <= 0:
        raise ValueError("total population must be positive")
    return {
        km: float(population[distances_m <= km * 1000.0].sum() / total * 100.0)
        for km in thresholds_km
    }


def load_prepared(npz_path: Path) -> dict[str, np.ndarray]:
    """Load prepared .npz produced by prepare.py."""
    data = np.load(npz_path, allow_pickle=False)
    return {key: data[key] for key in data.files}


def run_random_smoke_test(
    n_cells: int = 10_000,
    n_facilities: int = 500,
    seed: int = 42,
    chunk_size: int = 10_000,
    runs: int = 3,
) -> None:
    """Run both baselines on random float32 points and compare results."""
    rng = np.random.default_rng(seed)
    # Fake projected coordinates (metres) in a plausible Burkina-sized range.
    cell_x = rng.uniform(200_000, 1_300_000, size=n_cells).astype(np.float32)
    cell_y = rng.uniform(1_000_000, 1_700_000, size=n_cells).astype(np.float32)
    fac_x = rng.uniform(200_000, 1_300_000, size=n_facilities).astype(np.float32)
    fac_y = rng.uniform(1_000_000, 1_700_000, size=n_facilities).astype(np.float32)
    pop = rng.uniform(1, 100, size=n_cells).astype(np.float32)

    brute_time, brute_dist = best_time_seconds(
        lambda: brute_force_nearest(cell_x, cell_y, fac_x, fac_y, chunk_size=chunk_size),
        runs=runs,
    )
    kd_time, kd_dist = best_time_seconds(
        lambda: kdtree_nearest(cell_x, cell_y, fac_x, fac_y),
        runs=runs,
    )

    same = verify_nearest(kd_dist, brute_dist, rtol=1e-5)
    max_abs = float(np.max(np.abs(kd_dist.astype(np.float64) - brute_dist.astype(np.float64))))
    pct = population_within_km(brute_dist, pop)

    print(f"random smoke test: {n_cells} cells x {n_facilities} facilities (float32)")
    print(f"brute force : {brute_time:.6f} s (best of {runs})")
    print(f"cKDTree     : {kd_time:.6f} s (best of {runs})")
    print(f"match       : {same}  (np.allclose rtol=1e-5, max abs diff {max_abs:.6f} m)")
    for km, value in pct.items():
        print(f"pop <= {int(km):>2} km : {value:6.2f}%")


def run_prepared(npz_path: Path, chunk_size: int = 10_000, runs: int = 3) -> None:
    """Run both baselines on a prepared .npz dataset."""
    data = load_prepared(npz_path)
    cell_x, cell_y, pop = data["cell_x"], data["cell_y"], data["cell_pop"]
    fac_x, fac_y = data["fac_x"], data["fac_y"]

    brute_time, brute_dist = best_time_seconds(
        lambda: brute_force_nearest(cell_x, cell_y, fac_x, fac_y, chunk_size=chunk_size),
        runs=runs,
    )
    kd_time, kd_dist = best_time_seconds(
        lambda: kdtree_nearest(cell_x, cell_y, fac_x, fac_y),
        runs=runs,
    )

    same = verify_nearest(kd_dist, brute_dist, rtol=1e-5)
    max_abs = float(np.max(np.abs(kd_dist.astype(np.float64) - brute_dist.astype(np.float64))))
    pct = population_within_km(brute_dist, pop)

    print(f"dataset     : {npz_path.name}")
    print(f"cells       : {cell_x.size:,}")
    print(f"facilities  : {fac_x.size:,}")
    print(f"brute force : {brute_time:.6f} s (best of {runs})")
    print(f"cKDTree     : {kd_time:.6f} s (best of {runs})")
    print(f"match       : {same}  (np.allclose rtol=1e-5, max abs diff {max_abs:.6f} m)")
    for km, value in pct.items():
        print(f"pop <= {int(km):>2} km : {value:6.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU baselines for nearest health-facility distance.")
    parser.add_argument("--prepared", type=Path, help="Path to prepared_*.npz (optional).")
    parser.add_argument("--cells", type=int, default=10_000, help="Random cells for smoke test.")
    parser.add_argument("--facilities", type=int, default=500, help="Random facilities for smoke test.")
    parser.add_argument("--chunk-size", type=int, default=10_000, help="Brute-force chunk size.")
    parser.add_argument("--runs", type=int, default=3, help="Timing runs; best time is reported.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for smoke test.")
    args = parser.parse_args()

    if args.prepared:
        run_prepared(args.prepared, chunk_size=args.chunk_size, runs=args.runs)
    else:
        run_random_smoke_test(
            n_cells=args.cells,
            n_facilities=args.facilities,
            seed=args.seed,
            chunk_size=args.chunk_size,
            runs=args.runs,
        )


if __name__ == "__main__":
    main()
