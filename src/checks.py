"""Validation helpers for CPU/GPU MCLP calculations."""

from __future__ import annotations

import numpy as np

from .optimisation import calculate_gains_cpu, cuda_available, greedy_cpu, greedy_gpu


def compare_cpu_gpu_gains(
    cell_x,
    cell_y,
    population,
    covered,
    candidate_x,
    candidate_y,
    radius_m=10_000,
    atol=1e-6,
    candidate_batch_size=25,
    cell_chunk_size=50_000,
):
    """Compare CPU and GPU candidate gains and return a validation report."""
    if not cuda_available():
        raise RuntimeError("CUDA is unavailable; run this check on a CUDA-enabled GPU.")

    cpu_gains = calculate_gains_cpu(
        cell_x, cell_y, population, covered, candidate_x, candidate_y,
        radius_m, candidate_batch_size, cell_chunk_size,
    )

    # Use a one-iteration GPU run only for the full greedy result is not suitable
    # for checking every gain, so calculate the CUDA gains directly here.
    from numba import cuda
    from .optimisation import calculate_gains_cuda, DEFAULT_THREADS

    x = np.asarray(cell_x, dtype=np.float32)
    y = np.asarray(cell_y, dtype=np.float32)
    pop = np.asarray(population, dtype=np.float32)
    mask = np.asarray(covered, dtype=np.bool_)
    cx = np.asarray(candidate_x, dtype=np.float32)
    cy = np.asarray(candidate_y, dtype=np.float32)

    if len(cx) == 0:
        gpu_gains = np.empty(0, dtype=np.float64)
    else:
        d_x = cuda.to_device(x)
        d_y = cuda.to_device(y)
        d_pop = cuda.to_device(pop)
        d_mask = cuda.to_device(mask)
        d_cx = cuda.to_device(cx)
        d_cy = cuda.to_device(cy)
        d_gains = cuda.device_array(len(cx), dtype=np.float64)
        calculate_gains_cuda[len(cx), DEFAULT_THREADS](
            d_x, d_y, d_pop, d_mask, d_cx, d_cy, d_gains,
            float(radius_m) ** 2, len(x),
        )
        cuda.synchronize()
        gpu_gains = d_gains.copy_to_host()

    differences = np.abs(cpu_gains - gpu_gains)
    return {
        "cpu_gains": cpu_gains,
        "gpu_gains": gpu_gains,
        "max_absolute_difference": float(differences.max()) if differences.size else 0.0,
        "different_results": int(np.count_nonzero(differences > atol)),
        "allclose": bool(np.allclose(cpu_gains, gpu_gains, atol=atol, rtol=0.0)),
    }


def compare_cpu_gpu_greedy(
    cell_x, cell_y, population, initially_covered,
    candidate_x, candidate_y, k=5, radius_m=10_000,
):
    """Compare selected locations and final coverage from CPU and GPU."""
    cpu_result = greedy_cpu(
        cell_x, cell_y, population, initially_covered,
        candidate_x, candidate_y, k=k, radius_m=radius_m,
    )
    gpu_result = greedy_gpu(
        cell_x, cell_y, population, initially_covered,
        candidate_x, candidate_y, k=k, radius_m=radius_m,
    )
    return {
        "cpu_result": cpu_result,
        "gpu_result": gpu_result,
        "same_selected_indices": bool(np.array_equal(
            cpu_result["selected_indices"], gpu_result["selected_indices"]
        )),
        "same_coverage_mask": bool(np.array_equal(
            cpu_result["covered"], gpu_result["covered"]
        )),
        "same_covered_population": bool(np.isclose(
            cpu_result["covered_population"], gpu_result["covered_population"]
        )),
    }


# ---------------------------------------------------------------------------
# All GPU vs CPU checks in one command (added for D2; the MCLP helpers above
# are unchanged). Run from the repository root:
#     python -m src.checks              # 1 km grid
#     python -m src.checks --grid 100m  # needs prepared_100m.npz (team Drive)
# ---------------------------------------------------------------------------

def check_distances(prepared, rtol=1e-5):
    """GPU nearest distances (tiled kernel) against cKDTree, same cells."""
    from .baselines import kdtree_nearest
    from .distance_kernels import nearest_distance_km

    gpu_km = nearest_distance_km(prepared["cell_x"], prepared["cell_y"],
                                 prepared["fac_x"], prepared["fac_y"])
    cpu_km = kdtree_nearest(prepared["cell_x"], prepared["cell_y"],
                            prepared["fac_x"], prepared["fac_y"]) / np.float32(1000.0)
    ok = bool(np.allclose(gpu_km, cpu_km, rtol=rtol))
    print(f"distances, GPU tiled vs cKDTree: {'PASS' if ok else 'FAIL'} "
          f"({len(gpu_km):,} cells, max abs diff {np.abs(gpu_km - cpu_km).max() * 1000:.4f} m)")
    return ok, gpu_km


def check_crop(prepared, rows=(3000, 3777), cols=(4100, 5333), rtol=1e-5):
    """D1 check: GPU tiled vs NumPy brute force on a non-square window of the grid.

    The default window is 777 rows x 1,233 columns of the 100 m grid, so the
    number of cells is not a multiple of the block size.
    """
    from .baselines import brute_force_nearest
    from .distance_kernels import nearest_distance_km

    keep = ((prepared["cell_row"] >= rows[0]) & (prepared["cell_row"] < rows[1])
            & (prepared["cell_col"] >= cols[0]) & (prepared["cell_col"] < cols[1]))
    cell_x, cell_y = prepared["cell_x"][keep], prepared["cell_y"][keep]
    gpu_km = nearest_distance_km(cell_x, cell_y, prepared["fac_x"], prepared["fac_y"])
    cpu_km = brute_force_nearest(cell_x, cell_y,
                                 prepared["fac_x"], prepared["fac_y"]) / np.float32(1000.0)
    ok = bool(np.allclose(gpu_km, cpu_km, rtol=rtol))
    print(f"non-square crop, rows {rows[0]}-{rows[1] - 1} x cols {cols[0]}-{cols[1] - 1} "
          f"({rows[1] - rows[0]} x {cols[1] - cols[0]}), GPU tiled vs NumPy brute force: "
          f"{'PASS' if ok else 'FAIL'} ({len(gpu_km):,} populated cells, "
          f"max abs diff {np.abs(gpu_km - cpu_km).max() * 1000:.4f} m)")
    return ok


def check_histogram(distances_km, population, bin_width_km):
    """GPU histogram and scan against NumPy, plus the shares at 5/10/20 km."""
    from .histogram import (inclusive_scan_cuda, inclusive_scan_numpy,
                            population_shares, weighted_histogram_cuda,
                            weighted_histogram_numpy)

    _, hist_cpu = weighted_histogram_numpy(distances_km, population, bin_width_km)
    _, hist_gpu = weighted_histogram_cuda(distances_km, population, bin_width_km)
    scan_cpu = inclusive_scan_numpy(hist_cpu)
    scan_gpu = inclusive_scan_cuda(hist_gpu)
    ok = bool(np.allclose(hist_gpu, hist_cpu, rtol=2e-4, atol=1e-2)
              and np.allclose(scan_gpu, scan_cpu, rtol=2e-4, atol=1e-2))
    shares = population_shares(distances_km, population)
    print(f"histogram + scan, GPU vs NumPy ({len(hist_cpu)} bins of {bin_width_km:g} km): "
          f"{'PASS' if ok else 'FAIL'}; within 5/10/20 km: "
          + " / ".join(f"{v['percentage']:.2f}%" for v in shares.values()))
    return ok


def check_mclp(prepared, k=5):
    """MCLP gains for every candidate and the first k greedy picks, CPU vs GPU."""
    from .optimisation import calculate_initial_coverage, prepare_candidates

    dist, covered = calculate_initial_coverage(prepared["cell_x"], prepared["cell_y"],
                                               prepared["fac_x"], prepared["fac_y"])
    _, cand = prepare_candidates(dist, prepared["cell_row"], prepared["cell_col"])
    cx, cy = prepared["cell_x"][cand], prepared["cell_y"][cand]
    gains = compare_cpu_gpu_gains(prepared["cell_x"], prepared["cell_y"],
                                  prepared["cell_pop"], covered, cx, cy)
    greedy = compare_cpu_gpu_greedy(prepared["cell_x"], prepared["cell_y"],
                                    prepared["cell_pop"], covered, cx, cy, k=k)
    ok = bool(gains["allclose"] and greedy["same_selected_indices"]
              and greedy["same_coverage_mask"] and greedy["same_covered_population"])
    print(f"MCLP, CPU vs GPU: {'PASS' if ok else 'FAIL'} ({len(cand):,} candidates, "
          f"{gains['different_results']} gains differ, max diff "
          f"{gains['max_absolute_difference']:.3g} people; same first {k} sites: "
          f"{greedy['same_selected_indices']})")
    return ok


def run_all(grid="1km", root=None, mclp=True):
    """Self-tests, then distances, histogram and MCLP on a prepared grid."""
    from pathlib import Path
    from .distance_kernels import _self_test as distance_self_test
    from .histogram import self_test as histogram_self_test

    root = Path(root) if root else Path(__file__).resolve().parents[1]
    print("== self-tests (synthetic data)")
    distance_self_test()
    histogram_self_test()

    print(f"== real data, {grid} grid")
    with np.load(root / "data" / "prepared" / f"prepared_{grid}.npz") as data:
        prepared = {key: data[key] for key in data.files}
    results = {}
    results["distances"], distances_km = check_distances(prepared)
    if grid == "100m":
        results["crop"] = check_crop(prepared)
    results["histogram"] = check_histogram(
        distances_km, prepared["cell_pop"].astype(np.float32),
        1.0 if grid == "1km" else 0.1)
    if mclp and grid == "1km":
        results["mclp"] = check_mclp(prepared)
    elif mclp:
        print("MCLP check skipped: the MCLP runs on the 1 km grid only.")

    failed = [name for name, ok in results.items() if not ok]
    print("== ALL CHECKS PASS" if not failed else f"== FAILED: {', '.join(failed)}")
    return not failed


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Run every GPU vs CPU check.")
    parser.add_argument("--grid", choices=("1km", "100m"), default="1km")
    parser.add_argument("--no-mclp", action="store_true",
                        help="Skip the MCLP check (its CPU gains take about 10 s).")
    args = parser.parse_args()
    sys.exit(0 if run_all(args.grid, mclp=not args.no_mclp) else 1)
