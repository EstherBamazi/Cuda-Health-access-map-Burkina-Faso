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
