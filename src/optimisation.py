"""
Greedy MCLP optimization for health-facility access.

All coordinates must use a metric projected coordinate reference system (meters).
Population and coordinates are aligned by index:
cell_x[i], cell_y[i], and population[i] describe the same inhabited cell.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    from numba import cuda, float64
    NUMBA_CUDA_IMPORTABLE = True
except ImportError:
    cuda = None
    float64 = None
    NUMBA_CUDA_IMPORTABLE = False


DEFAULT_RADIUS_M = 10_000
DEFAULT_THREADS = 256


def cuda_available() -> bool:
    """Return whether a usable CUDA device is available."""
    if not NUMBA_CUDA_IMPORTABLE:
        return False
    try:
        return bool(cuda.is_available())
    except Exception:
        return False


def calculate_initial_coverage(
    cell_x: np.ndarray,
    cell_y: np.ndarray,
    facility_x: np.ndarray,
    facility_y: np.ndarray,
    radius_m: float = DEFAULT_RADIUS_M,
    chunk_size: int = 5_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate each cell's distance to its nearest existing facility."""
    cell_x = np.asarray(cell_x)
    cell_y = np.asarray(cell_y)
    facility_x = np.asarray(facility_x)
    facility_y = np.asarray(facility_y)

    if len(cell_x) != len(cell_y):
        raise ValueError("cell_x and cell_y must have the same length.")
    if len(facility_x) != len(facility_y):
        raise ValueError("facility_x and facility_y must have the same length.")
    if len(facility_x) == 0:
        raise ValueError("At least one existing facility is required.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if radius_m < 0:
        raise ValueError("radius_m must be non-negative.")

    min_distances = np.full(len(cell_x), np.inf, dtype=np.float64)
    for start in range(0, len(cell_x), chunk_size):
        end = min(start + chunk_size, len(cell_x))
        dx = cell_x[start:end, None] - facility_x[None, :]
        dy = cell_y[start:end, None] - facility_y[None, :]
        min_distances[start:end] = np.sqrt(
            np.min(dx * dx + dy * dy, axis=1)
        )
    return min_distances, min_distances <= radius_m


def reduce_candidates_by_block(
    candidate_indices: np.ndarray,
    cell_rows: np.ndarray,
    cell_cols: np.ndarray,
    block_size: int = 10,
) -> np.ndarray:
    """
    Keep one candidate per raster block, nearest to the block centre.

    Returned values are indices into the full cell arrays. This spatial
    reduction makes the candidate search approximate and may discard the
    globally best location.
    """
    candidate_indices = np.asarray(candidate_indices, dtype=np.int64)
    cell_rows = np.asarray(cell_rows)
    cell_cols = np.asarray(cell_cols)

    if block_size <= 0:
        raise ValueError("block_size must be positive.")
    if len(cell_rows) != len(cell_cols):
        raise ValueError("cell_rows and cell_cols must have the same length.")
    if candidate_indices.size == 0:
        return candidate_indices.copy()
    if candidate_indices.min() < 0 or candidate_indices.max() >= len(cell_rows):
        raise IndexError("A candidate index is outside the cell arrays.")

    blocks: dict[tuple[int, int], list[int]] = {}
    for index in candidate_indices:
        key = (
            int(cell_rows[index]) // block_size,
            int(cell_cols[index]) // block_size,
        )
        blocks.setdefault(key, []).append(int(index))

    retained = []
    for (block_row, block_col), indices in blocks.items():
        center_row = block_row * block_size + (block_size - 1) / 2
        center_col = block_col * block_size + (block_size - 1) / 2
        indices_array = np.asarray(indices, dtype=np.int64)
        distance_squared = (
            (cell_rows[indices_array] - center_row) ** 2
            + (cell_cols[indices_array] - center_col) ** 2
        )
        retained.append(int(indices_array[np.argmin(distance_squared)]))

    return np.asarray(sorted(retained), dtype=np.int64)


def prepare_candidates(
    min_distances: np.ndarray,
    cell_rows: np.ndarray,
    cell_cols: np.ndarray,
    block_size: int = 10,
    radius_m: float = DEFAULT_RADIUS_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Return uncovered-cell candidate indices and their spatially reduced set."""
    min_distances = np.asarray(min_distances)
    uncovered_indices = np.flatnonzero(min_distances > radius_m)
    reduced_indices = reduce_candidates_by_block(
        uncovered_indices, cell_rows, cell_cols, block_size
    )
    return uncovered_indices, reduced_indices


def calculate_gains_cpu(
    cell_x: np.ndarray,
    cell_y: np.ndarray,
    population: np.ndarray,
    covered: np.ndarray,
    candidate_x: np.ndarray,
    candidate_y: np.ndarray,
    radius_m: float = DEFAULT_RADIUS_M,
    candidate_batch_size: int = 25,
    cell_chunk_size: int = 50_000,
) -> np.ndarray:
    """Calculate the additional population covered by every candidate on CPU."""
    cell_x = np.asarray(cell_x)
    cell_y = np.asarray(cell_y)
    population = np.asarray(population)
    covered = np.asarray(covered, dtype=bool)
    candidate_x = np.asarray(candidate_x)
    candidate_y = np.asarray(candidate_y)

    n_cells = len(cell_x)
    if not (len(cell_y) == len(population) == len(covered) == n_cells):
        raise ValueError("Cell coordinate, population, and coverage arrays must align.")
    if len(candidate_x) != len(candidate_y):
        raise ValueError("candidate_x and candidate_y must have the same length.")
    if candidate_batch_size <= 0 or cell_chunk_size <= 0:
        raise ValueError("Batch and chunk sizes must be positive.")
    if radius_m < 0:
        raise ValueError("radius_m must be non-negative.")

    gains = np.zeros(len(candidate_x), dtype=np.float64)
    radius_squared = float(radius_m) ** 2

    for candidate_start in range(0, len(candidate_x), candidate_batch_size):
        candidate_end = min(candidate_start + candidate_batch_size, len(candidate_x))
        batch_sum = np.zeros(candidate_end - candidate_start, dtype=np.float64)

        for cell_start in range(0, n_cells, cell_chunk_size):
            cell_end = min(cell_start + cell_chunk_size, n_cells)
            uncovered_mask = ~covered[cell_start:cell_end]
            if not np.any(uncovered_mask):
                continue

            x = cell_x[cell_start:cell_end][uncovered_mask]
            y = cell_y[cell_start:cell_end][uncovered_mask]
            pop = population[cell_start:cell_end][uncovered_mask]

            dx = candidate_x[candidate_start:candidate_end, None] - x[None, :]
            dy = candidate_y[candidate_start:candidate_end, None] - y[None, :]
            within_radius = dx * dx + dy * dy <= radius_squared
            batch_sum += np.sum(
                within_radius * pop[None, :], axis=1, dtype=np.float64
            )

        gains[candidate_start:candidate_end] = batch_sum

    return gains


def greedy_cpu(
    cell_x: np.ndarray,
    cell_y: np.ndarray,
    population: np.ndarray,
    initially_covered: np.ndarray,
    candidate_x: np.ndarray,
    candidate_y: np.ndarray,
    k: int = 5,
    radius_m: float = DEFAULT_RADIUS_M,
    candidate_batch_size: int = 25,
    cell_chunk_size: int = 50_000,
) -> dict[str, Any]:
    """Run the greedy maximum-coverage algorithm on CPU."""
    candidate_x = np.asarray(candidate_x)
    candidate_y = np.asarray(candidate_y)
    if k < 0:
        raise ValueError("k must be non-negative.")
    if len(candidate_x) != len(candidate_y):
        raise ValueError("candidate_x and candidate_y must have the same length.")
    if k > len(candidate_x):
        raise ValueError("k cannot exceed the number of candidates.")

    covered = np.asarray(initially_covered, dtype=bool).copy()
    selected_indices: list[int] = []
    selected_gains: list[float] = []
    cell_x_array = np.asarray(cell_x)
    cell_y_array = np.asarray(cell_y)
    population_array = np.asarray(population)

    for _ in range(k):
        gains = calculate_gains_cpu(
            cell_x_array, cell_y_array, population_array, covered,
            candidate_x, candidate_y, radius_m,
            candidate_batch_size, cell_chunk_size,
        )
        if selected_indices:
            gains[np.asarray(selected_indices, dtype=np.int64)] = -1
        best_index = int(np.argmax(gains))
        best_gain = float(gains[best_index])
        if best_gain <= 0:
            break

        selected_indices.append(best_index)
        selected_gains.append(best_gain)
        dx = cell_x_array - candidate_x[best_index]
        dy = cell_y_array - candidate_y[best_index]
        covered |= (dx * dx + dy * dy) <= float(radius_m) ** 2

    total_population = float(np.sum(population_array, dtype=np.float64))
    covered_population = float(
        np.sum(population_array[covered], dtype=np.float64)
    )
    coverage_rate = (
        100.0 * covered_population / total_population if total_population else 0.0
    )

    return {
        "selected_indices": np.asarray(selected_indices, dtype=np.int64),
        "selected_gains": np.asarray(selected_gains, dtype=np.float64),
        "covered": covered,
        "covered_population": covered_population,
        "total_population": total_population,
        "coverage_rate": coverage_rate,
    }


if NUMBA_CUDA_IMPORTABLE:
    @cuda.jit
    def calculate_gains_cuda(
        cell_x, cell_y, population, covered,
        candidate_x, candidate_y, gains, radius_squared, n_cells
    ):
        candidate = cuda.blockIdx.x
        thread_id = cuda.threadIdx.x
        shared = cuda.shared.array(shape=DEFAULT_THREADS, dtype=float64)
        partial_sum = 0.0

        for i in range(thread_id, n_cells, cuda.blockDim.x):
            if not covered[i]:
                dx = cell_x[i] - candidate_x[candidate]
                dy = cell_y[i] - candidate_y[candidate]
                if dx * dx + dy * dy <= radius_squared:
                    partial_sum += population[i]

        shared[thread_id] = partial_sum
        cuda.syncthreads()

        stride = cuda.blockDim.x // 2
        while stride > 0:
            if thread_id < stride:
                shared[thread_id] += shared[thread_id + stride]
            cuda.syncthreads()
            stride //= 2

        if thread_id == 0:
            gains[candidate] = shared[0]


    @cuda.jit
    def mark_covered_cuda(cell_x, cell_y, center_x, center_y, covered, radius_squared, n):
        i = cuda.grid(1)
        if i < n:
            dx = cell_x[i] - center_x
            dy = cell_y[i] - center_y
            if dx * dx + dy * dy <= radius_squared:
                covered[i] = True
else:
    calculate_gains_cuda = None
    mark_covered_cuda = None


def greedy_gpu(
    cell_x: np.ndarray,
    cell_y: np.ndarray,
    population: np.ndarray,
    initially_covered: np.ndarray,
    candidate_x: np.ndarray,
    candidate_y: np.ndarray,
    k: int = 5,
    radius_m: float = DEFAULT_RADIUS_M,
    threads: int = DEFAULT_THREADS,
) -> dict[str, Any]:
    """Run the hybrid GPU/CPU greedy algorithm (CUDA gains, CPU argmax)."""
    if not cuda_available():
        raise RuntimeError(
            "CUDA is unavailable. Run this function in Google Colab "
            "with a compatible NVIDIA GPU enabled."
        )
    if threads != DEFAULT_THREADS:
        raise ValueError(
            f"The shared-memory reduction kernel requires {DEFAULT_THREADS} threads."
        )

    cell_x = np.asarray(cell_x, dtype=np.float32)
    cell_y = np.asarray(cell_y, dtype=np.float32)
    population = np.asarray(population, dtype=np.float32)
    candidate_x = np.asarray(candidate_x, dtype=np.float32)
    candidate_y = np.asarray(candidate_y, dtype=np.float32)
    covered_host = np.asarray(initially_covered, dtype=np.bool_).copy()

    n_cells = len(cell_x)
    if not (len(cell_y) == len(population) == len(covered_host) == n_cells):
        raise ValueError("Cell coordinate, population, and coverage arrays must align.")
    if len(candidate_x) != len(candidate_y):
        raise ValueError("candidate_x and candidate_y must have the same length.")
    if k < 0 or k > len(candidate_x):
        raise ValueError("Invalid value of k.")

    d_cell_x = cuda.to_device(cell_x)
    d_cell_y = cuda.to_device(cell_y)
    d_population = cuda.to_device(population)
    d_covered = cuda.to_device(covered_host)
    d_candidate_x = cuda.to_device(candidate_x)
    d_candidate_y = cuda.to_device(candidate_y)
    d_gains = cuda.device_array(len(candidate_x), dtype=np.float64)

    selected_indices: list[int] = []
    selected_gains: list[float] = []
    candidate_blocks = len(candidate_x)
    cell_blocks = math.ceil(n_cells / threads)
    radius_squared = float(radius_m) ** 2

    for _ in range(k):
        if candidate_blocks == 0:
            break
        calculate_gains_cuda[candidate_blocks, threads](
            d_cell_x, d_cell_y, d_population, d_covered,
            d_candidate_x, d_candidate_y, d_gains, radius_squared, n_cells,
        )
        cuda.synchronize()
        gains = d_gains.copy_to_host()

        if selected_indices:
            gains[np.asarray(selected_indices, dtype=np.int64)] = -1
        best_index = int(np.argmax(gains))
        best_gain = float(gains[best_index])
        if best_gain <= 0:
            break

        selected_indices.append(best_index)
        selected_gains.append(best_gain)
        mark_covered_cuda[cell_blocks, threads](
            d_cell_x, d_cell_y,
            candidate_x[best_index], candidate_y[best_index],
            d_covered, radius_squared, n_cells,
        )
        cuda.synchronize()

    covered = d_covered.copy_to_host()
    total_population = float(np.sum(population, dtype=np.float64))
    covered_population = float(np.sum(population[covered], dtype=np.float64))
    coverage_rate = (
        100.0 * covered_population / total_population if total_population else 0.0
    )

    return {
        "selected_indices": np.asarray(selected_indices, dtype=np.int64),
        "selected_gains": np.asarray(selected_gains, dtype=np.float64),
        "covered": covered,
        "covered_population": covered_population,
        "total_population": total_population,
        "coverage_rate": coverage_rate,
    }


def load_prepared_data(npz_path: str) -> dict[str, np.ndarray]:
    """Load prepared arrays from an NPZ archive."""
    with np.load(npz_path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}
    
def main():
    """Run the greedy MCLP optimization from the command line."""
    parser = argparse.ArgumentParser(
        description="Run greedy MCLP optimization for health-facility access."
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of new health facilities to select (default: 5).",
    )
    parser.add_argument(
        "--backend",
        choices=["cpu", "gpu"],
        default="cpu",
        help="Optimization backend (default: cpu).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parent.parent
        / "data" / "prepared" / "prepared_1km.npz",
        help="Path to the prepared NPZ dataset.",
    )

    args = parser.parse_args()

    print("Loading prepared data...")
    data = load_prepared_data(str(args.data))

    cell_x = data["cell_x"]
    cell_y = data["cell_y"]
    population = data["cell_pop"]
    cell_rows = data["cell_row"]
    cell_cols = data["cell_col"]
    facility_x = data["fac_x"]
    facility_y = data["fac_y"]

    print(f"Populated cells: {len(cell_x):,}")
    print(f"Existing facilities: {len(facility_x):,}")

    print("\nCalculating initial coverage...")
    min_distances, initially_covered = calculate_initial_coverage(
        cell_x, cell_y, facility_x, facility_y
    )

    uncovered_indices, candidate_indices = prepare_candidates(
        min_distances, cell_rows, cell_cols
    )

    candidate_x = cell_x[candidate_indices]
    candidate_y = cell_y[candidate_indices]

    print(f"Uncovered cells: {len(uncovered_indices):,}")
    print(f"Reduced candidates: {len(candidate_indices):,}")

    if args.k > len(candidate_indices):
        parser.error(
            f"--k cannot exceed the number of candidates "
            f"({len(candidate_indices)})."
        )

    print(f"\nRunning greedy optimization ({args.backend.upper()})...")
    if args.backend == "gpu":
        result = greedy_gpu(
            cell_x, cell_y, population, initially_covered,
            candidate_x, candidate_y, k=args.k
        )
    else:
        result = greedy_cpu(
            cell_x, cell_y, population, initially_covered,
            candidate_x, candidate_y, k=args.k
        )

    print("\n========== MCLP RESULTS ==========")
    print(f"Selected facilities: {len(result['selected_indices'])}")
    print(f"Covered population: {result['covered_population']:,.0f}")
    print(f"Total population: {result['total_population']:,.0f}")
    print(f"Coverage rate: {result['coverage_rate']:.2f}%")

    print("\nSelected facility locations:")
    for step, index in enumerate(result["selected_indices"], start=1):
        print(
            f"{step}. Candidate {index}: "
            f"x={candidate_x[index]:.2f} m, "
            f"y={candidate_y[index]:.2f} m, "
            f"gain={result['selected_gains'][step - 1]:,.0f}"
        )


if __name__ == "__main__":
    main()
