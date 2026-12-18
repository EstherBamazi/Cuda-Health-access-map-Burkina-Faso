# MCLP Optimization Module

## Purpose

This module implements a greedy solution to the Maximum Covering Location
Problem (MCLP) for estimating access to health facilities in Burkina Faso.

## Coordinate and data requirements

- `cell_x`, `cell_y`, `facility_x`, `facility_y`, `candidate_x`, and
  `candidate_y` must use the same projected coordinate reference system.
- Coordinate units must be meters.
- `population[i]` must describe the same inhabited cell as
  `cell_x[i]` and `cell_y[i]`.
- Existing facilities outside Burkina Faso may be retained when calculating
  nearest-facility distances, if they can serve nearby border populations.

## Main workflow

1. Load the prepared arrays with `load_prepared_data`.
2. Compute initial coverage with `calculate_initial_coverage`.
3. Identify and optionally reduce candidate locations with
   `prepare_candidates`.
4. Run `greedy_cpu` as the reference implementation.
5. Run `greedy_gpu` on a machine with a compatible NVIDIA CUDA device.
6. Validate CPU/GPU gains and results with functions in `src/checks.py`.

## Approximation

The greedy method is an approximation to MCLP. In addition, selecting one
candidate per raster block reduces the search space and may discard the
globally best location. Report both limitations.

## Interpretation

Coverage means that an inhabited cell is within the configured straight-line
radius of at least one existing or selected facility. It is not a measure of
road-network travel time or guaranteed real-world access.

## Example

```python
from src.optimisation import (
    load_prepared_data,
    calculate_initial_coverage,
    prepare_candidates,
    greedy_cpu,
)

data = load_prepared_data("data/prepared_1km.npz")
distances, initially_covered = calculate_initial_coverage(
    data["cell_x"], data["cell_y"], data["fac_x"], data["fac_y"]
)
_, reduced_indices = prepare_candidates(
    distances, data["cell_row"], data["cell_col"]
)

result = greedy_cpu(
    data["cell_x"], data["cell_y"], data["cell_pop"],
    initially_covered,
    data["cell_x"][reduced_indices],
    data["cell_y"][reduced_indices],
    k=20,
)

print("Coverage rate:", result["coverage_rate"])
```
