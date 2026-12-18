"""Grid-stride alternative for nearest-facility CUDA distances.

This is a comparison implementation alongside ``distance_kernels.py``.
Each thread handles cell indices separated by the total launched thread
count. ``max_blocks`` can cap the launch grid to demonstrate/reuse threads.
The tiled kernel keeps every thread in a block on the same cell-loop
iterations so that all threads reach each shared-memory barrier.
"""

from __future__ import annotations

import math

import numpy as np
from numba import cuda, float32

TILE = 256
FLOAT32_MAX = 3.4e38


@cuda.jit
def _nearest_naive_grid_stride(cx, cy, fx, fy, out):
    n = cx.size
    stride = cuda.gridsize(1)
    for i in range(cuda.grid(1), n, stride):
        x, y = cx[i], cy[i]
        best = float32(FLOAT32_MAX)
        for j in range(fx.size):
            dx = x - fx[j]
            dy = y - fy[j]
            d2 = dx * dx + dy * dy
            if d2 < best:
                best = d2
        out[i] = math.sqrt(best) / float32(1000.0)


@cuda.jit
def _nearest_tiled_grid_stride(cx, cy, fx, fy, out):
    """Shared facility tiles; all lanes execute the same outer loop."""
    sx = cuda.shared.array(TILE, float32)
    sy = cuda.shared.array(TILE, float32)
    lane = cuda.threadIdx.x
    n, m = cx.size, fx.size
    stride = cuda.gridsize(1)
    best = float32(FLOAT32_MAX)

    # The block's base determines the loop count uniformly for every lane.
    for base in range(cuda.blockIdx.x * cuda.blockDim.x, n, stride):
        i = base + lane
        x = float32(0.0)
        y = float32(0.0)
        if i < n:
            x, y = cx[i], cy[i]

        for start in range(0, m, TILE):
            j = start + lane
            if j < m:
                sx[lane] = fx[j]
                sy[lane] = fy[j]
            cuda.syncthreads()

            count = m - start
            if count > TILE:
                count = TILE
            if i < n:
                for k in range(count):
                    dx = x - sx[k]
                    dy = y - sy[k]
                    d2 = dx * dx + dy * dy
                    if d2 < best:
                        best = d2
            cuda.syncthreads()  # finish reading before the next tile load

        if i < n:
            out[i] = math.sqrt(best) / float32(1000.0)
            best = float32(FLOAT32_MAX)


def nearest_distance_km(
    cell_x,
    cell_y,
    fac_x,
    fac_y,
    method="tiled",
    batch=None,
    max_blocks=128,
):
    """Return nearest distances in km using a capped grid-stride launch.

    ``max_blocks`` controls the maximum launch grid. A smaller value than
    ``ceil(n_cells / TILE)`` forces threads to process multiple cells.
    ``batch`` bounds device memory use, as in the original implementation.
    """
    if method not in ("naive", "tiled"):
        raise ValueError("method must be 'naive' or 'tiled'")
    cx = np.ascontiguousarray(cell_x, dtype=np.float32)
    cy = np.ascontiguousarray(cell_y, dtype=np.float32)
    fx = np.ascontiguousarray(fac_x, dtype=np.float32)
    fy = np.ascontiguousarray(fac_y, dtype=np.float32)
    if cx.ndim != 1 or cy.shape != cx.shape:
        raise ValueError("cell_x and cell_y must be aligned 1D arrays")
    if fx.ndim != 1 or fy.shape != fx.shape or fx.size == 0:
        raise ValueError("fac_x and fac_y must be aligned, non-empty 1D arrays")
    if cx.size == 0:
        return np.empty(0, dtype=np.float32)
    if max_blocks <= 0:
        raise ValueError("max_blocks must be positive")
    step = cx.size if batch is None else int(batch)
    if step <= 0:
        raise ValueError("batch must be positive")

    kernel = _nearest_tiled_grid_stride if method == "tiled" else _nearest_naive_grid_stride
    d_fx, d_fy = cuda.to_device(fx), cuda.to_device(fy)
    result = np.empty(cx.size, dtype=np.float32)
    for start in range(0, cx.size, step):
        end = min(start + step, cx.size)
        d_cx, d_cy = cuda.to_device(cx[start:end]), cuda.to_device(cy[start:end])
        d_out = cuda.device_array(end - start, dtype=np.float32)
        blocks = min((end - start + TILE - 1) // TILE, int(max_blocks))
        kernel[blocks, TILE](d_cx, d_cy, d_fx, d_fy, d_out)
        d_out.copy_to_host(result[start:end])
    cuda.synchronize()
    return result


def _numpy_reference(cx, cy, fx, fy):
    out = np.empty(len(cx), dtype=np.float32)
    for start in range(0, len(cx), 2048):
        dx = cx[start:start + 2048, None] - fx[None, :]
        dy = cy[start:start + 2048, None] - fy[None, :]
        out[start:start + 2048] = np.sqrt((dx * dx + dy * dy).min(axis=1)) / 1000.0
    return out


def self_test():
    """Exercise stride reuse, partial blocks/tiles, batching and validation."""
    rng = np.random.default_rng(7)
    cx = rng.uniform(-400_000, 400_000, 3001).astype(np.float32)
    cy = rng.uniform(1_050_000, 1_700_000, 3001).astype(np.float32)
    fx = rng.uniform(-420_000, 420_000, 517).astype(np.float32)
    fy = rng.uniform(1_030_000, 1_720_000, 517).astype(np.float32)
    ref = _numpy_reference(cx, cy, fx, fy)

    for method in ("naive", "tiled"):
        got = nearest_distance_km(cx, cy, fx, fy, method, max_blocks=3)
        assert np.allclose(got, ref, rtol=1e-5, atol=1e-6), method
        batched = nearest_distance_km(cx, cy, fx, fy, method, batch=777,
                                     max_blocks=2)
        assert np.allclose(batched, ref, rtol=1e-5, atol=1e-6), method + " batch"
        small = nearest_distance_km(cx[:5], cy[:5], fx, fy, method,
                                   max_blocks=1)
        assert np.allclose(small, ref[:5], rtol=1e-5, atol=1e-6), method + " small-N"
        single_facility = nearest_distance_km(cx, cy, fx[:1], fy[:1], method,
                                             max_blocks=3)
        single_ref = np.hypot(cx - fx[0], cy - fy[0]) / 1000.0
        assert np.allclose(single_facility, single_ref, rtol=1e-5, atol=1e-6)
        print(f"{method} grid-stride: PASS (forced reuse, batch, partial block, M=1)")

        # Facility counts immediately around shared-tile boundaries.
        for facility_count in (255, 256, 257, 512, 513):
            expected = _numpy_reference(cx[:259], cy[:259],
                                        fx[:facility_count], fy[:facility_count])
            boundary = nearest_distance_km(cx[:259], cy[:259],
                                           fx[:facility_count], fy[:facility_count],
                                           method, max_blocks=1)
            assert np.allclose(boundary, expected, rtol=1e-5, atol=1e-6), (
                method, facility_count
            )
        print(f"{method} grid-stride: PASS (facility counts 255/256/257/512/513)")

    assert nearest_distance_km([], [], fx, fy).size == 0
    exact_zero = nearest_distance_km(fx[:1], fy[:1], fx, fy,
                                     method="tiled", max_blocks=1)
    assert exact_zero[0] == 0.0
    try:
        nearest_distance_km(cx, cy, [], [], max_blocks=1)
    except ValueError:
        pass
    else:
        raise AssertionError("empty facility array should be rejected")
    print("empty input and exact-zero distance handling: PASS")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--grid", choices=("1km", "100m"))
    parser.add_argument("--max-blocks", type=int, default=128)
    args = parser.parse_args()
    if args.grid:
        data = np.load(f"data/prepared/prepared_{args.grid}.npz")
        dist = nearest_distance_km(data["cell_x"], data["cell_y"],
                                   data["fac_x"], data["fac_y"],
                                   max_blocks=args.max_blocks)
        np.save(f"data/prepared/distances_{args.grid}_grid_stride.npy", dist)
        print(f"saved {len(dist):,} distances")
    else:
        self_test()
