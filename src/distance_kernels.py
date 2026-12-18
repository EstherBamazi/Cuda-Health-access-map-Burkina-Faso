"""GPU distance kernels: one thread per cell, nearest facility.
Naive version (global memory) and tiled version (256 facilities per block in
shared memory, cuda.syncthreads(), min-reduction, sqrt at the end, km).

Owner: Esther · Reviewer: Cédric
Input: data/prepared/prepared_<grid>.npz (written by src/prepare.py),
       keys cell_x, cell_y, fac_x, fac_y (float32, metres, TM 1.5 W).

Interface for the team
----------------------
    from distance_kernels import nearest_distance_km, load_prepared
    d = load_prepared("1km")
    d_km = nearest_distance_km(d["cell_x"], d["cell_y"], d["fac_x"], d["fac_y"])

Output: float32 array, one distance in KM per cell, same order as cell_x.
Options: method="tiled" (default) or "naive"; batch=int for the 100 m grid.

Run:  python src/distance_kernels.py              -> self tests
      python src/distance_kernels.py --grid 1km   -> distances + timing table
"""
import math
import time

import numpy as np
from numba import cuda, float32

TILE = 256               # facilities per shared memory tile = threads per block
FLOAT32_MAX = 3.4e38


# ---------------------------------------------------------------- kernels ---

@cuda.jit
def _nearest_naive(cx, cy, fx, fy, out):
    """Global memory only: every thread reads every facility from DRAM."""
    i = cuda.grid(1)
    if i < cx.size:
        x = cx[i]
        y = cy[i]
        best = float32(FLOAT32_MAX)
        for j in range(fx.size):
            dx = x - fx[j]
            dy = y - fy[j]
            d2 = dx * dx + dy * dy
            if d2 < best:
                best = d2
        out[i] = math.sqrt(best) / float32(1000.0)


@cuda.jit
def _nearest_tiled(cx, cy, fx, fy, out):
    """Shared memory tiling. Requires blockDim.x == TILE."""
    sx = cuda.shared.array(TILE, float32)
    sy = cuda.shared.array(TILE, float32)

    i = cuda.grid(1)
    t = cuda.threadIdx.x
    n = cx.size
    m = fx.size

    x = float32(0.0)
    y = float32(0.0)
    if i < n:
        x = cx[i]
        y = cy[i]
    best = float32(FLOAT32_MAX)

    for start in range(0, m, TILE):
        # every thread (even i >= n) helps load the tile
        j = start + t
        if j < m:
            sx[t] = fx[j]
            sy[t] = fy[j]
        cuda.syncthreads()

        count = m - start        # no min() here: numba 0.68 fails to type it
        if count > TILE:
            count = TILE
        if i < n:
            for k in range(count):
                dx = x - sx[k]
                dy = y - sy[k]
                d2 = dx * dx + dy * dy
                if d2 < best:
                    best = d2
        cuda.syncthreads()   # nobody overwrites the tile while others read it

    if i < n:
        out[i] = math.sqrt(best) / float32(1000.0)


_KERNELS = {"naive": _nearest_naive, "tiled": _nearest_tiled}


# ------------------------------------------------------------- host side ---

def _launch(kernel, d_cx, d_cy, d_fx, d_fy, d_out):
    n = d_cx.size
    blocks = (n + TILE - 1) // TILE
    kernel[blocks, TILE](d_cx, d_cy, d_fx, d_fy, d_out)


def nearest_distance_km(cell_x, cell_y, fac_x, fac_y, method="tiled", batch=None):
    """Distance (km) from each cell to its nearest facility. See module doc."""
    kernel = _KERNELS[method]
    cell_x = np.ascontiguousarray(cell_x, dtype=np.float32)
    cell_y = np.ascontiguousarray(cell_y, dtype=np.float32)
    d_fx = cuda.to_device(np.ascontiguousarray(fac_x, dtype=np.float32))
    d_fy = cuda.to_device(np.ascontiguousarray(fac_y, dtype=np.float32))

    n = cell_x.size
    step = n if batch is None else int(batch)
    out = np.empty(n, dtype=np.float32)
    for a in range(0, n, max(step, 1)):
        b = min(a + step, n)
        d_cx = cuda.to_device(cell_x[a:b])
        d_cy = cuda.to_device(cell_y[a:b])
        d_out = cuda.device_array(b - a, dtype=np.float32)
        _launch(kernel, d_cx, d_cy, d_fx, d_fy, d_out)
        d_out.copy_to_host(out[a:b])
    cuda.synchronize()
    return out


# --------------------------------------------------- CPU reference (check) ---

def nearest_distance_km_numpy(cell_x, cell_y, fac_x, fac_y, chunk=10_000):
    """Brute force reference, same float32 maths. Used for np.allclose checks."""
    cx = np.asarray(cell_x, np.float32)
    cy = np.asarray(cell_y, np.float32)
    fx = np.asarray(fac_x, np.float32)[None, :]
    fy = np.asarray(fac_y, np.float32)[None, :]
    out = np.empty(cx.size, np.float32)
    for a in range(0, cx.size, chunk):
        dx = cx[a:a + chunk, None] - fx
        dy = cy[a:a + chunk, None] - fy
        out[a:a + chunk] = np.sqrt((dx * dx + dy * dy).min(axis=1)) / np.float32(1000)
    return out


# ------------------------------------------------- timing (Lab 2 rules) ---

def time_kernels(cell_x, cell_y, fac_x, fac_y, repeats=3):
    """
    Returns rows for the timing table: (name, best ms, distances per second).
    Warm-up first, cuda.synchronize() around every measure, best of `repeats`,
    kernel time measured WITHOUT copies, plus one end-to-end row WITH copies.
    The CPU rows (NumPy, cKDTree) come from Ramzi's baselines.
    """
    n, m = len(cell_x), len(fac_x)
    pairs = n * m
    d_cx = cuda.to_device(np.asarray(cell_x, np.float32))
    d_cy = cuda.to_device(np.asarray(cell_y, np.float32))
    d_fx = cuda.to_device(np.asarray(fac_x, np.float32))
    d_fy = cuda.to_device(np.asarray(fac_y, np.float32))
    d_out = cuda.device_array(n, np.float32)

    rows = []
    for name in ("naive", "tiled"):
        k = _KERNELS[name]
        _launch(k, d_cx, d_cy, d_fx, d_fy, d_out)       # warm-up (JIT compile)
        cuda.synchronize()
        best = float("inf")
        for _ in range(repeats):
            cuda.synchronize()
            t0 = time.perf_counter()
            _launch(k, d_cx, d_cy, d_fx, d_fy, d_out)
            cuda.synchronize()
            best = min(best, time.perf_counter() - t0)
        rows.append((f"GPU {name}", best * 1e3, pairs / best))

    best = float("inf")
    for _ in range(repeats):
        cuda.synchronize()
        t0 = time.perf_counter()
        nearest_distance_km(cell_x, cell_y, fac_x, fac_y, method="tiled")
        best = min(best, time.perf_counter() - t0)
    rows.append(("GPU tiled, with copies", best * 1e3, pairs / best))
    return rows


def print_table(rows, numpy_ms=None):
    print(f"{'method':<26}{'time (ms)':>12}{'dist/s':>14}{'vs NumPy':>10}")
    for name, ms, rate in rows:
        sp = f"{numpy_ms / ms:.1f}x" if numpy_ms else "-"
        print(f"{name:<26}{ms:>12.2f}{rate:>14.3e}{sp:>10}")


# ---------------------------------------------------------------- self test ---

def load_prepared(grid="1km", root=None):
    """Load data/prepared/prepared_<grid>.npz written by src/prepare.py."""
    from pathlib import Path
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    return np.load(root / "data" / "prepared" / f"prepared_{grid}.npz")


def _self_test():
    rng = np.random.default_rng(0)
    # sizes chosen so N and M are NOT multiples of TILE (edge cases)
    N, M = 3_001, 517
    # rough extent of Burkina Faso in metres
    cx = rng.uniform(-400_000, 400_000, N).astype(np.float32)
    cy = rng.uniform(1_050_000, 1_700_000, N).astype(np.float32)
    fx = rng.uniform(-420_000, 420_000, M).astype(np.float32)
    fy = rng.uniform(1_030_000, 1_720_000, M).astype(np.float32)

    ref = nearest_distance_km_numpy(cx, cy, fx, fy)
    for method in ("naive", "tiled"):
        got = nearest_distance_km(cx, cy, fx, fy, method=method)
        assert np.allclose(got, ref, rtol=1e-5), method
        got_b = nearest_distance_km(cx, cy, fx, fy, method=method, batch=1000)
        assert np.allclose(got_b, ref, rtol=1e-5), method + " batched"
        print(f"{method}: OK (max abs err {np.abs(got - ref).max():.2e} km)")
    # a facility exactly on a cell must give 0 km
    z = nearest_distance_km(fx[:10], fy[:10], fx, fy)
    assert np.all(z == 0), "zero distance check"
    print("zero distance: OK")

    # N smaller than TILE: most threads of the block have i >= n
    for method in ("naive", "tiled"):
        got = nearest_distance_km(cx[:5], cy[:5], fx, fy, method=method)
        assert np.allclose(got, nearest_distance_km_numpy(cx[:5], cy[:5], fx, fy), rtol=1e-5)
    print("N = 5 (< TILE): OK")

    # M = 1: a single facility, one partly filled tile
    for method in ("naive", "tiled"):
        got = nearest_distance_km(cx, cy, fx[:1], fy[:1], method=method)
        assert np.allclose(got, nearest_distance_km_numpy(cx, cy, fx[:1], fy[:1]), rtol=1e-5)
    print("M = 1: OK")


def check_against_cpu(cell_x, cell_y, fac_x, fac_y, cpu_km, rtol=1e-5):
    """
    The real test, to run on Colab T4 with Rayan's 1 km data and the output
    of Ramzi's CPU baseline (cpu_km, same cell order).
    Returns True if np.allclose passes, and prints the worst difference.
    """
    gpu_km = nearest_distance_km(cell_x, cell_y, fac_x, fac_y)
    cpu_km = np.asarray(cpu_km, np.float32)
    ok = np.allclose(gpu_km, cpu_km, rtol=rtol)
    worst = int(np.argmax(np.abs(gpu_km - cpu_km)))
    print(f"1 km grid: {'OK' if ok else 'FAILED'}, N={len(gpu_km)}, "
          f"max abs diff {abs(gpu_km[worst] - cpu_km[worst]):.3e} km at cell {worst}")
    return ok


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--grid", choices=["1km", "100m"], help="run on prepared data")
    p.add_argument("--batch", type=int, default=None)
    a = p.parse_args()
    if a.grid is None:
        _self_test()
    else:
        d = load_prepared(a.grid)
        km = nearest_distance_km(d["cell_x"], d["cell_y"], d["fac_x"], d["fac_y"], batch=a.batch)
        from pathlib import Path
        dest = Path(__file__).resolve().parents[1] / "data" / "prepared" / f"distances_{a.grid}.npy"
        np.save(dest, km)
        print(f"{len(km)} cells, {len(d['fac_x'])} facilities, "
              f"min {km.min():.2f} km, max {km.max():.2f} km -> {dest.name}")
        print_table(time_kernels(d["cell_x"], d["cell_y"], d["fac_x"], d["fac_y"]))
