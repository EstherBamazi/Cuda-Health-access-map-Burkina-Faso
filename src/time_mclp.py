"""Best-of-3 timing of the MCLP greedy (k = 50), CPU and GPU, same machine.
Usage (from repo root): python src/time_mclp.py
Output used for Table 7 of the report: report/logs/mclp_timing_rtx4060.log"""
import os, platform, sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.getcwd())
import numpy as np
from numba import cuda
from src.optimisation import (load_prepared_data, calculate_initial_coverage,
                              prepare_candidates, greedy_cpu, greedy_gpu)

print("machine:", platform.processor(), "| GPU:", cuda.get_current_device().name, flush=True)
d = load_prepared_data("data/prepared/prepared_1km.npz")
dist, cov = calculate_initial_coverage(d["cell_x"], d["cell_y"], d["fac_x"], d["fac_y"])
_, cand = prepare_candidates(dist, d["cell_row"], d["cell_col"])
args = (d["cell_x"], d["cell_y"], d["cell_pop"], cov, d["cell_x"][cand], d["cell_y"][cand])
print(f"{len(cand)} candidates, k = 50", flush=True)
print("timed scope: full greedy_gpu/greedy_cpu call; candidate generation is excluded", flush=True)
print("GPU call includes host-to-device copies, device allocations, each gains copy back for CPU argmax, coverage updates, and final result copy", flush=True)
print("GPU warm-up call (including JIT compilation) is excluded; synchronization brackets each timed GPU call", flush=True)
print("CPU call includes its algorithm and result construction; no GPU transfer applies", flush=True)

greedy_gpu(*args, k=50)  # warm-up (JIT compile)
res = {}
for name, f, sync in (("GPU", greedy_gpu, True), ("CPU", greedy_cpu, False)):
    times = []
    for r in range(3):
        if sync: cuda.synchronize()
        t = time.perf_counter(); out = f(*args, k=50)
        if sync: cuda.synchronize()
        times.append(time.perf_counter() - t)
        print(f"{name} run {r+1}: {times[-1]:.3f} s  coverage {out['coverage_rate']:.3f}%", flush=True)
    res[name] = (min(times), out)
    print(f"{name} best of 3: {min(times):.3f} s", flush=True)

same = np.array_equal(res["CPU"][1]["selected_indices"], res["GPU"][1]["selected_indices"])
print(f"same 50 sites in same order: {same}")
print(f"speed-up (best CPU / best GPU): {res['CPU'][0] / res['GPU'][0]:.0f}x")
